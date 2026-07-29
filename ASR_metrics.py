"""ASR metrics: WER, baseline MC-WER, concept/word MC error rates, S/D/I."""
from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd


def _jiwer():
    import jiwer

    return jiwer


def _calc_mc_wer():
    from calculate_metrics import calc_mc_wer

    return calc_mc_wer


def _transform_units(text) -> str:
    if pd.isna(text) or str(text).strip() == "":
        return ""
    units = [
        t.strip().replace(" ", "_").lower()
        for t in str(text).split(",")
        if t.strip()
    ]
    return " ".join(units)


def unique_med_terms_from_tagged(rows: list[dict]) -> str:
    """Comma-joined unique med_term list in first-seen order (Wing-style term list)."""
    seen: set[str] = set()
    terms: list[str] = []
    for r in rows:
        is_m = r.get("is_medical")
        if isinstance(is_m, bool):
            ok = is_m
        else:
            ok = str(is_m).lower() == "true"
        if not ok:
            continue
        t = (r.get("med_term") or "").strip().lower()
        if t and t not in seen:
            seen.add(t)
            terms.append(t)
    return ", ".join(terms)


def join_table_mc_error_rates(word_join: list[dict], concept_join: list[dict]) -> dict:
    """Metric 2 (concept): (S+D)/N_mc from the concept join table.

    Word-level Metric 1 was dropped from reported outputs (v2 U1); the word
    join table itself is still built (concept rollup + word-level AUROC).
    n_mc_concept_scored counts concepts that carry a confidence value and can
    therefore enter AUROC/calibration (deletions have no hyp word → no conf).
    """
    n_concept = len(concept_join)
    concept_err = sum(
        1 for r in concept_join if str(r.get("is_correct", "")).lower() != "true"
    )
    n_scored = sum(
        1 for r in concept_join if str(r.get("conf_mean", "") or "").strip() != ""
    )
    return {
        "n_mc_concept": n_concept,
        "n_mc_concept_scored": n_scored,
        "concept_mc_errors": concept_err,
        "concept_mc_error_rate": (concept_err / n_concept) if n_concept else 0.0,
    }


MC_WER_TERMS_FIELDS = [
    "consultation_id",
    "op",
    "ref_token",
    "hyp_token",
]

_JIWER_OP_LABELS = {
    "equal": "hit",
    "substitute": "sub",
    "delete": "del",
    "insert": "ins",
}


def mc_wer_alignment_rows(
    consultation_id: str,
    measures,
    ref_tokens: list[str],
    hyp_tokens: list[str],
) -> list[dict]:
    """Per-token hit/sub/del/ins rows for the symmetric MC-WER term lists (v2 U2)."""
    rows: list[dict] = []
    for chunk in measures.alignments[0]:
        op = _JIWER_OP_LABELS.get(chunk.type, chunk.type)
        if op == "hit" or op == "sub":
            for r_i, h_i in zip(
                range(chunk.ref_start_idx, chunk.ref_end_idx),
                range(chunk.hyp_start_idx, chunk.hyp_end_idx),
            ):
                rows.append(
                    {
                        "consultation_id": consultation_id,
                        "op": op,
                        "ref_token": ref_tokens[r_i],
                        "hyp_token": hyp_tokens[h_i],
                    }
                )
        elif op == "del":
            for r_i in range(chunk.ref_start_idx, chunk.ref_end_idx):
                rows.append(
                    {
                        "consultation_id": consultation_id,
                        "op": op,
                        "ref_token": ref_tokens[r_i],
                        "hyp_token": "",
                    }
                )
        elif op == "ins":
            for h_i in range(chunk.hyp_start_idx, chunk.hyp_end_idx):
                rows.append(
                    {
                        "consultation_id": consultation_id,
                        "op": op,
                        "ref_token": "",
                        "hyp_token": hyp_tokens[h_i],
                    }
                )
    return rows


def write_mc_wer_terms(path: Path, rows: list[dict], headers: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        for h in headers or []:
            f.write(f"# {h}\n")
        w = csv.DictWriter(f, fieldnames=MC_WER_TERMS_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in MC_WER_TERMS_FIELDS})


def compute_wer_and_mc_wer(
    consultation_id: str,
    ref_rows: list[dict],
    hyp_rows: list[dict],
    *,
    ref_tagged_for_terms: list[dict] | None = None,
    hyp_tagged_for_terms: list[dict] | None = None,
    nlp=None,
    linker=None,
    d_configs: dict | None = None,
    umls_extraction: bool = True,
) -> dict:
    """Overall WER + baseline MC-WER (calc_mc_wer) with S/D/I via jiwer.process_words."""
    jiwer = _jiwer()
    calc_mc_wer = _calc_mc_wer()

    ref_str = " ".join(r["norm"] for r in ref_rows)
    hyp_str = " ".join(h["norm"] for h in hyp_rows)
    refs = [ref_str]
    preds = [hyp_str]
    wer_score = jiwer.wer(refs, preds) if ref_str or hyp_str else 0.0
    word_measures = jiwer.process_words(refs, preds)

    # Option A (v2 U10): MC-WER term lists are sourced from the mode-specific
    # tagged rows (segment vs flat MC extraction) rather than a fresh flat
    # get_medical_term_stats pass. This makes mc_wer AND its S/D/I decomposition
    # reflect the mc_mode fork — e.g. flat NER's cross-utterance "alcohol no yeah"
    # vs segment NER's "alcohol" now produce different term lists and thus
    # different mc_wer / mc_substitutions/deletions/insertions.
    #
    # med_term already holds the full (possibly multiword) entity surface, so
    # _transform_units underscore-joins concepts correctly (e.g. "blood pressure"
    # -> "blood_pressure") — no separate concept reconstruction needed.
    #
    # Trade-off (accepted): this diverges from Wing's flat term lists, so mc_wer is
    # no longer numerically identical to upstream calc_mc_wer. It also removes the
    # previous get_medical_term_stats(segment_aware=...) call, which on already-flat
    # norm strings degenerated to one giant pseudo-segment and hung. nlp/linker/
    # d_configs/umls_extraction are retained in the signature for caller compatibility.
    _ = (nlp, linker, d_configs, umls_extraction)  # no longer used for term-list source
    ref_src = ref_tagged_for_terms if ref_tagged_for_terms is not None else ref_rows
    hyp_src = hyp_tagged_for_terms if hyp_tagged_for_terms is not None else []
    ref_med_str = unique_med_terms_from_tagged(ref_src)
    pred_med_str = unique_med_terms_from_tagged(hyp_src)

    mc_term_alignment: list[dict] = []
    if ref_med_str.strip():
        mc_df = pd.DataFrame(
            [
                {
                    "med_terms": ref_med_str,
                    "pred_med_terms": pred_med_str,
                    "diseases": "",
                    "medications": "",
                    "procedures": "",
                    "pred_diseases": "",
                    "pred_medications": "",
                    "pred_procedures": "",
                }
            ]
        )
        mc_wer = float(calc_mc_wer(mc_df)[0]["Overall WER"])
        ref_mc = _transform_units(mc_df["med_terms"].iloc[0])
        pred_mc = _transform_units(mc_df["pred_med_terms"].iloc[0])
        mc_measures = jiwer.process_words([ref_mc], [pred_mc])
        n_mc_tokens = len(ref_mc.split()) if ref_mc else 0
        mc_sub = mc_measures.substitutions
        mc_del = mc_measures.deletions
        mc_ins = mc_measures.insertions
        mc_term_alignment = mc_wer_alignment_rows(
            consultation_id, mc_measures, ref_mc.split(), pred_mc.split()
        )
    else:
        mc_wer = 0.0
        n_mc_tokens = 0
        mc_sub = mc_del = mc_ins = 0

    return {
        "consultation_id": consultation_id,
        "n_ref_words": word_measures.hits
        + word_measures.substitutions
        + word_measures.deletions,
        "substitutions": word_measures.substitutions,
        "deletions": word_measures.deletions,
        "insertions": word_measures.insertions,
        "wer": wer_score,
        "n_mc_tokens": n_mc_tokens,
        "mc_substitutions": mc_sub,
        "mc_deletions": mc_del,
        "mc_insertions": mc_ins,
        "mc_wer": mc_wer,
        "ref_med_terms": ref_med_str,
        "pred_med_terms": pred_med_str,
        "mc_term_alignment": mc_term_alignment,
    }


def merge_metrics(
    wer_row: dict,
    join_rates: dict,
    *,
    mc_mode: str,
    align_mode: str,
    channel: str = "",
) -> dict:
    out = dict(wer_row)
    out.update(join_rates)
    out["mc_mode"] = mc_mode
    out["align_mode"] = align_mode
    out["channel"] = channel
    return out


WER_SUMMARY_FIELDS = [
    "consultation_id",
    "channel",
    "mc_mode",
    "align_mode",
    "n_ref_words",
    "substitutions",
    "deletions",
    "insertions",
    "wer",
    "n_mc_tokens",
    "mc_substitutions",
    "mc_deletions",
    "mc_insertions",
    "mc_wer",
    "n_mc_concept",
    "n_mc_concept_scored",
    "concept_mc_error_rate",
    "ref_med_terms",
    "pred_med_terms",
]


def write_wer_summary(path: Path, rows: list[dict], headers: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        for h in headers or []:
            f.write(f"# {h}\n")
        w = csv.DictWriter(f, fieldnames=WER_SUMMARY_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in WER_SUMMARY_FIELDS})


def pool_and_macro(
    rows: list[dict],
    mode_filter: str | None = None,
    *,
    channel_filter: str | None = None,
    pooled_label: str = "pooled",
    macro_label: str = "macro_mean",
) -> list[dict]:
    """Build pooled + macro_mean rows for a mc_mode (and optionally align/channel)."""
    subset = rows
    if mode_filter:
        subset = [r for r in rows if r.get("mc_mode") == mode_filter]
    if channel_filter:
        subset = [r for r in subset if r.get("channel") == channel_filter]
    if not subset:
        return []

    def _sum(key: str) -> float:
        return sum(float(r.get(key) or 0) for r in subset)

    def _mean(key: str) -> float:
        return _sum(key) / len(subset)

    n_ref = _sum("n_ref_words")
    s, d, i = _sum("substitutions"), _sum("deletions"), _sum("insertions")
    pooled_wer = (s + d + i) / n_ref if n_ref else 0.0

    n_mc = _sum("n_mc_tokens")
    ms, md, mi = _sum("mc_substitutions"), _sum("mc_deletions"), _sum("mc_insertions")
    pooled_mc = (ms + md + mi) / n_mc if n_mc else 0.0

    n_cc = _sum("n_mc_concept")
    n_cc_scored = _sum("n_mc_concept_scored")
    ce = sum(
        float(r.get("concept_mc_error_rate") or 0) * float(r.get("n_mc_concept") or 0)
        for r in subset
    )
    pooled_concept = ce / n_cc if n_cc else 0.0

    align = subset[0].get("align_mode", "graded")
    mode = subset[0].get("mc_mode", mode_filter or "")
    channel = channel_filter or subset[0].get("channel", "")

    pooled = {
        "consultation_id": pooled_label,
        "channel": channel,
        "mc_mode": mode,
        "align_mode": align,
        "n_ref_words": int(n_ref),
        "substitutions": int(s),
        "deletions": int(d),
        "insertions": int(i),
        "wer": pooled_wer,
        "n_mc_tokens": int(n_mc),
        "mc_substitutions": int(ms),
        "mc_deletions": int(md),
        "mc_insertions": int(mi),
        "mc_wer": pooled_mc,
        "n_mc_concept": int(n_cc),
        "n_mc_concept_scored": int(n_cc_scored),
        "concept_mc_error_rate": pooled_concept,
    }
    macro = {
        "consultation_id": macro_label,
        "channel": channel,
        "mc_mode": mode,
        "align_mode": align,
        "n_ref_words": "",
        "substitutions": "",
        "deletions": "",
        "insertions": "",
        "wer": _mean("wer"),
        "n_mc_tokens": "",
        "mc_substitutions": "",
        "mc_deletions": "",
        "mc_insertions": "",
        "mc_wer": _mean("mc_wer"),
        "n_mc_concept": "",
        "n_mc_concept_scored": "",
        "concept_mc_error_rate": _mean("concept_mc_error_rate"),
    }
    return [pooled, macro]
