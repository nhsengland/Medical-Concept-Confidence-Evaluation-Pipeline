"""Model-agnostic Phase 3 core: word_confidence.csv adapter + MC-confidence assessment.

Shared by both entrypoints so the Whisper case study and any supplier-supplied
`word_confidence.csv` run exactly the same Phase 3:

  run_case_study_WP.py  — Whisper: audio -> inference -> word_confidence -> here
  run_assessment.py     — any model: word_confidence.csv -> here

Phase 3 itself is: MC extraction (segment/flat) -> MC-confidence alignment
(graded/flat) + concept rollup -> WER / MC-WER / concept MC error -> AUROC,
calibration and confidence quadrants.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml

import ASR_metrics as metrics
import MC_confidence_alignment as mca
import MC_extraction as mce
import confidence_extraction_WP as conf_wp
import confidence_validity_analysis as cva
import whisper_logprob as wlp

# Phase 2/3 interface: internal column name -> accepted names in a supplier CSV.
# conf_mean is the internal name for the headline arm; `confidence` and `conf`
# are accepted as aliases so suppliers are not forced into Whisper's naming.
WORD_CONF_ALIASES: dict[str, tuple[str, ...]] = {
    "word": ("word", "token"),
    "conf_mean": ("conf_mean", "confidence", "conf"),
    "conf_first": ("conf_first",),
    "conf_last": ("conf_last",),
    "lib_confidence": ("lib_confidence",),
    "consultation_id": ("consultation_id", "consultation", "id"),
    "start": ("start", "start_time"),
    "end": ("end", "end_time"),
    "channel": ("channel", "speaker"),
    "n_subtokens": ("n_subtokens",),
}

REQUIRED_WORD_CONF_COLUMNS = ("word", "conf_mean")


def load_configs(config_path: Path) -> dict:
    with Path(config_path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_modes(value: str, allowed: set[str]) -> list[str]:
    value = value.strip().lower()
    if value == "both":
        return sorted(allowed)
    if value not in allowed:
        raise SystemExit(f"invalid mode {value!r}; expected one of {sorted(allowed)|{'both'}}")
    return [value]


# --------------------------------------------------------------------------
# Phase 2/3 interface: read + normalise a supplier word_confidence.csv
# --------------------------------------------------------------------------


def read_csv_skip_comments(path: Path) -> list[dict]:
    """Read a CSV, ignoring the leading ``# key=value`` provenance headers."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    body = [ln for ln in lines if not ln.startswith("#")]
    return list(csv.DictReader(body))


def _resolve_columns(fieldnames: list[str], path: Path) -> dict[str, str]:
    """Map internal column names onto the supplier's actual header names."""
    lookup = {(name or "").strip().lower(): name for name in fieldnames}
    resolved: dict[str, str] = {}
    for internal, aliases in WORD_CONF_ALIASES.items():
        for alias in aliases:
            if alias in lookup:
                resolved[internal] = lookup[alias]
                break
    missing = [c for c in REQUIRED_WORD_CONF_COLUMNS if c not in resolved]
    if missing:
        expected = {c: WORD_CONF_ALIASES[c] for c in missing}
        raise SystemExit(
            f"{path}: missing required column(s) {missing}. "
            f"Accepted names: {expected}. Found: {fieldnames}"
        )
    return resolved


def _confidence(value: str, *, path: Path, out_of_range: list[str]) -> str:
    text = str(value or "").strip()
    if text == "":
        return ""
    try:
        conf = float(text)
    except (TypeError, ValueError):
        raise SystemExit(f"{path}: non-numeric confidence value {value!r}")
    if not 0.0 <= conf <= 1.0:
        out_of_range.append(text)
    return str(conf)


def load_word_confidence_csv(
    path: Path,
    d_configs: dict,
    *,
    apply_baseline_norm: bool = True,
    default_consultation_id: str | None = None,
) -> dict[str, list[dict]]:
    """Read a word_confidence.csv into Phase 3 word rows, keyed by consultation.

    This is the Phase 2/3 adapter for a model the repository did not run
    itself. It maps the supplier's column names onto the internal ones (see
    ``WORD_CONF_ALIASES``) and, with ``apply_baseline_norm``, applies the same
    baseline normalisation to the hypothesis that the reference transcript
    receives — ``pre_process_transcript`` from ``nhsengland/ASR_Core20Plus5``,
    via ``confidence_extraction_WP.apply_baseline_norm_keep_conf`` — so that
    tokenisation and spelling variants are not scored as recognition errors.
    """
    path = Path(path)
    rows = read_csv_skip_comments(path)
    if not rows:
        raise SystemExit(f"{path}: no data rows")
    cols = _resolve_columns(list(rows[0].keys()), path)

    fallback_id = default_consultation_id or path.parent.name or path.stem
    out_of_range: list[str] = []
    by_consultation: dict[str, list[dict]] = {}
    for row in rows:
        word = str(row.get(cols["word"], "") or "").strip()
        if not word:
            continue
        cid = fallback_id
        if "consultation_id" in cols:
            cid = str(row.get(cols["consultation_id"], "") or "").strip() or fallback_id
        bucket = by_consultation.setdefault(cid, [])
        bucket.append(
            {
                "hyp_idx": len(bucket),
                "word": word,
                "norm": wlp.normalise_word(word),
                "start": row.get(cols.get("start", ""), ""),
                "end": row.get(cols.get("end", ""), ""),
                "channel": row.get(cols.get("channel", ""), ""),
                "n_subtokens": row.get(cols.get("n_subtokens", ""), ""),
                "conf_mean": _confidence(
                    row.get(cols["conf_mean"], ""), path=path, out_of_range=out_of_range
                ),
                "conf_first": _confidence(
                    row.get(cols.get("conf_first", ""), ""), path=path, out_of_range=out_of_range
                ),
                "conf_last": _confidence(
                    row.get(cols.get("conf_last", ""), ""), path=path, out_of_range=out_of_range
                ),
                "lib_confidence": row.get(cols.get("lib_confidence", ""), ""),
            }
        )

    if out_of_range:
        print(
            f"[mc_assessment] WARNING {path}: {len(out_of_range)} confidence "
            f"value(s) outside [0, 1], e.g. {out_of_range[:5]} — calibration "
            "assumes probabilities"
        )

    if apply_baseline_norm:
        # Baseline normalisation re-tokenises and keeps only the interface
        # fields, so carry the reporting-only channel across it.
        normalised: dict[str, list[dict]] = {}
        for cid, rows_in in by_consultation.items():
            channel = next((r["channel"] for r in rows_in if r.get("channel")), "")
            out_rows = conf_wp.apply_baseline_norm_keep_conf(rows_in, d_configs)
            for r in out_rows:
                r["channel"] = channel
            normalised[cid] = out_rows
        by_consultation = normalised
    return by_consultation


# --------------------------------------------------------------------------
# Phase 3 per consultation
# --------------------------------------------------------------------------


def assess_consultation(
    *,
    consultation_id: str,
    out_dir: Path,
    reference_segments: list[str],
    hyp_rows: list[dict],
    hyp_text_for_ner: str,
    mc_modes: list[str],
    align_modes: list[str],
    nlp,
    linker,
    d_configs: dict,
    channel: str = "",
    extra_headers: list[str] | None = None,
) -> tuple[list[dict], dict]:
    """Run Phase 3 for one consultation; returns (metric rows, MC entity counts).

    ``hyp_rows`` are word_confidence rows already normalised on the same terms
    as the reference. ``hyp_text_for_ner`` must be the RAW punctuated
    hypothesis, because segment mode sentence-splits it before NER.
    """
    from dataset_prepare.custom_dataset import pre_process_transcript

    out_dir.mkdir(parents=True, exist_ok=True)
    extra_headers = extra_headers or []

    ref_raw = " ".join(reference_segments)
    ref_norm = pre_process_transcript(ref_raw, d_configs)
    hyp_norm = " ".join(h["word"] for h in hyp_rows)
    (out_dir / "transcript_reference_normalised.txt").write_text(ref_norm + "\n", encoding="utf-8")
    (out_dir / "transcript_hypothesis_normalised.txt").write_text(hyp_norm + "\n", encoding="utf-8")

    base_ref_for_wer = [
        {
            "ref_idx": i,
            "word": tok,
            "norm": wlp.normalise_word(tok),
            "is_medical": False,
            "med_term": "",
            "CUI": "",
            "semantic_type": "",
        }
        for i, tok in enumerate(t for t in ref_norm.split() if t)
    ]

    per_c_metrics: list[dict] = []
    mc_entities: dict = {}
    ref_tagged: list[dict] = []

    for mc_mode in mc_modes:
        if nlp is None:
            print("  [MC] tagger=skip — empty medical tags")
            ref_tagged = [
                {
                    "ref_idx": i,
                    "word": r["word"],
                    "norm": r["norm"],
                    "is_medical": False,
                    "med_term": "",
                    "CUI": "",
                    "semantic_type": "",
                }
                for i, r in enumerate(base_ref_for_wer)
            ]
            hyp_tagged = []
        else:
            ref_tagged = mce.tag_reference(
                mc_mode=mc_mode,
                textgrid_path=None,
                flat_text=ref_raw,
                segments=reference_segments,
                nlp=nlp,
                linker=linker,
                d_configs=d_configs,
            )
            # v2 U3: hypothesis NER gets the RAW punctuated text so segment
            # mode can sentence-split (the normalised text has no punctuation).
            hyp_tagged = mce.tag_hypothesis_text(
                mc_mode=mc_mode,
                hyp_text=hyp_text_for_ner,
                nlp=nlp,
                linker=linker,
                d_configs=d_configs,
            )

        hyp_seq_match = [r["norm"] for r in hyp_tagged] == [h["norm"] for h in hyp_rows]
        if hyp_tagged and not hyp_seq_match:
            print(
                f"  [MC] WARNING {consultation_id} mc_mode={mc_mode}: hypothesis_tagged norm "
                f"sequence ({len(hyp_tagged)} words) != word_confidence sequence "
                f"({len(hyp_rows)} words) — term lists/audit only, join unaffected"
            )

        mce.write_tagged_csv(
            out_dir / f"reference_tagged_{mc_mode}.csv",
            ref_tagged,
            headers=[f"mc_mode={mc_mode}"],
        )
        mce.write_tagged_csv(
            out_dir / f"hypothesis_tagged_{mc_mode}.csv",
            hyp_tagged,
            headers=[
                f"mc_mode={mc_mode}",
                f"norm_sequence_matches_word_confidence={hyp_seq_match}",
            ],
        )

        # MC-list snapshot per consultation × mc_mode (ref + hyp terms + counts).
        ref_counts = mce.count_mc_entities(ref_tagged)
        hyp_counts = (
            mce.count_mc_entities(hyp_tagged)
            if hyp_tagged
            else {"n_mc_words": 0, "n_mc_concepts": 0}
        )
        mc_entities[mc_mode] = {
            "channel": channel,
            "n_mc_words_ref": ref_counts["n_mc_words"],
            "n_mc_concepts_ref": ref_counts["n_mc_concepts"],
            "n_mc_words_hyp": hyp_counts["n_mc_words"],
            "n_mc_concepts_hyp": hyp_counts["n_mc_concepts"],
            "ref_terms": [
                t for t in metrics.unique_med_terms_from_tagged(ref_tagged).split(", ") if t
            ],
            "hyp_terms": (
                [t for t in metrics.unique_med_terms_from_tagged(hyp_tagged).split(", ") if t]
                if hyp_tagged
                else []
            ),
        }

        # baseline MC-WER uses flat get_medical_term_stats for comparability
        # and does not depend on align_mode — compute once per mc_mode.
        wer_row = metrics.compute_wer_and_mc_wer(
            consultation_id,
            ref_tagged if ref_tagged else base_ref_for_wer,
            hyp_rows,
            ref_tagged_for_terms=ref_tagged,
            hyp_tagged_for_terms=hyp_tagged,
            nlp=nlp,
            linker=linker,
            d_configs=d_configs,
            umls_extraction=(nlp is not None),
        )
        mc_term_alignment = wer_row.pop("mc_term_alignment", [])
        metrics.write_mc_wer_terms(
            out_dir / f"mc_wer_terms_{mc_mode}.csv",
            mc_term_alignment,
            headers=[
                f"mc_mode={mc_mode}",
                "symmetric MC-WER term lists; op in hit|sub|del|ins",
            ],
        )

        for align_mode in align_modes:
            stack = mca.run_alignment_stack(
                consultation_id,
                ref_tagged,
                hyp_rows,
                out_dir,
                mc_mode=mc_mode,
                align_mode=align_mode,
                headers=[f"mc_mode={mc_mode}", f"align_mode={align_mode}", *extra_headers],
            )
            join_rates = metrics.join_table_mc_error_rates(
                stack["word_join"], stack["concept_join"]
            )
            merged = metrics.merge_metrics(
                wer_row,
                join_rates,
                mc_mode=mc_mode,
                align_mode=align_mode,
                channel=channel,
            )
            per_c_metrics.append(merged)

    # General (all-word) confidence baseline: one join per align_mode over
    # every reference word (not just MC words) so MC-confidence AUROC can be
    # compared against confidence validity across the whole transcript.
    for align_mode in align_modes:
        gen_join, _ = mca.build_word_join(
            consultation_id, base_ref_for_wer, hyp_rows, align_mode=align_mode, medical_only=False
        )
        gsuffix = align_mode if align_mode == "graded" else f"{align_mode}"
        mca.write_csv(
            out_dir / f"word_join_general_{gsuffix}.csv",
            mca.JOIN_FIELDS,
            gen_join,
            [f"align_mode={align_mode}", "general all-word confidence baseline"],
        )

    # Row-level graded-vs-flat attribution diff (±context), when both aligners run.
    if len(align_modes) > 1 and ref_tagged:
        diff_rows = mca.build_align_diff(consultation_id, ref_tagged, hyp_rows, window=8)
        mca.write_csv(
            out_dir / "align_graded_vs_flat_diff.csv",
            mca.ALIGN_DIFF_FIELDS,
            diff_rows,
            ["graded vs flat aligner disagreements; ±8 word context"],
        )

    metrics.write_wer_summary(out_dir / "wer_summary.csv", per_c_metrics)
    return per_c_metrics, mc_entities


# --------------------------------------------------------------------------
# Pooled summaries and validity
# --------------------------------------------------------------------------


def write_side_by_side(path: Path, rows: list[dict], modes: list[str]) -> None:
    """Pooled metrics for each mc_mode side by side."""
    by_mode = {m: None for m in modes}
    for r in rows:
        if r.get("consultation_id") == "pooled" and r.get("mc_mode") in by_mode:
            by_mode[r["mc_mode"]] = r
    fieldnames = ["metric"] + modes
    metric_keys = [
        ("n_mc_concept", "n_mc_concepts_ref"),
        ("n_mc_concept_scored", "n_mc_concepts_scored"),
        ("wer", "wer_pooled"),
        ("mc_wer", "mc_wer_pooled"),
        ("concept_mc_error_rate", "concept_mc_error_pooled"),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for src, label in metric_keys:
            row = {"metric": label}
            for m in modes:
                r = by_mode.get(m) or {}
                row[m] = r.get(src, "")
            w.writerow(row)


def write_align_side_by_side(
    path: Path,
    summary_rows: list[dict],
    validity_payloads: dict,
    *,
    mc_modes: list[str],
    align_modes: list[str],
) -> None:
    """Stage B (v2 U5): graded vs flat join aligner, side by side per mc_mode."""
    pooled = {
        (r.get("mc_mode"), r.get("align_mode")): r
        for r in summary_rows
        if r.get("consultation_id") == "pooled"
    }
    combos = [(m, a) for m in mc_modes for a in align_modes]
    fieldnames = ["metric"] + [f"{m}_{a}" for m, a in combos]

    def _concept_payload(m: str, a: str) -> dict:
        suffix = m if a == "graded" else f"{m}_{a}"
        return validity_payloads.get(f"concept_{suffix}") or {}

    rows = []
    for label, getter in [
        ("n_mc_concept", lambda m, a: (pooled.get((m, a)) or {}).get("n_mc_concept", "")),
        ("n_mc_concept_scored", lambda m, a: (pooled.get((m, a)) or {}).get("n_mc_concept_scored", "")),
        ("concept_mc_error_rate", lambda m, a: (pooled.get((m, a)) or {}).get("concept_mc_error_rate", "")),
        ("auroc_concept_conf_mean", lambda m, a: (_concept_payload(m, a).get("arms", {}).get("conf_mean", {}) or {}).get("auroc", "")),
        ("high_conf_incorrect", lambda m, a: (_concept_payload(m, a).get("quadrants", {}) or {}).get("high_conf_incorrect", "")),
        ("low_conf_correct", lambda m, a: (_concept_payload(m, a).get("quadrants", {}) or {}).get("low_conf_correct", "")),
    ]:
        row = {"metric": label}
        for m, a in combos:
            row[f"{m}_{a}"] = getter(m, a)
        rows.append(row)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def finalise_run(
    *,
    run_dir: Path,
    metric_rows: list[dict],
    mc_entities: dict,
    mc_modes: list[str],
    align_modes: list[str],
    high_conf: float = 0.9,
    low_conf: float = 0.5,
    headline_arm: str = "conf_mean",
    calibration_strategy: str = "equalwidth",
) -> dict:
    """Pool per-consultation metrics and run the validity analyses.

    Returns the validity payloads keyed by ``{level}_{suffix}``.
    """
    pooled_dir = run_dir / "pooled"
    pooled_dir.mkdir(parents=True, exist_ok=True)
    validity_payloads: dict = {}

    channels_present = sorted({r.get("channel", "") for r in metric_rows if r.get("channel")})
    summary_rows: list[dict] = []
    for mc_mode in mc_modes:
        for align_mode in align_modes:
            subset = [
                r
                for r in metric_rows
                if r.get("mc_mode") == mc_mode and r.get("align_mode") == align_mode
            ]
            summary_rows.extend(subset)
            summary_rows.extend(metrics.pool_and_macro(subset))
            # Per-channel pooled rows (robustness axis) when >1 channel present.
            if len(channels_present) > 1:
                for ch in channels_present:
                    summary_rows.extend(
                        metrics.pool_and_macro(
                            subset,
                            channel_filter=ch,
                            pooled_label=f"pooled_{ch}",
                            macro_label=f"macro_mean_{ch}",
                        )
                    )

    metrics.write_wer_summary(pooled_dir / "main_summary.csv", summary_rows)
    if len(mc_modes) > 1:
        # Stage A holds align=graded when available (v2 U5).
        stage_a_align = "graded" if "graded" in align_modes else align_modes[0]
        write_side_by_side(
            pooled_dir / "mc_mode_side_by_side.csv",
            [r for r in summary_rows if r.get("align_mode") == stage_a_align],
            mc_modes,
        )

    # Decomposition table
    decomp_fields = [
        "consultation_id",
        "mc_mode",
        "align_mode",
        "substitutions",
        "deletions",
        "insertions",
        "mc_substitutions",
        "mc_deletions",
        "mc_insertions",
    ]
    with (pooled_dir / "mc_wer_decomposition.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=decomp_fields, extrasaction="ignore")
        w.writeheader()
        for r in metric_rows:
            w.writerow({k: r.get(k, "") for k in decomp_fields})

    # Validity on pooled join tables per (mc_mode x align_mode) — v2 U5:
    # previously only align_modes[0] was analysed, which silently skipped
    # graded when --align_mode both (parse_modes sorts to [flat, graded]).
    for mc_mode in mc_modes:
        for align_mode in align_modes:
            suffix = mc_mode if align_mode == "graded" else f"{mc_mode}_{align_mode}"
            concept_rows = cva.collect_rows(run_dir, f"**/mc_concept_join_table_{suffix}.csv")
            word_rows = cva.collect_rows(run_dir, f"**/mc_join_table_{suffix}.csv")
            if concept_rows:
                validity_payloads[f"concept_{suffix}"] = cva.analyse_join_rows(
                    concept_rows,
                    level="concept",
                    out_dir=pooled_dir,
                    suffix=suffix,
                    high=high_conf,
                    low=low_conf,
                    headline_arm=headline_arm,
                    calibration_strategy=calibration_strategy,
                )
            if word_rows:
                validity_payloads[f"word_{suffix}"] = cva.analyse_join_rows(
                    word_rows,
                    level="word",
                    out_dir=pooled_dir,
                    suffix=suffix,
                    high=high_conf,
                    low=low_conf,
                    headline_arm=headline_arm,
                    calibration_strategy=calibration_strategy,
                )

    # General (all-word) confidence baseline validity, per align_mode.
    for align_mode in align_modes:
        gsuffix = align_mode if align_mode == "graded" else f"{align_mode}"
        gen_rows = cva.collect_rows(run_dir, f"**/word_join_general_{gsuffix}.csv")
        if gen_rows:
            validity_payloads[f"word_general_{gsuffix}"] = cva.analyse_join_rows(
                gen_rows,
                level="word",
                out_dir=pooled_dir,
                suffix=f"general_{gsuffix}",
                title_prefix="General (all-word) confidence",
                high=high_conf,
                low=low_conf,
                headline_arm=headline_arm,
                calibration_strategy=calibration_strategy,
            )

    # MC entity list snapshot (extracted concepts per consultation).
    (pooled_dir / "mc_entities.json").write_text(
        json.dumps(mc_entities, indent=2), encoding="utf-8"
    )

    # Stage B: graded vs flat align side-by-side (per mc_mode)
    if len(align_modes) > 1:
        write_align_side_by_side(
            pooled_dir / "stageB_align_side_by_side.csv",
            summary_rows,
            validity_payloads,
            mc_modes=mc_modes,
            align_modes=align_modes,
        )

    # Arms comparison from concept results
    arms_src = {
        k.replace("concept_", ""): v
        for k, v in validity_payloads.items()
        if k.startswith("concept_")
    }
    if arms_src:
        cva.write_arms_comparison_csv(pooled_dir / "arms_comparison.csv", dict(arms_src))

    # Word vs concept AUROC snapshot
    wvc = []
    for mc_mode in mc_modes:
        c_key, w_key = f"concept_{mc_mode}", f"word_{mc_mode}"
        if c_key in validity_payloads and w_key in validity_payloads:
            ca = validity_payloads[c_key]["arms"].get("conf_mean", {})
            wa = validity_payloads[w_key]["arms"].get("conf_mean", {})
            wvc.append(
                {
                    "mc_mode": mc_mode,
                    "auroc_concept_conf_mean": ca.get("auroc"),
                    "auroc_word_conf_mean": wa.get("auroc"),
                    "n_concept": ca.get("n"),
                    "n_word": wa.get("n"),
                }
            )
    (pooled_dir / "word_vs_concept_conf.json").write_text(
        json.dumps(wvc, indent=2), encoding="utf-8"
    )

    # Stakeholder metrics markdown
    stakeholder = ["# Stakeholder metrics (Level 1)", ""]
    for suf, payload in validity_payloads.items():
        if not suf.startswith("concept_"):
            continue
        harm = payload.get("headline_arm", "conf_mean")
        arm = payload.get("arms", {}).get(harm, {})
        stakeholder.append(f"## {suf}")
        stakeholder.append(
            f"- AUROC({harm})={arm.get('auroc')} "
            f"CI=[{arm.get('ci_low')}, {arm.get('ci_high')}] "
            f"N_scored={payload.get('n_scored')} of N_total={payload.get('n_total')} "
            f"({payload.get('n_excluded_no_conf')} deletions carry no confidence)"
        )
        stakeholder.append(
            f"- Calibration: ECE={payload.get('ece')} "
            f"(strategy={payload.get('calibration_strategy')})"
        )
        stakeholder.append(f"- Quadrants: {payload.get('quadrants')}")
        stakeholder.append("")

    # General (all-word) confidence baseline for comparison against MC AUROC.
    gen_keys = sorted(k for k in validity_payloads if k.startswith("word_general_"))
    if gen_keys:
        stakeholder.append("## General (all-word) confidence baseline")
        for k in gen_keys:
            payload = validity_payloads[k]
            harm = payload.get("headline_arm", "conf_mean")
            arm = payload.get("arms", {}).get(harm, {})
            stakeholder.append(
                f"- {k}: AUROC({harm})={arm.get('auroc')} "
                f"ECE={payload.get('ece')} N_scored={payload.get('n_scored')}"
            )
        stakeholder.append("")
    (pooled_dir / "stakeholder_metrics.md").write_text(
        "\n".join(stakeholder), encoding="utf-8"
    )

    return validity_payloads
