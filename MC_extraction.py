"""Medical concept extraction via scispaCy en_core_sci_lg + UMLS linker.

Modes:
  segment — NER per TextGrid / turn (Fix 3)
  flat    — baseline flat (whole-string) NER

Symmetric tagging on reference and hypothesis when requested.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import whisper_logprob as wlp

LINKER_SCORE_THRESHOLD = 0.70

TUI_GROUPS = {
    "diseases": {"T033", "T047", "T184", "T191"},
    "medications": {"T121", "T195", "T200"},
    "procedures": {"T058", "T060", "T061"},
}
ALLOWED_TUIS = set().union(*TUI_GROUPS.values())
TUI_TO_CATEGORY = {t: cat for cat, tuis in TUI_GROUPS.items() for t in tuis}

REF_FIELDS = [
    "ref_idx",
    "word",
    "norm",
    "is_medical",
    "med_term",
    "CUI",
    "semantic_type",
]


def setup_umls_tagger():
    import spacy
    import scispacy  # noqa: F401
    from scispacy.linking import EntityLinker  # noqa: F401

    print("[MC_extraction] loading en_core_sci_lg + UMLS linker ...")
    nlp = spacy.load("en_core_sci_lg")
    nlp.add_pipe(
        "scispacy_linker",
        config={"resolve_abbreviations": False, "linker_name": "umls"},
    )
    linker = nlp.get_pipe("scispacy_linker")
    return nlp, linker


def strip_primock_tags(text: str) -> str:
    text = re.sub(r"<UNSURE>.*?</UNSURE>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<UNIN\s*/>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<INAUDIBLE_SPEECH\s*/>", " ", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def extract_textgrid_intervals(tg_path: Path) -> list[str]:
    s = tg_path.read_text(encoding="utf-8", errors="ignore")
    out = []
    for t in re.findall(r'text\s*=\s*"(.*?)"', s):
        t = t.strip()
        if t and t.lower() not in {"sp", "sil"}:
            out.append(t)
    return out


def load_d_configs(config_path: Path | None = None) -> dict:
    import yaml

    path = config_path or Path(__file__).resolve().parent / "configs.yaml"
    with open(path) as f:
        return yaml.safe_load(f)["dataset"]


def _category_for_cui(linker, cui: str) -> str:
    if not cui:
        return ""
    try:
        types = linker.kb.cui_to_entity[cui].types
    except Exception:
        return ""
    for t in types:
        if t in TUI_TO_CATEGORY:
            return TUI_TO_CATEGORY[t]
    return ""


def tag_words_flat(
    nlp,
    linker,
    text: str,
    d_configs: dict,
    *,
    score_threshold: float = LINKER_SCORE_THRESHOLD,
) -> list[dict]:
    """Flat-string NER mapped onto baseline-normalised words."""
    from dataset_prepare.custom_dataset import pre_process_transcript
    from dataset_prepare.medical_ner import _find_word_span

    cleaned = pre_process_transcript(text, d_configs)
    words = [w for w in cleaned.split() if w]
    norms = [wlp.normalise_word(w) for w in words]
    is_med = [False] * len(words)
    med_hit = [""] * len(words)
    cui_hit = [""] * len(words)
    sem_hit = [""] * len(words)

    # baseline flat: NER on baseline-normalised string (punctuation already stripped).
    ner_text = cleaned
    if not ner_text.strip():
        return _rows(words, norms, is_med, med_hit, cui_hit, sem_hit)

    doc = nlp(ner_text)
    search_from = 0
    for entity in doc.ents:
        if not entity._.kb_ents:
            continue
        cui, score = entity._.kb_ents[0]
        if score <= score_threshold:
            continue
        entity_types = linker.kb.cui_to_entity[cui].types
        if not any(t in ALLOWED_TUIS for t in entity_types):
            continue
        term_text = entity.text.lower().strip()
        indices = _find_word_span(
            entity.text, words, start_at=search_from, normalise=wlp.normalise_word
        )
        if indices is None:
            continue
        search_from = indices[-1] + 1
        cat = _category_for_cui(linker, cui)
        for idx in indices:
            is_med[idx] = True
            med_hit[idx] = term_text
            cui_hit[idx] = cui
            sem_hit[idx] = cat
    return _rows(words, norms, is_med, med_hit, cui_hit, sem_hit)


def tag_words_segment(
    nlp,
    linker,
    segments: list[str],
    d_configs: dict,
    *,
    score_threshold: float = LINKER_SCORE_THRESHOLD,
) -> list[dict]:
    from dataset_prepare.medical_ner import tag_words_from_segments

    words, norms, is_med, med_hit, cui_hit = tag_words_from_segments(
        nlp,
        linker,
        segments,
        d_configs,
        score_threshold=score_threshold,
        normalise=wlp.normalise_word,
    )
    sem_hit = [_category_for_cui(linker, c) for c in cui_hit]
    return _rows(words, norms, is_med, med_hit, cui_hit, sem_hit)


def _rows(words, norms, is_med, med_hit, cui_hit, sem_hit) -> list[dict]:
    return [
        {
            "ref_idx": i,
            "word": w,
            "norm": n,
            "is_medical": bool(m),
            "med_term": t,
            "CUI": c,
            "semantic_type": s,
        }
        for i, (w, n, m, t, c, s) in enumerate(
            zip(words, norms, is_med, med_hit, cui_hit, sem_hit)
        )
    ]


def reference_segments_from_textgrid(tg_path: Path) -> list[str]:
    intervals = extract_textgrid_intervals(tg_path)
    return [strip_primock_tags(seg) for seg in intervals if strip_primock_tags(seg)]


def tag_reference(
    *,
    mc_mode: str,
    textgrid_path: Path | None,
    flat_text: str | None,
    nlp,
    linker,
    d_configs: dict,
    segments: list[str] | None = None,
) -> list[dict]:
    """Tag a reference transcript.

    ``segments`` lets a non-TextGrid reference (one utterance per line) drive
    segment mode; when omitted the segments are read from ``textgrid_path``.
    """
    if mc_mode == "segment":
        segs = segments
        if segs is None:
            if textgrid_path is None:
                raise ValueError("segment mode requires segments or textgrid_path")
            segs = reference_segments_from_textgrid(textgrid_path)
        return tag_words_segment(nlp, linker, segs, d_configs)
    if mc_mode == "flat":
        text = flat_text
        if not text and segments:
            text = " ".join(segments)
        if not text and textgrid_path is not None:
            text = " ".join(reference_segments_from_textgrid(textgrid_path))
        if not text:
            raise ValueError("flat mode requires flat_text, segments or textgrid_path")
        return tag_words_flat(nlp, linker, text, d_configs)
    raise ValueError(f"unknown mc_mode: {mc_mode}")


def tag_hypothesis_text(
    *,
    mc_mode: str,
    hyp_text: str,
    nlp,
    linker,
    d_configs: dict,
) -> list[dict]:
    """Tag hypothesis transcript (sentence-split for segment mode).

    ``hyp_text`` must be the RAW punctuated ASR output (v2 U3): segment mode
    sentence-splits on punctuation before NER, so passing already-normalised
    text silently degenerates to flat whole-string NER. Flat mode normalises
    internally either way (baseline flat behaviour, kept as comparison evidence).
    """
    from dataset_prepare.medical_ner import split_sentences

    if mc_mode == "segment":
        segments = split_sentences(hyp_text) or [hyp_text]
        return tag_words_segment(nlp, linker, segments, d_configs)
    return tag_words_flat(nlp, linker, hyp_text, d_configs)


def write_tagged_csv(path: Path, rows: list[dict], headers: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        for h in headers or []:
            f.write(f"# {h}\n")
        w = csv.DictWriter(f, fieldnames=REF_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            row = dict(r)
            row["is_medical"] = "true" if r.get("is_medical") else "false"
            w.writerow({k: row.get(k, "") for k in REF_FIELDS})


def count_mc_entities(rows: list[dict]) -> dict:
    """Unique concept mentions (contiguous med_term+CUI runs) + word counts."""
    n_mc_words = sum(1 for r in rows if r.get("is_medical") or str(r.get("is_medical")).lower() == "true")
    serial = 0
    prev = None
    for r in rows:
        is_m = r.get("is_medical") if isinstance(r.get("is_medical"), bool) else str(r.get("is_medical")).lower() == "true"
        if not is_m:
            prev = None
            continue
        key = ((r.get("med_term") or "").lower(), r.get("CUI") or r.get("cui") or "")
        if key != prev:
            serial += 1
            prev = key
    return {"n_mc_words": n_mc_words, "n_mc_concepts": serial}
