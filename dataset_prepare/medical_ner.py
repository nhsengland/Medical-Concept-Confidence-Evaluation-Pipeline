"""Segment-aware medical concept extraction for scispaCy + UMLS.

Wing's original pipeline runs NER over one flat BasicTextNormalizer output, which
removes punctuation and turn boundaries. That produces cross-boundary junk spans
(e.g. "alcohol okay" from "...drink alcohol. Okay, so..."). This module runs NER
per utterance / sentence with punctuation preserved, then maps entities onto the
fully Wing-normalised token sequence used for WER/MC-WER.
"""
from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any, Callable, Iterable

from dataset_prepare.custom_dataset import pre_process_transcript

# Verbatim from custom_dataset.get_medical_term_stats (TUI filter).
TUI_GROUPS = {
    "diseases": {"T033", "T047", "T184", "T191"},
    "medications": {"T121", "T195", "T200"},
    "procedures": {"T058", "T060", "T061"},
}
DEFAULT_SCORE_THRESHOLD = 0.70

_PUNCT = string.punctuation


def default_normalise(word: str) -> str:
    """Match tier1_analysis.normalise_word: lowercase + strip ALL punctuation.

    The join table compares ref norm vs hyp norm for is_correct, so the ref-side
    normalisation MUST be identical to the hyp-side one.
    """
    return word.lower().strip(_PUNCT)


def ner_d_configs(d_configs: dict | None) -> dict:
    """Preprocess config for NER input: no BasicTextNormalizer; keep punctuation."""
    cfg = dict(d_configs or {})
    cfg["basictextnormalizer"] = False
    if not cfg.get("remove_punctuation"):
        cfg["remove_punctuation"] = False
    return cfg


def split_primock_turns(raw_text: str) -> list[str]:
    """Split PriMock57 combined transcript on Doctor:/Patient: line prefixes."""
    segments: list[str] = []
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
        line = re.sub(r"^[A-Za-z]+:\s*", "", line)
        if line:
            segments.append(line)
    if segments:
        return segments
    return split_sentences(raw_text)


def split_sentences(text: str) -> list[str]:
    """Fallback: split on sentence-ending punctuation."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def split_textgrid_intervals(intervals: Iterable[str]) -> list[str]:
    """Each TextGrid interval is treated as an utterance boundary."""
    out: list[str] = []
    for raw in intervals:
        t = raw.strip()
        if t and t.lower() not in {"sp", "sil"}:
            out.append(t)
    return out


def _entity_passes_filter(entity, linker, score_threshold: float) -> tuple[str, str] | None:
    if not entity._.kb_ents:
        return None
    cui, score = entity._.kb_ents[0]
    if score <= score_threshold:
        return None
    entity_types = linker.kb.cui_to_entity[cui].types
    term_text = entity.text.lower().strip()
    for group_name, tui_set in TUI_GROUPS.items():
        if any(t in tui_set for t in entity_types):
            return term_text, group_name
    return None


def _find_word_span(
    entity_text: str,
    words: list[str],
    start_at: int = 0,
    normalise: Callable[[str], str] = default_normalise,
) -> list[int] | None:
    """Locate entity tokens as a contiguous subsequence in words (both normalised)."""
    etoks = [normalise(t) for t in entity_text.split() if normalise(t)]
    if not etoks:
        return None
    n = len(etoks)
    for i in range(start_at, len(words) - n + 1):
        window = [normalise(words[i + j]) for j in range(n)]
        if window == etoks:
            return list(range(i, i + n))
    return None


def collect_entities_from_segments(
    nlp,
    linker,
    segments: list[str],
    d_configs: dict | None,
    *,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
) -> tuple[list[str], dict[str, list[str]], list[tuple[str, str]]]:
    """Run segment-bounded NER; return (med_terms, by_category, word_hits).

    word_hits: list of (term_text, norm_word) for each word tagged in a segment.
    """
    ner_cfg = ner_d_configs(d_configs)
    med_terms: list[str] = []
    by_category: dict[str, list[str]] = {k: [] for k in TUI_GROUPS}
    word_hits: list[tuple[str, str]] = []
    seen_terms: set[str] = set()

    for segment in segments:
        ner_text = pre_process_transcript(segment, ner_cfg)
        if not ner_text.strip():
            continue
        norm_segment = pre_process_transcript(segment, d_configs or {})
        norm_words = [w for w in norm_segment.split() if w]
        if not norm_words:
            continue

        doc = nlp(ner_text)
        search_from = 0
        for entity in doc.ents:
            matched = _entity_passes_filter(entity, linker, score_threshold)
            if not matched:
                continue
            term_text, group_name = matched
            indices = _find_word_span(entity.text, norm_words, start_at=search_from)
            if indices is None:
                continue
            search_from = indices[-1] + 1
            by_category[group_name].append(term_text)
            if term_text not in seen_terms:
                seen_terms.add(term_text)
                med_terms.append(term_text)
            for idx in indices:
                word_hits.append((term_text, norm_words[idx]))

    return med_terms, by_category, word_hits


def collect_entities_flat(
    nlp,
    linker,
    text: str,
    d_configs: dict | None,
    *,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
) -> tuple[list[str], dict[str, list[str]]]:
    """Legacy whole-string NER (pre-fix behaviour)."""
    med_terms: list[str] = []
    by_category: dict[str, list[str]] = {k: [] for k in TUI_GROUPS}
    doc = nlp(text)
    for entity in doc.ents:
        matched = _entity_passes_filter(entity, linker, score_threshold)
        if not matched:
            continue
        term_text, group_name = matched
        by_category[group_name].append(term_text)
        med_terms.append(term_text)
    return med_terms, by_category


ALLOWED_TUIS = set().union(*TUI_GROUPS.values())


def tag_words_from_segments(
    nlp,
    linker,
    segments: list[str],
    d_configs: dict | None,
    *,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    normalise: Callable[[str], str] = default_normalise,
) -> tuple[list[str], list[str], list[bool], list[str], list[str]]:
    """Return (words, norms, is_medical, med_term, cui) for a reference transcript.

    ``normalise`` must be the SAME function used to normalise hypothesis words in
    the join (tier1_analysis.normalise_word for the Q1 pipeline), so is_correct
    comparisons stay valid.
    """
    words: list[str] = []
    norms: list[str] = []
    is_med: list[bool] = []
    med_hit: list[str] = []
    cui_hit: list[str] = []
    ner_cfg = ner_d_configs(d_configs)

    for segment in segments:
        cleaned = pre_process_transcript(segment, d_configs or {})
        seg_words = [w for w in cleaned.split() if w]
        if not seg_words:
            continue

        seg_norms = [normalise(w) for w in seg_words]
        seg_is_med = [False] * len(seg_words)
        seg_med: list[str] = [""] * len(seg_words)
        seg_cui: list[str] = [""] * len(seg_words)

        ner_text = pre_process_transcript(segment, ner_cfg)
        if ner_text.strip():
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
                    entity.text, seg_words, start_at=search_from, normalise=normalise
                )
                if indices is None:
                    continue
                search_from = indices[-1] + 1
                for idx in indices:
                    seg_is_med[idx] = True
                    seg_med[idx] = term_text
                    seg_cui[idx] = cui

        words.extend(seg_words)
        norms.extend(seg_norms)
        is_med.extend(seg_is_med)
        med_hit.extend(seg_med)
        cui_hit.extend(seg_cui)

    return words, norms, is_med, med_hit, cui_hit


def stats_from_terms(
    med_terms: list[str], by_category: dict[str, list[str]]
) -> dict[str, Any]:
    return {
        "total_count": sum(len(v) for v in by_category.values()),
        "unique_terms": list(dict.fromkeys(med_terms)),
        "by_category": {cat: Counter(terms) for cat, terms in by_category.items()},
    }
