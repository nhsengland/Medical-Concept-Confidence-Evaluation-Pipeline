"""Whisper word-level confidence from captured token logprobs (three arms)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import whisper_logprob as wlp

WORD_CONF_FIELDS = [
    "hyp_idx",
    "word",
    "norm",
    "start",
    "end",
    "n_subtokens",
    "conf_mean",
    "conf_last",
    "conf_first",
    "lib_confidence",
]


def arms_from_raw_rows(raw_rows: list[dict]) -> list[dict]:
    out: list[dict] = []
    for r in raw_rows:
        tlp = r.get("token_logprobs") or []
        cm, cl, cf = wlp.conf_arms(tlp)
        word = r.get("word", "")
        out.append(
            {
                "hyp_idx": r.get("hyp_idx", len(out)),
                "word": word,
                "norm": wlp.normalise_word(word),
                "start": r.get("start", ""),
                "end": r.get("end", ""),
                "n_subtokens": len(tlp),
                "conf_mean": "" if cm is None else cm,
                "conf_last": "" if cl is None else cl,
                "conf_first": "" if cf is None else cf,
                "lib_confidence": r.get("lib_confidence", ""),
            }
        )
    return out


def apply_baseline_norm_keep_conf(rows: list[dict], d_configs: dict) -> list[dict]:
    """Apply baseline transcript normalisation per word; keep source confidence on tokens.

    "baseline" = the upstream ``pre_process_transcript`` from
    ``dataset_prepare/custom_dataset.py`` (upstream repo
    ``nhsengland/ASR_Core20Plus5``). Applied per word so the hypothesis is
    normalised the same way as the reference before alignment, while the
    token-level confidence arms captured at inference are preserved.
    """
    from dataset_prepare.custom_dataset import pre_process_transcript

    out: list[dict] = []
    for row in rows:
        norm_piece = pre_process_transcript(str(row["word"]), d_configs)
        for tok in norm_piece.split():
            if not tok:
                continue
            out.append(
                {
                    "hyp_idx": len(out),
                    "word": tok,
                    "norm": wlp.normalise_word(tok),
                    "start": row.get("start", ""),
                    "end": row.get("end", ""),
                    "n_subtokens": row.get("n_subtokens", 0),
                    "conf_mean": row.get("conf_mean", ""),
                    "conf_last": row.get("conf_last", ""),
                    "conf_first": row.get("conf_first", ""),
                    "lib_confidence": row.get("lib_confidence", ""),
                }
            )
    return out


def load_raw_hyp_words(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_word_confidence(path: Path, rows: list[dict], headers: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        for h in headers or []:
            f.write(f"# {h}\n")
        w = csv.DictWriter(f, fieldnames=WORD_CONF_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in WORD_CONF_FIELDS})


def build_word_confidence(
    raw_rows: list[dict],
    d_configs: dict,
    *,
    apply_baseline_norm: bool = True,
) -> list[dict]:
    rows = arms_from_raw_rows(raw_rows)
    if apply_baseline_norm:
        rows = apply_baseline_norm_keep_conf(rows, d_configs)
    return rows
