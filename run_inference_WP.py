"""Whisper-timestamped inference with anti-hallucination decoder + logprob capture.

The upstream run_inference.py does HF Whisper without per-token logprobs.
This module is Whisper-specific for the MC-confidence case study.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

import whisper_logprob as wlp

MODEL_NAME = "large-v3"
LANGUAGE = "en"

DECODER_SETTINGS = {
    "language": LANGUAGE,
    "verbose": False,
    "condition_on_previous_text": False,
    "no_speech_threshold": 0.6,
    "compression_ratio_threshold": 2.4,
    "logprob_threshold": -1.0,
    "temperature": 0,
}


def resolve_device(choice: str = "auto") -> str:
    if choice == "cpu":
        return "cpu"
    if choice == "cuda":
        if not torch.cuda.is_available():
            print("[run_inference_WP] CUDA unavailable; using cpu")
            return "cpu"
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_audio_16k(path: Path) -> tuple[np.ndarray, int]:
    audio_np, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio_np.ndim > 1:
        audio_np = audio_np.mean(axis=1).astype(np.float32)
    if sr != 16000:
        raise RuntimeError(f"{path}: expected 16kHz audio, got {sr}")
    return audio_np.astype(np.float32), sr


def load_whisper_model(device: str, cache_dir: Path | None = None):
    import whisper_timestamped as whisper_ts

    wlp.install_logprob_capture()
    kwargs = {"device": device}
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        kwargs["download_root"] = str(cache_dir)
    model = whisper_ts.load_model(MODEL_NAME, **kwargs)
    return model, whisper_ts


def apply_vad(
    audio_np: np.ndarray,
    sr: int,
    *,
    enabled: bool = True,
    processor=None,
    threshold: float = 0.3,
) -> tuple[np.ndarray, bool, str | None]:
    if not enabled:
        return audio_np, False, None
    if processor is None:
        raise ValueError("apply_vad requires process_audio.AudioProcessor when enabled")
    y = torch.from_numpy(audio_np.astype(np.float32))
    filtered, note = processor.vad_filter_waveform(y, {"threshold": threshold})
    if filtered is None:
        return audio_np, False, note
    return filtered.numpy().astype(np.float32), True, None


def transcribe_raw(model, whisper_ts, audio_np: np.ndarray) -> dict:
    """Return full whisper-timestamped result (words carry token_logprobs after patch)."""
    return whisper_ts.transcribe(model, audio_np, **DECODER_SETTINGS)


def result_to_hyp_rows(result: dict) -> tuple[list[dict], list[str], str]:
    """Extract raw hyp word rows (pre baseline-norm) and segment/full text."""
    hyp_rows: list[dict] = []
    segment_lines: list[str] = []
    for seg in result.get("segments", []):
        words = seg.get("words", [])
        if words:
            line = " ".join(w.get("text", "") for w in words).strip()
        else:
            line = (seg.get("text") or "").strip()
        if line:
            segment_lines.append(line)
        for w in words:
            tlp = w.get("token_logprobs")
            hyp_rows.append(
                {
                    "hyp_idx": len(hyp_rows),
                    "word": w.get("text", ""),
                    "start": w.get("start"),
                    "end": w.get("end"),
                    "token_logprobs": list(tlp) if tlp else [],
                    "lib_confidence": w.get("confidence"),
                }
            )
    full_text = " ".join(segment_lines)
    return hyp_rows, segment_lines, full_text


def write_raw_outputs(
    out_dir: Path,
    *,
    consultation_id: str,
    result: dict,
    hyp_rows: list[dict],
    full_text: str,
    vad_applied: bool,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "hypothesis_raw.txt").write_text(full_text.rstrip() + "\n", encoding="utf-8")
    # Strip tensors for JSON
    serialisable = {
        "consultation_id": consultation_id,
        "vad_applied": vad_applied,
        "text": result.get("text"),
        "segments": result.get("segments"),
    }
    (out_dir / "hypothesis_raw.json").write_text(
        json.dumps(serialisable, indent=2, default=str), encoding="utf-8"
    )
    # Persist logprobs for confidence stage without re-transcription
    lean = []
    for r in hyp_rows:
        lean.append(
            {
                "hyp_idx": r["hyp_idx"],
                "word": r["word"],
                "start": r.get("start"),
                "end": r.get("end"),
                "token_logprobs": r.get("token_logprobs") or [],
                "lib_confidence": r.get("lib_confidence"),
            }
        )
    (out_dir / "hyp_words_raw.json").write_text(
        json.dumps(lean, indent=2), encoding="utf-8"
    )
