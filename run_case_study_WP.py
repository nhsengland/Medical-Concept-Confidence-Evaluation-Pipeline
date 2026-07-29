#!/usr/bin/env python3
"""
Whisper MC-confidence case-study pipeline (clean entrypoint).

Stages:
  1. Audio + Silero VAD (optional)
  2. run_inference_WP — whisper-timestamped + logprob capture
  3. baseline transcript normalisation — pre_process_transcript (ref + hyp)
  4. confidence_extraction_WP — conf_mean / last / first
  5-8. mc_assessment — Phase 3: MC extraction (segment/flat), MC-confidence
     alignment (graded/flat) + concept rollup, WER / MC-WER / concept MC error,
     AUROC / calibration / quadrants

Stages 5-8 are model-agnostic and shared with run_assessment.py, which runs
them from a supplier-supplied word_confidence.csv instead of Whisper output.

Example (4-file audit):
  python run_case_study_WP.py \\
    --primock_root /path/to/primock57 \\
    --consultations day1_consultation01,day4_consultation06,day2_consultation09,day5_consultation02 \\
    --mc_mode segment --align_mode graded --device cuda
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import MC_extraction as mce
import confidence_extraction_WP as conf_wp
import mc_assessment as mcx
import run_inference_WP as infer
from mc_assessment import load_configs, parse_modes  # noqa: F401  (kept importable here)

DEFAULT_CONSULTATIONS = [
    "day1_consultation01",
    "day4_consultation06",
    "day2_consultation09",
    "day5_consultation02",
]

# Require --primock_root (PriMock57 clone with audio/ + transcripts/) unless --manifest.
DEFAULT_PRIMOCK = None

_CONSULTATION_RE = re.compile(r"(day\d+_consultation\d+)")


def parse_consultation_id(path: Path | str) -> str:
    m = _CONSULTATION_RE.search(str(path))
    if m:
        return m.group(1)
    return Path(path).stem


def channels_for_arg(channel: str) -> list[str]:
    if channel == "both":
        return ["patient", "doctor"]
    return [channel]


def channel_of(job_id: str, channel_arg: str) -> str:
    """Resolve a job's channel: from the job_id suffix when --channel both."""
    if channel_arg == "both":
        if job_id.endswith("_patient"):
            return "patient"
        if job_id.endswith("_doctor"):
            return "doctor"
        return ""
    return channel_arg


def discover_jobs(
    consultations: list[str] | None,
    *,
    all_flag: bool,
    primock_root: Path,
    channel: str,
) -> list[tuple[str, Path, Path]]:
    audio_dir = primock_root / "audio"
    tg_dir = primock_root / "transcripts"
    ch_list = channels_for_arg(channel)
    if all_flag:
        ids = sorted(
            {
                p.stem.replace(f"_{ch}", "")
                for ch in ch_list
                for p in tg_dir.glob(f"*_{ch}.TextGrid")
            }
        )
    else:
        ids = consultations or DEFAULT_CONSULTATIONS

    jobs: list[tuple[str, Path, Path]] = []
    for cid in ids:
        for ch in ch_list:
            wav = audio_dir / f"{cid}_{ch}.wav"
            tg = tg_dir / f"{cid}_{ch}.TextGrid"
            job_id = f"{cid}_{ch}" if channel == "both" else cid
            if not tg.exists():
                print(f"[run_case_study_WP] SKIP {job_id}: missing TextGrid {tg}")
                continue
            if not wav.exists():
                print(f"[run_case_study_WP] SKIP {job_id}: missing audio {wav}")
                continue
            jobs.append((job_id, wav, tg))
    if not jobs:
        raise SystemExit("no consultations found — check --primock_root / LFS audio")
    return jobs


def discover_jobs_from_manifest(
    manifest: Path,
    consultations: list[str] | None,
    *,
    all_flag: bool,
    channel: str,
) -> list[tuple[str, Path, Path]]:
    df = pd.read_csv(manifest)
    if "channel" in df.columns and channel != "both":
        df = df[df["channel"].astype(str).str.lower() == channel]
    elif "channel" not in df.columns and channel != "both":
        suffix = f"_{channel}"
        df = df[df["audio"].astype(str).str.contains(suffix, regex=False)]

    if not all_flag and consultations:
        if "consultation_id" in df.columns:
            df = df[df["consultation_id"].isin(consultations)]
        else:
            df = df[
                df["audio"].astype(str).apply(parse_consultation_id).isin(consultations)
            ]

    jobs: list[tuple[str, Path, Path]] = []
    for _, row in df.iterrows():
        wav = Path(str(row["audio"]))
        if "textgrid" in row and pd.notna(row["textgrid"]):
            tg = Path(str(row["textgrid"]))
        elif "channel" in row and pd.notna(row["channel"]):
            ch_col = f"{str(row['channel']).lower()}_textgrid"
            if ch_col in row and pd.notna(row[ch_col]):
                tg = Path(str(row[ch_col]))
            else:
                print(f"[run_case_study_WP] SKIP {wav}: no textgrid for channel row")
                continue
        elif channel == "patient" and "patient_textgrid" in row:
            tg = Path(str(row["patient_textgrid"]))
        elif channel == "doctor" and "doctor_textgrid" in row:
            tg = Path(str(row["doctor_textgrid"]))
        else:
            print(f"[run_case_study_WP] SKIP {wav}: no textgrid column in manifest")
            continue

        cid = (
            str(row["consultation_id"])
            if "consultation_id" in row and pd.notna(row["consultation_id"])
            else parse_consultation_id(wav)
        )
        row_ch = (
            str(row["channel"]).lower()
            if "channel" in row and pd.notna(row["channel"])
            else channel
        )
        job_id = f"{cid}_{row_ch}" if row_ch in {"patient", "doctor"} else cid

        if not tg.exists():
            print(f"[run_case_study_WP] SKIP {job_id}: missing TextGrid {tg}")
            continue
        if not wav.exists():
            print(f"[run_case_study_WP] SKIP {job_id}: missing audio {wav}")
            continue
        jobs.append((job_id, wav, tg))

    if not jobs:
        raise SystemExit(f"no jobs from manifest {manifest} — check --channel / --consultations")
    return jobs


def build_vad_processor(config_path: Path, *, threshold: float):
    from process_audio import AudioProcessor

    configs = copy.deepcopy(load_configs(config_path))
    ap_cfg = configs.setdefault("audio_processing", {})
    vad_cfg = ap_cfg.setdefault("vad", {})
    vad_cfg["enabled"] = True
    vad_cfg.setdefault("method", "Silero")
    vad_cfg["threshold"] = threshold
    return AudioProcessor(configs)


def write_run_readme(path: Path, *, jobs: list, mc_modes: list[str], align_modes: list[str]) -> None:
    text = f"""# Whisper case-study run

Consultations: {", ".join(c for c, _, _ in jobs)}
MC modes: {", ".join(mc_modes)}
Align modes: {", ".join(align_modes)}

## Level 1 (NHS stakeholder) — start in `pooled/`
- `main_summary.csv` — WER, baseline MC-WER, concept MC error (per-channel pooled rows too)
- `results_concept_segment.json` — AUROC + ECE (main path)
- `calibration_curve_concept_segment.png` — calibration (dot size = bin sample size)
- `calibration_bins_concept_segment.csv` — raw per-bin table behind the curve
- `quadrants_concept_segment.md` — high-conf incorrect
- `mc_entities.json` — extracted MC list per consultation (ref + hyp)
- `results_word_general_*.json` — general (all-word) confidence AUROC baseline

## Sample sizes (N)
`n_mc_concept` counts every reference concept in the join table. Concepts
fully deleted by the model have no hypothesis word and therefore no
confidence, so they cannot enter AUROC/calibration: those use
`n_mc_concept_scored` / `N_scored`. Both are reported side by side; deletions
still count as errors in the concept MC error rate.

## Level 2 (pipeline trust) — per consultation + side-by-side
- `*/reference_tagged_{{segment|flat}}.csv` — do MCs make sense?
- `*/hypothesis_tagged_segment.csv` — punctuation-aware NER on raw ASR text;
  the flat variant keeps Wing-legacy junk spans on purpose (segment-vs-flat evidence)
- `*/mc_join_table_*.csv` — is confidence on the right word?
- `*/mc_wer_terms_*.csv` — symmetric MC-WER term lists with hit/sub/del/ins ops
- `*/substitution_audit_*.csv` — substitution context
- `pooled/mc_mode_side_by_side.csv` — numeric support for segment vs flat
- `pooled/stageB_align_side_by_side.csv` — graded vs flat join aligner (when --align_mode both)
- `pooled/align_graded_vs_flat_diff.csv` — row-level graded-vs-flat attribution diff
  with ±context (when --align_mode both)

## Level 3 (Whisper appendix)
- `pooled/arms_comparison.csv`
- `*/word_confidence.csv`, normalised transcripts
"""
    path.write_text(text, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--consultations",
        default=",".join(DEFAULT_CONSULTATIONS),
        help="Comma-separated consultation IDs (ignored if --all)",
    )
    ap.add_argument("--all", action="store_true", help="Run all consultations for --channel")
    ap.add_argument("--dataset", default="primock57")
    ap.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="baseline processed CSV (from process_audio); skips in-memory VAD by default",
    )
    ap.add_argument(
        "--primock_root",
        type=Path,
        default=DEFAULT_PRIMOCK,
        help="PriMock57 root (audio/ + transcripts/); required unless --manifest",
    )
    ap.add_argument(
        "--channel",
        choices=["patient", "doctor", "both"],
        default="patient",
        help="Audio/ref channel; both = patient + doctor jobs",
    )
    ap.add_argument("--mc_mode", default="segment", help="segment | flat | both")
    ap.add_argument("--align_mode", default="graded", help="graded | flat | both")
    ap.add_argument("--out_dir", type=Path, default=ROOT / "results" / "case_study_whisper")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument(
        "--vad",
        action="store_true",
        help="Enable in-memory Silero VAD (default on for --primock_root; off for --manifest)",
    )
    ap.add_argument("--no_vad", action="store_true", help="Disable in-memory Silero VAD")
    ap.add_argument("--vad_threshold", type=float, default=0.3)
    ap.add_argument("--tagger", choices=["umls", "skip"], default="umls")
    ap.add_argument("--high_conf", type=float, default=0.9)
    ap.add_argument("--low_conf", type=float, default=0.5)
    ap.add_argument(
        "--headline_arm",
        choices=["conf_mean", "conf_last", "conf_first", "conf_min"],
        default="conf_mean",
        help="Confidence arm used for calibration curve + quadrants",
    )
    ap.add_argument(
        "--calibration_bins",
        choices=["equalwidth", "quantile"],
        default="equalwidth",
        help="Calibration binning: equalwidth (fixed 0-1) or quantile (equal-count)",
    )
    ap.add_argument("--config", type=Path, default=ROOT / "configs.yaml")
    args = ap.parse_args()

    mc_modes = parse_modes(args.mc_mode, {"segment", "flat"})
    align_modes = parse_modes(args.align_mode, {"graded", "flat"})
    use_manifest = args.manifest is not None
    if args.no_vad:
        use_vad = False
    elif args.vad:
        use_vad = True
    elif use_manifest:
        use_vad = False
    else:
        use_vad = True
    device = infer.resolve_device(args.device)

    consultations = [c.strip() for c in args.consultations.split(",") if c.strip()]
    if use_manifest:
        jobs = discover_jobs_from_manifest(
            args.manifest,
            None if args.all else consultations,
            all_flag=args.all,
            channel=args.channel,
        )
    else:
        if args.primock_root is None:
            raise SystemExit(
                "pass --primock_root <PriMock57 clone with audio/ and transcripts/> "
                "or --manifest <processed CSV>"
            )
        jobs = discover_jobs(
            None if args.all else consultations,
            all_flag=args.all,
            primock_root=args.primock_root,
            channel=args.channel,
        )

    run_dir = args.out_dir / datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    write_run_readme(run_dir / "README.md", jobs=jobs, mc_modes=mc_modes, align_modes=align_modes)

    d_configs = mce.load_d_configs(args.config)
    nlp = linker = None
    if args.tagger == "umls":
        nlp, linker = mce.setup_umls_tagger()

    print(f"[run_case_study_WP] device={device} jobs={len(jobs)} vad={use_vad} out={run_dir}")
    model, whisper_ts = infer.load_whisper_model(device, cache_dir=ROOT / ".whisper_cache")
    audio_processor = None
    if use_vad:
        audio_processor = build_vad_processor(args.config, threshold=args.vad_threshold)

    all_metric_rows: list[dict] = []
    mc_entities: dict = {}

    for cid, wav, tg in jobs:
        print(f"\n=== {cid} ===")
        cid_channel = channel_of(cid, args.channel)
        cdir = run_dir / cid
        cdir.mkdir(parents=True, exist_ok=True)

        audio_np, sr = infer.load_audio_16k(wav)
        audio_np, vad_applied, vad_note = infer.apply_vad(
            audio_np,
            sr,
            enabled=use_vad,
            threshold=args.vad_threshold,
            processor=audio_processor,
        )
        if vad_note:
            print(f"  [vad] {vad_note}")

        result = infer.transcribe_raw(model, whisper_ts, audio_np)
        raw_rows, _segs, full_text = infer.result_to_hyp_rows(result)
        infer.write_raw_outputs(
            cdir,
            consultation_id=cid,
            result=result,
            hyp_rows=raw_rows,
            full_text=full_text,
            vad_applied=vad_applied,
        )

        hyp_conf = conf_wp.build_word_confidence(raw_rows, d_configs, apply_baseline_norm=True)
        conf_wp.write_word_confidence(
            cdir / "word_confidence.csv",
            hyp_conf,
            headers=[f"vad_applied={vad_applied}", f"device={device}"],
        )

        # Phase 3 (model-agnostic): MC extraction, alignment, metrics.
        per_c_metrics, cid_entities = mcx.assess_consultation(
            consultation_id=cid,
            out_dir=cdir,
            reference_segments=mce.reference_segments_from_textgrid(tg),
            hyp_rows=hyp_conf,
            hyp_text_for_ner=full_text,
            mc_modes=mc_modes,
            align_modes=align_modes,
            nlp=nlp,
            linker=linker,
            d_configs=d_configs,
            channel=cid_channel,
            extra_headers=[f"vad_applied={vad_applied}"],
        )
        all_metric_rows.extend(per_c_metrics)
        mc_entities[cid] = cid_entities

    # Pooled summaries + validity (model-agnostic Phase 3 tail)
    mcx.finalise_run(
        run_dir=run_dir,
        metric_rows=all_metric_rows,
        mc_entities=mc_entities,
        mc_modes=mc_modes,
        align_modes=align_modes,
        high_conf=args.high_conf,
        low_conf=args.low_conf,
        headline_arm=args.headline_arm,
        calibration_strategy=args.calibration_bins,
    )

    meta = {
        "run_dir": str(run_dir),
        "dataset": args.dataset,
        "consultations": [c for c, _, _ in jobs],
        "mc_modes": mc_modes,
        "align_modes": align_modes,
        "device": device,
        "vad": use_vad,
        "channel": args.channel,
        "headline_arm": args.headline_arm,
        "calibration_bins": args.calibration_bins,
        "manifest": str(args.manifest) if args.manifest else None,
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\n[run_case_study_WP] done → {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
