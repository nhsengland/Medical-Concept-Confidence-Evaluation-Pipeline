#!/usr/bin/env python3
"""
Phase 3 MC-confidence assessment for any ASR model (model-agnostic entrypoint).

Takes a conformant `word_confidence.csv` (the Phase 2/3 interface) plus the
reference transcripts, and runs the same Phase 3 as the Whisper case study:

  1. Phase 2/3 adapter — read the CSV, map column names, apply the same
     baseline normalisation the reference receives
  2. MC_extraction — segment and/or flat UMLS tagging
  3. MC_confidence_alignment — graded and/or flat join + concept rollup
  4. ASR_metrics — WER, baseline MC-WER, concept MC error, S/D/I
  5. confidence_validity_analysis — AUROC, calibration, quadrants

No audio, no inference, no model dependency.

Example:
  python run_assessment.py \\
    --word_confidence /path/to/supplier_outputs \\
    --reference_dir /path/to/primock57/transcripts \\
    --mc_mode segment --align_mode graded
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import MC_extraction as mce
import mc_assessment as mcx

REFERENCE_SUFFIXES = (".TextGrid", ".textgrid", ".txt")


def discover_word_confidence_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    files = sorted(p for p in path.glob("**/*.csv") if p.name.startswith("word_confidence"))
    if not files:
        raise SystemExit(f"no word_confidence*.csv found under {path}")
    return files


def load_hypotheses(
    files: list[Path],
    d_configs: dict,
    *,
    apply_baseline_norm: bool,
    consultations: list[str] | None,
) -> dict[str, list[dict]]:
    """Read every input CSV into {consultation_id: normalised word rows}."""
    hypotheses: dict[str, list[dict]] = {}
    for f in files:
        for cid, rows in mcx.load_word_confidence_csv(
            f, d_configs, apply_baseline_norm=apply_baseline_norm
        ).items():
            if consultations and cid not in consultations:
                continue
            if cid in hypotheses:
                raise SystemExit(
                    f"consultation {cid!r} appears in more than one input file "
                    f"(second: {f}) — give each consultation a single CSV"
                )
            hypotheses[cid] = rows
    if not hypotheses:
        raise SystemExit("no consultations to assess — check --consultations / input files")
    return hypotheses


def resolve_reference(consultation_id: str, reference_dir: Path) -> list[str] | None:
    """Reference utterances for a consultation: TextGrid intervals or text lines."""
    for suffix in REFERENCE_SUFFIXES:
        candidate = reference_dir / f"{consultation_id}{suffix}"
        if not candidate.exists():
            continue
        if suffix.lower() == ".textgrid":
            return mce.reference_segments_from_textgrid(candidate)
        lines = [ln.strip() for ln in candidate.read_text(encoding="utf-8").splitlines()]
        return [ln for ln in lines if ln]
    return None


def write_run_readme(path: Path, *, consultations: list[str], mc_modes: list[str], align_modes: list[str]) -> None:
    text = f"""# MC-confidence assessment run (Phase 3 only)

Consultations: {", ".join(consultations)}
MC modes: {", ".join(mc_modes)}
Align modes: {", ".join(align_modes)}

Inputs were supplier-supplied `word_confidence.csv` files; no inference was run.

## Level 1 (NHS stakeholder) — start in `pooled/`
- `main_summary.csv` — WER, baseline MC-WER, concept MC error
- `results_concept_*.json` — AUROC + ECE
- `calibration_curve_concept_*.png` — calibration (dot size = bin sample size)
- `quadrants_concept_*.md` — high-confidence incorrect
- `mc_entities.json` — extracted MC list per consultation (ref + hyp)
- `results_word_general_*.json` — general (all-word) confidence AUROC baseline

## Level 2 (pipeline trust) — per consultation
- `*/reference_tagged_*.csv`, `*/hypothesis_tagged_*.csv` — do the MCs make sense?
- `*/mc_join_table_*.csv` — is the confidence on the right word?
- `*/mc_wer_terms_*.csv` — symmetric MC-WER term lists with hit/sub/del/ins ops
- `*/substitution_audit_*.csv` — substitution context
"""
    path.write_text(text, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--word_confidence",
        type=Path,
        required=True,
        help="word_confidence.csv, or a directory searched recursively for word_confidence*.csv",
    )
    ap.add_argument(
        "--reference_dir",
        type=Path,
        required=True,
        help="Directory of reference transcripts named <consultation_id>.TextGrid or .txt "
        "(.txt = one utterance per line)",
    )
    ap.add_argument(
        "--consultations",
        default="",
        help="Comma-separated consultation ids to assess (default: all found)",
    )
    ap.add_argument("--mc_mode", default="segment", help="segment | flat | both")
    ap.add_argument("--align_mode", default="graded", help="graded | flat | both")
    ap.add_argument("--out_dir", type=Path, default=ROOT / "results" / "assessment")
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
    )
    ap.add_argument(
        "--no_baseline_norm",
        action="store_true",
        help="Trust the supplied CSV as already normalised (skips the Phase 2/3 adapter's "
        "normalisation step; alignment is then only fair if the same normalisation was applied)",
    )
    ap.add_argument("--config", type=Path, default=ROOT / "configs.yaml")
    args = ap.parse_args()

    mc_modes = mcx.parse_modes(args.mc_mode, {"segment", "flat"})
    align_modes = mcx.parse_modes(args.align_mode, {"graded", "flat"})
    consultations = [c.strip() for c in args.consultations.split(",") if c.strip()]

    d_configs = mce.load_d_configs(args.config)
    files = discover_word_confidence_files(args.word_confidence)
    hypotheses = load_hypotheses(
        files,
        d_configs,
        apply_baseline_norm=not args.no_baseline_norm,
        consultations=consultations or None,
    )

    run_dir = args.out_dir / datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    write_run_readme(
        run_dir / "README.md",
        consultations=sorted(hypotheses),
        mc_modes=mc_modes,
        align_modes=align_modes,
    )

    nlp = linker = None
    if args.tagger == "umls":
        nlp, linker = mce.setup_umls_tagger()

    print(
        f"[run_assessment] consultations={len(hypotheses)} files={len(files)} "
        f"mc_mode={','.join(mc_modes)} align_mode={','.join(align_modes)} out={run_dir}"
    )

    all_metric_rows: list[dict] = []
    mc_entities: dict = {}
    assessed: list[str] = []

    for cid in sorted(hypotheses):
        hyp_rows = hypotheses[cid]
        reference_segments = resolve_reference(cid, args.reference_dir)
        if not reference_segments:
            print(
                f"[run_assessment] SKIP {cid}: no reference "
                f"{args.reference_dir}/{cid}{{{','.join(REFERENCE_SUFFIXES)}}}"
            )
            continue
        print(f"\n=== {cid} ===")
        per_c_metrics, cid_entities = mcx.assess_consultation(
            consultation_id=cid,
            out_dir=run_dir / cid,
            reference_segments=reference_segments,
            hyp_rows=hyp_rows,
            # Surface forms joined back up: segment mode sentence-splits this,
            # so hypothesis NER is only punctuation-aware if the supplier kept
            # punctuation in the `word` column.
            hyp_text_for_ner=" ".join(h["word"] for h in hyp_rows),
            mc_modes=mc_modes,
            align_modes=align_modes,
            nlp=nlp,
            linker=linker,
            d_configs=d_configs,
            channel=str(hyp_rows[0].get("channel", "") or ""),
        )
        all_metric_rows.extend(per_c_metrics)
        mc_entities[cid] = cid_entities
        assessed.append(cid)

    if not all_metric_rows:
        raise SystemExit("no consultation could be assessed — check --reference_dir")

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
        "word_confidence": str(args.word_confidence),
        "reference_dir": str(args.reference_dir),
        "consultations": assessed,
        "mc_modes": mc_modes,
        "align_modes": align_modes,
        "baseline_norm_applied": not args.no_baseline_norm,
        "tagger": args.tagger,
        "headline_arm": args.headline_arm,
        "calibration_bins": args.calibration_bins,
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\n[run_assessment] done → {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
