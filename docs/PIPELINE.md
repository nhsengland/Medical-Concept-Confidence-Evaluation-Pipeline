# Clean Whisper MC-confidence case-study pipeline

## Pipeline map — Whisper case study vs model-agnostic

`word_confidence.csv` (`word, start, end, confidence…`) is the contract between the two
halves: **any ASR model that emits word-level confidence can replace the Whisper block**
and reuse the whole MC-confidence assessment pipeline unchanged.

```mermaid
flowchart TB
  subgraph prep [Model-agnostic - data preparation]
    prepD[prepare_primock57 - manifest and TextGrid refs]
    audioP[process_audio - Silero VAD]
  end
  subgraph wsp [Whisper case study only]
    inferW[run_inference_WP - whisper-timestamped, anti-hallucination decoder, logprob capture]
    confW[confidence_extraction_WP - 3 aggregation arms: conf_mean, conf_last, conf_first]
    armsW[arms comparison - which aggregation is best]
  end
  subgraph mcpipe [Model-agnostic - MC confidence assessment]
    normT[pre_process_transcript - symmetric ref and hyp + UK to US spelling]
    mcE[MC_extraction - segment or flat UMLS NER]
    joinA[MC_confidence_alignment - graded or flat join + concept rollup]
    metricsA[ASR_metrics - WER, Wing MC-WER + symmetric term list, concept MC error]
    validA[confidence_validity_analysis - AUROC, calibration, quadrants]
  end
  wcCSV[word_confidence.csv - model interface]

  prepD --> audioP --> inferW
  inferW --> confW --> wcCSV
  inferW --> normT
  wcCSV --> joinA
  normT --> mcE --> joinA
  joinA --> metricsA
  joinA --> validA
  validA --> armsW
```

- **Whisper-specific:** [`run_inference_WP.py`](../run_inference_WP.py) (whisper-timestamped +
  anti-hallucination decoder + logprob capture), [`confidence_extraction_WP.py`](../confidence_extraction_WP.py)
  (the 3 token-logprob aggregation arms), and the arms-comparison slice of the validity
  analysis. A future model would get its own `confidence_extraction_<model>.py` emitting
  the same `word_confidence.csv`.
- **Model-agnostic (proposed MC-confidence assessment pipeline):** dataset prep, VAD,
  symmetric transcript normalisation (incl. UK→US spelling), MC extraction (segment mode
  recommended; flat kept as baseline comparison evidence), MC–confidence alignment,
  MC metrics (WER, baseline MC-WER with its symmetric term lists, concept MC error rate),
  and AUROC / calibration / quadrant validity analysis.

> **Naming:** "baseline" refers to modules reused from
> [`nhsengland/ASR_Core20Plus5`](https://github.com/nhsengland/ASR_Core20Plus5)
> (`prepare_datasets.py`, `process_audio.py`,
> `run_inference.py`, `calculate_metrics.py`, `dataset_prepare/`). "baseline
> transcript normalisation" = its `pre_process_transcript`; "baseline MC-WER" =
> its `calc_mc_wer`; "baseline flat NER" = its whole-string scispaCy NER.

## Entrypoint (4-file smoke / ad-hoc)

Pass a local PriMock57 clone via `--primock_root` (must contain `audio/` and
`transcripts/`). In-memory Silero VAD via
[`process_audio.AudioProcessor`](../process_audio.py) (default **on** for this path).

Outputs (gitignored) go to `results/case_study_whisper/<timestamp>/` — per
consultation: raw hypothesis, normalised ref/hyp transcripts,
`word_confidence.csv`, tagged/join CSVs; plus `pooled/` metrics, calibration,
and arms comparison for review after the run.

```bash
python run_case_study_WP.py \
  --primock_root /path/to/primock57 \
  --consultations day1_consultation01,day4_consultation06,day2_consultation09,day5_consultation02 \
  --mc_mode both \
  --align_mode graded \
  --device cuda
```

Add `--no_vad` to skip in-memory VAD. Add `--channel doctor` or `--channel both` for other channels.

## Another ASR model (Phase 3 only)

Same Phase 3, entered at the `word_confidence.csv` contract instead of Whisper output.
The loader accepts `conf_mean`, `confidence` or `conf` for the headline column, and applies
the same baseline normalisation the reference receives.

```bash
python run_assessment.py \
  --word_confidence /path/to/word_confidence.csv \
  --reference_dir /path/to/primock57/transcripts \
  --mc_mode segment --align_mode graded
```

References are `<consultation_id>.TextGrid` or `<consultation_id>.txt` (one utterance per
line). Outputs match the case-study layout, minus the Whisper-only artefacts.

## Full PriMock57 (batch path)

Per-channel manifests (114 rows = 57 consultations × patient + doctor). No SoX mixed audio unless `--channel mixed`.

```bash
# 1) Manifests (per-channel WAV + TextGrid refs)
python prepare_datasets.py /path/to/datasets \
  --output_dir /path/to/output \
  --primock_channel both

# Or directly:
python dataset_prepare/prepare_primock57.py /path/to/datasets \
  --channel both --output_dir /path/to/output

# baseline mixed doctor+patient (requires SoX):
python dataset_prepare/prepare_primock57.py /path/to/datasets \
  --channel mixed --output_dir /path/to/output

# 2) Audio prep (VAD toggled in configs.yaml)
python process_audio.py /path/to/datasets \
  --config_path ./configs.yaml \
  --csv_dir /path/to/output/datasets \
  --output_dir /path/to/output

# 3) Case study on processed manifest (VAD already applied — default --no_vad)
python run_case_study_WP.py \
  --manifest /path/to/output/processed_audio/no_denoise_silero_filter_no_norm/primock57.csv \
  --channel patient \
  --all \
  --mc_mode both \
  --align_mode graded \
  --device cuda

# All 114 channel rows:
python run_case_study_WP.py \
  --manifest .../primock57.csv \
  --channel both --all ...
```

### VAD user control

| Path | Default in-memory VAD | Override |
|------|----------------------|----------|
| `--primock_root` (smoke) | **On** | `--no_vad` |
| `--manifest` (processed) | **Off** | `--vad` |
| Batch prep | `configs.yaml` → `audio_processing.vad.enabled` | edit config before `process_audio.py` |

## Stage modules

| File | Role |
|------|------|
| [`run_case_study_WP.py`](../run_case_study_WP.py) | Whisper case-study orchestrator |
| [`run_assessment.py`](../run_assessment.py) | Phase 3 entrypoint for any other model, from a supplied `word_confidence.csv` |
| [`mc_assessment.py`](../mc_assessment.py) | Model-agnostic Phase 3 core shared by both entrypoints; `load_word_confidence_csv` is the Phase 2/3 adapter (column aliases + baseline norm) |
| [`run_inference_WP.py`](../run_inference_WP.py) | whisper-timestamped + anti-hallucination decoder + logprob capture |
| [`process_audio.py`](../process_audio.py) | Silero VAD (used by case study + batch prep) |
| [`confidence_extraction_WP.py`](../confidence_extraction_WP.py) | `conf_mean` / `conf_last` / `conf_first` |
| baseline `dataset_prepare/custom_dataset.pre_process_transcript` | Ref/hyp normalisation (`apply_baseline_norm`) |
| [`MC_extraction.py`](../MC_extraction.py) | scispaCy `en_core_sci_lg` + UMLS; `--mc_mode segment\|flat\|both` |
| [`MC_confidence_alignment.py`](../MC_confidence_alignment.py) | Graded/flat join, concept rollup, substitution audit, graded-vs-flat diff, general all-word join |
| [`ASR_metrics.py`](../ASR_metrics.py) | WER, baseline `calc_mc_wer` (`mc_wer`) + `mc_wer_terms_*.csv` (symmetric term lists, hit/sub/del/ins), concept MC error (Metric 2), S/D/I |
| [`confidence_validity_analysis.py`](../confidence_validity_analysis.py) | AUROC, calibration PNG + `calibration_bins_*.csv` + ECE (equalwidth/quantile), quadrants |
| [`whisper_logprob.py`](../whisper_logprob.py) | Logprob capture helpers |

## Upstream modules (unchanged entrypoints)

This repo reuses modules from
[`nhsengland/ASR_Core20Plus5`](https://github.com/nhsengland/ASR_Core20Plus5):
`prepare_datasets.py`, `process_audio.py`, `run_inference.py`, `calculate_metrics.py`, `dataset_prepare/`
