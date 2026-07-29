# Medical-Concept Confidence Evaluation Pipeline

## Description

This repository implements a model-agnostic framework for assessing medical-concept
confidence in automatic speech recognition (ASR) transcripts of clinical consultations.

The framework links word-level ASR confidence scores to UMLS-linked medical concepts and  
produces candidate validity metrics, including:

1. **Medical-Concept Word Error Rate (MC-WER).** `(S + D + I) / N`, computed over the reference and hypothesis medical-term lists, where `N` is the number of unique reference medical-term units. Measures error volume restricted to medical terms and it is a supplementary metric to MC-confidence.
2. **Confidence discrimination (AUROC).** The area under the ROC curve for word-level confidence as a predictor of medical-concept correctness. Tests whether a higher confidence score discriminates correct from incorrect concepts. It is a validity measure of the confidence signal.
3. **Calibration (reliability curves and Expected Calibration Error).** Computed on medical concepts specifically. Tests whether stated confidence corresponds to observed correctness, e.g. whether concepts scored at 0.9 are in fact correct approximately 90% of the time.
4. **Confidence quadrants.** A 2×2 audit crossing confidence (high/low) against correctness (right/wrong). A qualitative complement to the above, used to characterise high-confidence-incorrect cases, i.e., errors a confidence-based review threshold would fail to flag.

The pipeline has three phases:


| Phase                                         | Scope                                                                     | Model-specific? |
| --------------------------------------------- | ------------------------------------------------------------------------- | --------------- |
| Phase 1 — Data preparation                    | Dataset preparation, audio processing, reference transcript normalisation | No              |
| Phase 2 — Inference and confidence extraction | ASR decoding and word-level confidence extraction for Whisper             | Yes             |
| Phase 3 — Confidence assessment               | MC extraction, MC-confidence alignment, MC metrics, confidence validity   | No              |


`word_confidence.csv` is the interface between Phase 2 and Phase 3. It is the only
supplier- and architecture-specific artefact: any ASR system that produces a conformant
`word_confidence.csv` can be assessed with the same downstream pipeline, by entering it at
Phase 3 through `run_assessment.py`.

The repository also contains a Whisper large-v3 case study, `run_case_study_WP.py`, which
demonstrates the full pipeline on PriMock57. The Whisper case study is the only
model-specific part of the codebase. It includes three subword-token-to-word confidence
aggregation methods:

- `conf_mean`
- `conf_first`
- `conf_last`

Everything downstream of `word_confidence.csv` is reusable across ASR models.

## Pipeline diagram

The diagram below shows each phase, what is model-specific, which stages are exploratory
comparison forks rather than the default path, and what each stage produces.

![MC-Confidence pipeline](docs/MC_Confidence_Pipeline_README.png)

## Prerequisites

- **Python 3.10** — see `.python-version`, which specifies Python 3.10.14.
- **Linux** — scispaCy and nmslib do not currently build reliably on macOS arm64 because of
pynini/OpenFST failures.
- **Recommended environment** — AWS WorkSpace `g4dn.xlarge`, NVIDIA Tesla T4, Ubuntu 22.04.
- **Git LFS** — PriMock57 audio files require Git LFS. Before using the dataset, run:

```bash
git lfs install
git lfs pull
```

## Getting started

### 1. Set up the environment

Install the pinned dependencies:

```bash
pip install -r requirements.txt
```

Linux is recommended; see the prerequisites above. There is no `environment.yml` in this
repository.

### 2. Replicate the Whisper case study

Run the validated single-mode pipeline:

```bash
python run_case_study_WP.py \
  --primock_root /path/to/primock57 \
  --consultations <id> \
  --mc_mode segment \
  --align_mode graded \
  --channel patient
```

`--primock_root` must point to a PriMock57 clone containing `audio/` and `transcripts/`.
Alternatively, use `--manifest` to provide a processed CSV manifest. One of the two is
required.

`--mc_mode segment --align_mode graded` are the defaults and the recommended
configuration. The alternative modes (`--mc_mode both`, `--align_mode both`) are
exploratory comparison forks; see [Extraction and alignment modes](#extraction-and-alignment-modes).

### 3. Evaluate other ASR models

To use the framework with another model or supplier, produce a `word_confidence.csv` file
with the schema below, then run Phase 3 on it with `run_assessment.py`. No audio, inference
or model dependency is involved.

```bash
python run_assessment.py \
  --word_confidence /path/to/word_confidence.csv \
  --reference_dir /path/to/reference_transcripts \
  --mc_mode segment \
  --align_mode graded
```

`--word_confidence` takes a single CSV or a directory searched recursively for
`word_confidence*.csv`. `--reference_dir` holds one reference per consultation, named
`<consultation_id>.TextGrid` or `<consultation_id>.txt` (one utterance per line).


| Column            | Requirement | Description                                                        |
| ----------------- | ----------- | ------------------------------------------------------------------ |
| `word`            | Required    | Emitted word in its original surface form                          |
| `conf_mean`       | Required    | Word-level confidence score between 0 and 1; may instead be named `confidence` or `conf` |
| `consultation_id` | Required unless each consultation has its own file | Identifier matching the reference transcript; otherwise taken from the enclosing folder name |
| `conf_first`      | Optional    | Whisper case study specific alternative confidence arm             |
| `conf_last`       | Optional    | Whisper case study specific alternative confidence arm             |
| `start`           | Optional    | Word start time; retained for reporting but not used for alignment |
| `end`             | Optional    | Word end time; retained for reporting but not used for alignment   |
| `channel`         | Optional    | Speaker channel; retained for reporting                            |


Alignment is based on word-sequence order rather than audio timestamps. Unknown columns are
ignored, and leading `# key=value` provenance lines are skipped.

`conf_mean` is the internal name of the headline arm, kept parallel with `conf_first`,
`conf_last` and `conf_min`. Suppliers are not obliged to adopt that name: the loader also
accepts `confidence` or `conf` for the same column.

If `conf_first` and `conf_last` are provided, the pipeline can compare the Whisper
aggregation arms as an exploratory experiment. If they are absent, headline validity uses
`conf_mean`, and the alternative arms remain empty at the concept level.

> **Segment mode and punctuation.** Segment-mode NER sentence-splits the hypothesis before
> tagging, so it is only punctuation-aware if the supplier keeps punctuation in the `word`
> column. Without punctuation, segment mode falls back to whole-string NER on the
> hypothesis side.

### Normalisation at the Phase 2/3 boundary

Reference and hypothesis transcripts must be normalised identically before they are tagged
and aligned, otherwise tokenisation and spelling variants are scored as recognition errors.
The normalisation itself is the baseline `pre_process_transcript` reused from
`nhsengland/ASR_Core20Plus5`, applied per word so that every word keeps its confidence.

Both entry points apply it, at the same point in the pipeline:

- **Whisper case study** — inside `build_word_confidence(..., apply_baseline_norm=True)`.
- **Any other model** — inside `mc_assessment.load_word_confidence_csv()`, the Phase 2/3
  adapter. It maps the supplier's column names onto the internal ones, checks that the
  confidence values are numeric and within [0, 1], and then applies the same
  normalisation. Pass `--no_baseline_norm` to `run_assessment.py` if the CSV was already
  normalised on the reference's terms.

### Medical concept-level confidence

Medical-concept-level aggregation is performed once, in `build_concept_join`. The function
rolls word-level scores up across the words contained in each concept span and calculates:

- Concept-level `conf_mean` (geometric mean across the concept's words)
- Concept-level `conf_min` (the weakest word in the concept span)
- Concept-level `conf_first`, when provided
- Concept-level `conf_last`, when provided

All available arms are rolled up, so users can experiment with which definition of
medical-concept confidence they want to treat as headline. Select it with
`--headline_arm {conf_mean,conf_min,conf_first,conf_last}`; the remaining arms are still
reported for comparison.

No additional model-specific adapter is required after a conformant `word_confidence.csv`
has been produced.

## Pipeline components


| Script or stage                            | Purpose                                                                                                                                      |
| ------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `prepare_datasets.py`                      | Phase 1: per-channel manifests and TextGrid reference transcripts; inherited unchanged                                                       |
| `process_audio.py`                         | Phase 1: Silero VAD and audio preparation; inherited unchanged                                                                               |
| `run_case_study_WP.py`                     | Whisper case study orchestrator: inference, confidence extraction, then Phase 3                                                              |
| `run_assessment.py`                        | Phase 3 entry point for any other model, driven by a supplied `word_confidence.csv`                                                          |
| `mc_assessment.py`                         | Model-agnostic Phase 3 core shared by both entry points, plus the Phase 2/3 CSV adapter                                                      |
| `run_inference_WP.py`                      | Whisper-timestamped inference and log-probability capture                                                                                    |
| `confidence_extraction_WP.py`              | Converts token confidence into word-level confidence arms and produces `word_confidence.csv`                                                 |
| `MC_extraction.py` — segment mode          | Extracts UMLS medical concepts from reference and hypothesis transcripts                                                                     |
| `MC_confidence_alignment.py` — graded mode | Performs the word join and the concept-level confidence roll-up                                                                              |
| `ASR_metrics.py`                           | Calculates WER, baseline MC-WER and concept MC error                                                                                         |
| `MC_extraction.py` — flat mode             | Exploratory: flat-NER comparison fork; enable with `--mc_mode both`                                                                          |
| `MC_confidence_alignment.py` — flat mode   | Exploratory: flat-aligner comparison fork; enable with `--align_mode both`                                                                   |
| `confidence_validity_analysis.py`          | Produces AUROC, calibration and confidence-quadrant analyses; runs at the end of every run. The aggregation-arm comparison (`write_arms_comparison_csv`) is exploratory and needs `conf_first` / `conf_last` |


### Extraction and alignment modes

`--mc_mode` **— how medical concepts are extracted.**

- `segment` (default): UMLS NER is run separately on each utterance — TextGrid turns for the reference, sentence-split text for the hypothesis. Concepts are recognised within their local context and entity spans cannot run across turn boundaries.
- `flat`: baseline behaviour, in which NER is run once over the whole transcript as a
single string.
- `both`: runs the two forks side by side. This is the exploratory comparison, and it
demonstrates that *how concepts are extracted changes the score* — the concept inventory,
and therefore every downstream metric, depends on how the transcript is segmented before
tagging.

`--align_mode` **— how reference and hypothesis words are matched.**

- `graded` (default): word-level Levenshtein alignment in which the substitution cost is
scaled by character-level similarity. A near miss such as *amoxicillin* / *amoxycillin*
is cheap and is kept as a substitution, so its confidence stays attached to the concept;
an unrelated word costs more than a deletion plus an insertion, so it is split apart
rather than matched.
- `flat`: legacy unit-cost Levenshtein, in which every non-identical word pair costs the
same.
- `both`: runs the two aligners side by side and emits a per-word diff. This is the  
exploratory comparison, and it demonstrates that *how reference and hypothesis are*  
*aligned changes which confidence attaches to a concept*.

## Outputs

Each run writes a timestamped directory: `results/case_study_whisper/<timestamp>/` for the
Whisper case study, `results/assessment/<timestamp>/` for `run_assessment.py`. Both are
gitignored. Every run also writes its own `README.md` describing that run's contents.

The outputs are organised in three levels of detail:

| Level | Where | What it answers |
|-------|-------|-----------------|
| 1 — headline | `pooled/main_summary.csv`, `pooled/results_concept_*.json`, `pooled/calibration_curve_*.png`, `pooled/quadrants_*.md`, `pooled/stakeholder_metrics.md` | What are the error rates, does confidence discriminate, is it calibrated, and how many concepts were confidently wrong? |
| 2 — pipeline trust | Per consultation: `reference_tagged_*.csv`, `hypothesis_tagged_*.csv`, `mc_join_table_*.csv`, `mc_concept_join_table_*.csv`, `mc_wer_terms_*.csv`, `substitution_audit_*.csv` | Do the extracted concepts make sense, and is the confidence attached to the right word? |
| 3 — appendix | `pooled/arms_comparison.csv`, `pooled/mc_mode_side_by_side.csv`, `pooled/stageB_align_side_by_side.csv`, per-consultation `word_confidence.csv` and normalised transcripts | How much do the aggregation arms and the exploratory forks change the answer? |

Sample size is reported two ways and the difference matters: `n_mc_concept` counts every
reference concept, while `n_mc_concept_scored` counts those that have a confidence value.
A concept the model deleted entirely has no hypothesis word, so it carries no confidence and
cannot enter AUROC or calibration, but it still counts as an error in the concept MC error
rate.

## Prior work

This pipeline extends the MC-WER framework described in
[nhsengland/ASR_Core20Plus5](https://github.com/nhsengland/ASR_Core20Plus5) by adding:

- A word-level confidence layer
- A model-agnostic interface between Phases 2 and 3

It inherits dataset handling and text normalisation from that codebase without
modification.

## Context and limitations

> **The pipeline was exercised end to end on a small test sample to confirm that it runs.
> No quantitative performance results are reported from this codebase.**
>
> Qualitative analysis found that the medical-concept extraction layer can produce context-blind false positives and asymmetric tagging between reference and hypothesis transcripts. 
>
> Consequently, metrics derived from the extracted concepts are not yet considered trustworthy.
>
> This limitation should be addressed using a clinician-approved gold-standard concept list
> before any pipeline output is treated as a performance estimate.

## Licence

This project is licensed under the MIT Licence. See [LICENSE](LICENSE).
