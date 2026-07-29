# Docker helpers

## MC-WER (scispacy + UMLS)

The previous standalone `scripts/run_mc_wer_standalone.py` image entrypoint was
removed with experiment archives before handover.

Use the clean case-study pipeline instead (loads scispaCy UMLS in-process):

```bash
python run_case_study_WP.py \
  --primock_root /path/to/primock57 \
  --consultations day1_consultation01 \
  --mc_mode both --align_mode graded --device cuda
```

Baseline MC-WER and related artefacts are written under
`results/case_study_whisper/<timestamp>/` (gitignored).

`Dockerfile.mcwer` / `requirements-mcwer.txt` remain as a reference Linux env
for scispaCy + UMLS if you need a containerised dependency build later.
