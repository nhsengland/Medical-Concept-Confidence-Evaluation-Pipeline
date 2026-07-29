#!/usr/bin/env bash
# Standalone MC-WER smoke was removed with archive/ before handover.
# Use the clean case-study path instead:
#   python run_case_study_WP.py --primock_root /path/to/primock57 ...
# which writes baseline MC-WER via ASR_metrics into results/case_study_whisper/.
set -euo pipefail
echo "docker/run_mcwer_docker.sh: standalone scripts/run_mc_wer_standalone.py was removed."
echo "Run MC-WER through: python run_case_study_WP.py --primock_root <PriMock57> ..."
exit 1
