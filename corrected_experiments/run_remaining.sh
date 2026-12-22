#!/bin/bash
# Remaining jobs after the GPU limit reset: leakage experiment, explanation figure, explanation checks.
cd /content
for job in imagesplit evaluate xaichecks; do
  echo "##### START $job $(date)"
  python -u koa_job.py $job || echo "##### FAILED $job"
  echo "##### END $job $(date)"
done
echo "##### ALL_DONE $(date)"
