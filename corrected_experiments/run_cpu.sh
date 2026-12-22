#!/bin/bash
cd /content
OUT=/content/drive/MyDrive/koa_results
for job in evaluate xaichecks; do
  echo "##### START $job (CPU) $(date)"
  python -u koa_job.py $job || echo "##### FAILED $job"
  echo "##### END $job $(date)"
done
echo "##### CPU_DONE $(date)"
