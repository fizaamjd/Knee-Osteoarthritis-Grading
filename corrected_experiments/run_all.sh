#!/bin/bash
# Runs every job in its own process; a failed job does not stop the rest.
cd /content
OUT=/content/drive/MyDrive/koa_results
mkdir -p $OUT
for job in "train ResNet50" "train InceptionResNetV2" "train Xception" "train DenseNet201" "scratch" "imagesplit" "evaluate" "xaichecks"; do
  echo "##### START $job $(date)"
  python -u koa_job.py $job || echo "##### FAILED $job"
  echo "##### END $job $(date)"
done
cp /content/koa_job.py /content/run_all.sh $OUT/
echo "##### ALL_DONE $(date)"
