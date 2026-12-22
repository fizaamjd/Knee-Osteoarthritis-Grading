# Corrected experiments (2026 revision)

This folder holds the corrected evaluation behind the revised paper
*Knee Osteoarthritis Severity Grading With Deep Learning: A Rigorous Patient-Level Evaluation of Four CNNs With Tested SHAP, LIME and Grad-CAM Explanations*.

The original 2024 notebooks in the repository root are kept for reference. Their scores are not independent test results: 2,834 of the 2,889 test images were byte-identical copies of training images, and the test folder was also used for early stopping.

## What changed

- Exact duplicates were removed before any split (SHA-256), leaving 5,946 knee images from 3,568 OAI participants.
- Images were split **by participant** (both knees of a person in the same set): 4,245 training, 845 validation and 856 test knees. The test set was used once.
- Four ImageNet-pretrained networks (ResNet-50, InceptionResNetV2, Xception, DenseNet-201) and their ensemble were evaluated with participant-level bootstrap confidence intervals.
- A controlled experiment retrained Xception on an image-level split of the same images to measure the effect of bilateral-knee overlap.
- Grad-CAM, LIME and SHAP maps were tested with a model-randomization check and deletion/insertion curves.

## Main results (internal test set, 856 knees)

| Model | Accuracy (%) | QWK | MAE |
|---|---|---|---|
| ResNet-50 | 65.9 | 0.824 | 0.396 |
| InceptionResNetV2 | 68.0 | 0.847 | 0.356 |
| Xception | 66.5 | 0.827 | 0.393 |
| DenseNet-201 | 70.3 | 0.862 | 0.329 |
| Ensemble | 71.5 | 0.865 | 0.319 |

The image-level split changed Xception's accuracy by 2.7 points (95% CI −2.0 to 7.5), so duplicates and test-set reuse, not bilateral overlap, caused most of the original inflation.

## Files

| Path | Contents |
|---|---|
| `koa_job.py` | Full pipeline: data checks, participant-level and image-level splits, training, evaluation, explanations and their checks (`python koa_job.py <job>`) |
| `run_all.sh`, `run_remaining.sh`, `run_cpu.sh` | Scripts used to run the jobs in Google Colab |
| `results/split.csv` | Every deduplicated image with participant ID, KL grade and split |
| `results/split_table.csv` | Images per grade and split |
| `results/probs/*.npy` | Test-set softmax probabilities of every model, in `split.csv` test order |
| `results/results.json` | Metrics with 95% participant-level bootstrap CIs |
| `results/leakage_experiment.json` | Image-level split experiment |
| `results/xai_checks.json` | Randomization and deletion/insertion results |
| `results/paired.py`, `results/paired_differences.json` | Paired bootstrap tests between models |
| `results/unpaired.py`, `results/imagesplit_vs_participant_diff.json` | Image-level vs participant-level difference |
| `results/xai_wilcoxon.json` | Wilcoxon tests between explanation methods |
| `results/figs.py` | Confusion-matrix and ROC figures (`FIG_DIR=out python figs.py`) |

## Reproducing

The data are the Knee Osteoarthritis Severity Grading dataset (Chen, Mendeley Data, doi:10.17632/56rmx5bjcr.1). `koa_job.py` expects the deduplicated images in `/content/koa_clean/<grade>/` and writes outputs to `/content/drive/MyDrive/koa_results`; set the `KOA_OUT` environment variable and `DATA` at the top of the script for other environments. Training used TensorFlow 2.21 on an NVIDIA T4 GPU with seed 42. The statistics scripts need only NumPy, pandas, SciPy and scikit-learn and run from `results/`.
