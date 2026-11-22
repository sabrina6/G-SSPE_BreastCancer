# G-SSPE: Semantically Similar Patch Representation using Deep Features and GloVe Embeddings

Code, configuration files and fold assignments for the paper

> **G-SSPE: Semantically Similar Patch Representation using Deep Features and GloVe embeddings: Application to Breast Cancer Image Classification.** *International Journal of Signal and Imaging Systems Engineering* (under revision, manuscript IJSISE-333927).

G-SSPE represents a histopathology image as a 2D grid of patches. Each patch is described by frozen ResNet-50 features, quantised into visual words with a soft assignment, and embedded with a GloVe model trained on the 2D co-occurrence statistics of the visual words. The image representation (weighted mean of the patch embeddings) is classified with an RBF SVM. Everything is evaluated on BreakHis with a **patient-level nested cross-validation**.

## Pipeline

| Step | What it does | Where |
|---|---|---|
| 1. Patch grid + deep features | Each 700×460 image is covered by a regular grid of 10×15 patches of 48×48 px (native size, no resize). Each patch → torchvision ResNet-50 (ImageNet weights `IMAGENET1K_V2`), global average pooling, 2048-d (float16). | `notebooks/01_extract_patch_grid_features.ipynb` |
| 2. Visual vocabulary | Mini-batch k-means on the training patches (k = 700 at 40×/100×/200×, 1000 at 400×, 2500 for MI); soft assignment of each patch to its M nearest visual words (M = 4 at 40×, 3 otherwise) with weights ∝ exp(−β (d − d_min)/s), normalised to sum to 1. | `src/gsspe_cv.py` |
| 3. Visual GloVe | Soft co-occurrence matrix on the 2D grid (Chebyshev radius r, weight 1/distance); GloVe (glove-python, AdaGrad, lr 0.05, 50 epochs, seed 0); dimension d, radius r, x_max and α selected in the inner loop. | `src/gsspe_cv.py` |
| 4. Classifier | Image = mean over its patches of the weighted sum of the patch's word embeddings; standardisation; RBF SVM (C = 100, γ = 1e-4, balanced class weights). Other classifiers and RNNs in notebooks 03–04. | `src/gsspe_cv.py`, notebooks 03–04 |
| 5. Evaluation | 5 outer patient folds, inner patient-level validation for model selection, image- and patient-level metrics, patient-level bootstrap CIs, paired tests, calibration. | `src/gsspe_cv.py`, notebooks 06–07 |

The vocabulary **and** GloVe are re-fitted inside every fold, on training patients only. No information from the test patients is used for vocabulary construction, GloVe training, hyper-parameter selection or early stopping.

## Repository layout

```
configs/protocols.json      exact settings of every protocol (k, M, GloVe grid, SVM, seeds) + configuration selected per fold
folds/patient_folds.csv     patient → outer fold, and role (inner_train / inner_val / test) in each outer fold
folds/image_folds.csv       image → patient → outer fold (7,909 images)
src/gsspe_cv.py             G-SSPE + SVM and BoVW + SVM, patient-level nested CV (command line or notebook)
scripts/install_glove_python.py   builds glove-python (Cython)
scripts/metrics_tables.py         metric tables, calibration and bootstrap (same definitions for all models)
notebooks/
  01_extract_patch_grid_features.ipynb   patch grid + ResNet-50 features  -> p48_sgrid.h5 / .csv
  02_gsspe_svm_nested_cv.ipynb           G-SSPE + SVM and BoVW + SVM (main results)
  03_gsspe_other_classifiers.ipynb       G-SSPE with SVM, LR, KNN, RF, gradient boosting, XGBoost (same folds, same GloVe)
  04_gsspe_rnn_nested_cv.ipynb           G-SSPE + LSTM / BiLSTM / GRU and ResNet-50 + LSTM baseline (Optuna in the inner loop)
  05_cnn_vit_baselines.ipynb             frozen CNN / ViT baselines (ResNet-50, VGG16, VGG16-BN, InceptionV3, InceptionV4,
                                         Inception-ResNet-V2, Xception, EfficientNet-B3, EfficientNetV2-S, ResNeXt50,
                                         Wide-ResNet50-2, ViT-Tiny/16), same folds
  06_paired_comparisons.ipynb            paired tests between methods on the same folds
  07_metrics_tables.ipynb                metric tables, bootstrap CIs, calibration (Brier, ECE)
  08_leakage_control_image_split.ipynb   control experiment: image-level split + representation fitted on all images
```


## Data

1. Download BreakHis from the official page: <https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/>. The images are not redistributed here.
2. Run `notebooks/01_extract_patch_grid_features.ipynb` (GPU recommended). It writes, for each magnification, `resnet50/X{m}/p48_sgrid.h5` (one `(10, 15, 2048)` grid per image) and `p48_sgrid.csv` (`image_id, patient_id, label, magnification, grid_h, grid_w`).

**Patients.** BreakHis contains 82 patient folders but patient `14-13412` appears in two folders (ductal and lobular carcinoma). Folds are built on patient identifiers, so this patient is counted once: **81 patients (24 benign / 57 malignant), 7,909 images**. All images of a patient, at all magnifications, are in the same fold.

## Folds

`folds/patient_folds.csv` lists, for each patient, its diagnosis and subtype, its number of images per magnification, its outer test fold, and its role in each outer fold (`role_outer0` … `role_outer4`: `inner_train`, `inner_val` or `test`).

| Outer fold | Patients (B/M) | 40× | 100× | 200× | 400× | All |
|---|---|---|---|---|---|---|
| 1 | 17 (5/12) | 475 | 506 | 443 | 407 | 1,831 |
| 2 | 16 (4/12) | 356 | 339 | 353 | 324 | 1,372 |
| 3 | 16 (5/11) | 379 | 410 | 379 | 355 | 1,523 |
| 4 | 16 (5/11) | 394 | 411 | 415 | 378 | 1,598 |
| 5 | 16 (5/11) | 391 | 415 | 423 | 356 | 1,585 |
| Total | 81 (24/57) | 1,995 | 2,081 | 2,013 | 1,820 | 7,909 |

The folds are generated deterministically (`StratifiedKFold` on patient diagnosis, `shuffle=True`, seed 0; inner split of outer fold *o* with seed 100 + *o*, first inner fold used as validation). `src/gsspe_cv.py` recomputes them and stops if they differ from `folds/patient_folds.csv`. The same folds are used by all models (G-SSPE, BoVW, other classifiers, RNNs, CNN/ViT baselines).

## Installation

```bash
conda env create -f environment.yml      # or: pip install -r requirements.txt
conda activate gsspe
python scripts/install_glove_python.py    # glove-python (Cython, Linux; needs a C/C++ compiler)
```

Tested on Kaggle and Google Colab (Linux, Python 3.10–3.12). The GloVe/SVM part runs on CPU; feature extraction, RNNs and CNN baselines benefit from a GPU.

## Running

Command line (one protocol: `40`, `100`, `200`, `400` or `MI`):

```bash
python src/gsspe_cv.py --protocol 40 \
    --features /data/featuresx40p48gridresize0/resnet50/X40/p48_sgrid.h5 \
    --out results/x40_gsspe

python src/gsspe_cv.py --protocol MI \
    --features f40/p48_sgrid.h5 f100/p48_sgrid.h5 f200/p48_sgrid.h5 f400/p48_sgrid.h5 \
    --out results/mi_gsspe
```

or `notebooks/02_gsspe_svm_nested_cv.ipynb`. A run is check-pointed per fold: if it stops, re-run with the same `--out` to resume. `--estimate` runs one outer × one inner fold and extrapolates the total time.

Outputs: `predictions.csv` (probability of every test image, with its fold), `outer_results.csv` (metrics and selected configuration per outer fold), `inner_log.csv` (all inner-validation scores), `summary.txt`, `bootstrap_ci.csv`, `bootstrap_diff.csv`, `experiment_config.json`.

## Reproducibility settings

| Item | Value |
|---|---|
| Outer / inner folds | 5 / 1 hold-out (first of 5 stratified patient folds), seeds 0 and 100 + o |
| k-means | `MiniBatchKMeans`, 3 epochs, `random_state` 0 |
| Soft assignment | M nearest words, weights ∝ exp(−β (d − d_min)/s) with β = 1 and s = median gap between the M-th and the nearest word distance on 20,000 training patches; weights < 0.01 set to 0, then renormalised |
| GloVe | glove-python, AdaGrad, learning rate 0.05, 50 epochs, `random_state` 0; weighting f(x) = (x / x_max)^α for x < x_max, 1 otherwise; x_max ∈ {100, p50, p75} (p = percentile of training co-occurrence counts), α ∈ {0.5, 0.75, 1} |
| GloVe search | one-at-a-time around (d = 250, r = 3, x_max = 100, α = 0.5); grids per protocol in `configs/protocols.json` |
| Selection criterion | image-level balanced accuracy on the inner validation patients; among configurations within 0.005 of the best, the simplest is kept (smallest k, then d, then r) |
| SVM | features standardised on the training set; RBF, C = 100, γ = 1e-4, `class_weight="balanced"`, Platt probabilities, threshold 0.5 |
| Patient score | mean of the image probabilities of the patient |
| Bootstrap | 2,000 resamples of patients, stratified by diagnosis, seed 12345 |

The configuration selected in each outer fold is listed in `configs/protocols.json` (`selected_per_outer_fold`).

## Results (patient-level nested CV, mean ± SD over the 5 outer folds, %)

| Protocol | BoVW BAcc | BoVW AUC | BoVW patient AUC | G-SSPE BAcc | G-SSPE AUC | G-SSPE patient AUC |
|---|---|---|---|---|---|---|
| 40× | 81.93 ± 3.42 | 90.19 ± 5.09 | 89.73 ± 7.20 | 84.05 ± 6.74 | 91.90 ± 6.29 | 92.11 ± 7.35 |
| 100× | 83.46 ± 7.28 | 91.74 ± 4.17 | 97.04 ± 3.53 | 86.01 ± 5.75 | 94.38 ± 3.84 | 97.77 ± 3.94 |
| 200× | 79.97 ± 7.46 | 89.79 ± 5.49 | 94.13 ± 6.31 | 82.23 ± 10.83 | 90.74 ± 9.24 | 93.07 ± 9.47 |
| 400× | 80.07 ± 7.54 | 88.95 ± 7.87 | 92.79 ± 10.39 | 82.04 ± 10.98 | 89.60 ± 10.50 | 93.10 ± 11.45 |
| MI | 80.92 ± 6.32 | 90.66 ± 6.24 | 95.61 ± 4.73 | 83.53 ± 9.44 | 92.06 ± 7.40 | 95.25 ± 6.62 |

BAcc and AUC at image level. See the paper for confidence intervals, statistical tests and the other baselines.

## Citation

See `CITATION.cff`. Please cite the paper if you use this code.

## License

Code: MIT (see `LICENSE`). BreakHis is distributed by its authors under their own terms.
