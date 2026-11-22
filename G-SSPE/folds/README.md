# Fold assignments

* `patient_folds.csv` — one row per patient (81 identifiers; patient 14-13412 appears in two BreakHis folders, DC and LC, and is counted once):
  `patient_id, diagnosis, label_bin (1 = malignant), subtype, outer_fold (0–4, fold in which the patient is tested), n40, n100, n200, n400, role_outer0 … role_outer4`.
  `role_outer{o}` is the role of the patient when outer fold *o* is the test fold: `test`, `inner_train` (fit of vocabulary, GloVe and classifier during model selection) or `inner_val` (model selection).
* `image_folds.csv` — one row per image (7,909): `image_id, patient_id, label_bin, magnification, outer_fold`.

Generation: `StratifiedKFold(n_splits=5, shuffle=True, random_state=0)` on the patient diagnoses for the outer folds;
for outer fold *o*, `StratifiedKFold(n_splits=5, shuffle=True, random_state=100 + o)` on the training patients, the first fold being the inner validation set.
No patient appears in more than one of the training, validation and test sets of an outer fold.
