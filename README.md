# Does predictive uncertainty reduce sepsis false alarms across hospitals?

Code for the study *Does predictive uncertainty reduce sepsis false alarms across hospitals? Development and external validation of prediction models in intensive care* (Dahamou I, Daoui C; manuscript in preparation). Reserved Zenodo DOI, active once the archive is published: 10.5281/zenodo.25717912

It follows our earlier work on synthetic data, which must be cited with this code:

> Dahamou I, Elbazzazi A, Daoui C. A reproducible deep learning baseline for synthetic ICU sepsis-status classification with Monte Carlo dropout and simulated alert escalation. *Discover Applied Sciences*, 2026. doi:10.1007/s42452-026-10123-z

## Question

Hourly sepsis models are trained on 20,000 intensive care patients from Emory University Hospital (PhysioNet/Computing in Cardiology Challenge 2019, hospital system B). We test whether adding predictive uncertainty (Monte Carlo Dropout, deep ensembles) to an alarm rule detects more patients with sepsis than the predicted risk alone, **at the same false-alarm burden**, and whether uncertainty identifies wrong decisions better than the distance to the alarm threshold. The frozen models are then tested on 20,336 patients from hospital system A (Beth Israel Deaconess Medical Center, Boston; protocol amendment 1). A second external test on HiRID (Bern University Hospital, Switzerland) is planned if access is granted.

## Data

No data are included in this repository.

- **Challenge 2019** (open access, CC BY 4.0): Reyna et al., *Crit Care Med* 2020;48(2):210-217, doi:10.1097/CCM.0000000000004145; data doi:10.13026/v64v-d857. Hospital system B (Emory) is used for development, hospital system A (Beth Israel Deaconess) only as an external test. `src/download_challenge2019.py` downloads it and checks every file against the published MD5.
- **HiRID v1.1.1** (credentialed access, doi:10.13026/nkwc-js72). Requires PhysioNet credentialing and the HiRID data use agreement. Never commit HiRID data or derived patient-level files.

Data are stored outside the repository, by default in `C:/SepsisNet_data/challenge2019` and `C:/SepsisNet_data/hirid`; set `SEPSIS_DATA` and `HIRID_DATA` to change this.

## Contents

| Path | Content |
|---|---|
| `src/` | data loading, sepsis onset, patient-level split, features, LSTM, alarm rules, metrics, HiRID loader |
| `experiments/` | one script per analysis step (below) |
| `experiments/results/` | aggregate results (JSON), no patient-level data |
| `data/splits_seed2026.csv` | frozen patient-level split (training, validation, calibration, internal test) |
| `docs/PROTOCOL.md` | analysis protocol, including the external validation rules fixed before HiRID access (English translation) |
| `docs/PROTOCOLE.md` | original protocol in French (applies if the two differ) |
| `models/` | final frozen models: 10 LSTM weight files (128 units, dropout 0.3, seeds 1-10), gradient boosting (scikit-learn 1.8, joblib), and SHA-256 checksums |
| `tests/` | unit tests, including leakage checks |

## Reproducing the analyses

Python 3.13; `pip install -r requirements.txt`.

```
python src/download_challenge2019.py              # Challenge data, both hospitals
python src/describe_data.py                       # hourly table, frozen split, cohort description
python -m pytest -q tests

python experiments/step1_baseline.py              # logistic regression and gradient boosting (test split not loaded)
python experiments/step2_train.py SEED 128 0.3    # LSTM, for SEED = 1..10 (plus seed 0 for the configuration search)
python experiments/step2_evaluate.py 128 0.3      # alarm rules with and without uncertainty, validation split
python experiments/step2_errors_stratified.py 128 0.3

# internal test split: run once, with frozen models
python experiments/step3_predict_test.py SEED     # SEED = 1..10
python experiments/step3_predict_test.py boost
python experiments/step2_evaluate.py 128 0.3 test
python experiments/step2_errors_stratified.py 128 0.3 test
python experiments/step3_test_boosting.py test
python experiments/step3_calibration_subgroups.py # post hoc
python experiments/figures.py
python experiments/table_variables.py

# external test on hospital A: run once, with frozen models
python experiments/step5_bidmc_check.py           # description only, no model
python experiments/step5_bidmc_predict.py SEED    # SEED = 1..10, and boost
python experiments/step2_evaluate.py 128 0.3 bidmc
python experiments/step2_evaluate.py 128 0.3 bidmc nocensor
python experiments/step2_errors_stratified.py 128 0.3 bidmc
python experiments/step3_test_boosting.py bidmc
python experiments/step5_bidmc_matched_detail.py  # post hoc breakdown by model

# HiRID external test (credentialed users only, run locally)
python experiments/step4_hirid_check.py           # harmonisation check, prints aggregates only
python experiments/step4_hirid_predict.py SEED    # SEED = 1..10, and boost
python experiments/step2_evaluate.py 128 0.3 hirid
python experiments/step2_errors_stratified.py 128 0.3 hirid
python experiments/step3_test_boosting.py hirid
```

The scripts read models from `<SEPSIS_DATA>/models`. The files in `models/` are the ones used in the article. The LSTM input scaler is not stored: it is recomputed from the Emory training split, as in `step3_predict_test.py`. The prediction scripts also compare their output with the validation predictions saved by steps 1 and 2, so those steps must be run first. Load the `.joblib` file only from a source you trust, since this format can execute code.

Training the ten LSTM networks takes several hours on a CPU. Results may differ slightly across hardware and library versions.

## Licence

Code: MIT License (see `LICENSE`). The data are not covered by this licence: follow the terms of each database.
