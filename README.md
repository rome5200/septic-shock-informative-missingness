# Informative missingness in early prediction of septic shock

Code for the preprocessing, model training, and analysis in:

> HyeHyeon Kim and Ju-Hyuck Han. **Quantifying the Contribution of Informative Missingness to Machine Learning-Based Early Prediction of Septic Shock.** *AI* (MDPI), 2026.

The study uses MIMIC-IV v3.1 to predict septic shock 6, 12, and 24 h ahead. It compares three input channels: clinical values (x<sub>t</sub>), measurement indicators (m<sub>t</sub>), and time since last measurement (Δt). The models are LSTM, GRU-D, and XGBoost.

## No data in this repository

This repository contains code only. MIMIC-IV is distributed by PhysioNet to credentialed users under a data use agreement. No raw data, derived data, model outputs, or patient-level predictions are included, and none should be added (see `.gitignore`). To run the code, obtain access at <https://physionet.org/content/mimiciv/3.1/>.

## Repository layout

Run every script from the repository root. Scripts read inputs from `01_data/` and write outputs to `01_data/` or `03_result/`. Both folders are created locally and are ignored by git.

```
02_scr/
  01_preprocessing/   cohort, shock labels, prediction times, x/m/Δt features, sensitivity-analysis inputs
  02_training/        LSTM, GRU-D, XGBoost (patient-level StratifiedGroupKFold)
  03_analysis/        bootstrap CIs, SHAP, ablation, calibration, decision curves, tables
  runners/            bash scripts that run training and its summary with the settings used in the paper
01_data/              (local, not tracked) MIMIC-IV extracts and intermediate files
03_result/            (local, not tracked) results
```

In each folder, numbered scripts are run in number order. Unnumbered scripts are shared modules that other scripts import or run; do not run them directly.

| Shared module | Used by |
|---|---|
| `01_preprocessing/dt_lookback_core` | `13_dt_lookback`, `14_dt_lookback_matched` |
| `02_training/train_utils`, `models`, `lstm_inputs` | all training scripts (model definitions, input preparation, training loop) |
| `03_analysis/shap_core` | `08_shap` |
| `03_analysis/ablation_summary_core` | `13_ablation_summary` |
| `03_analysis/calibration_core` | `14_calibration` |
| `03_analysis/dca_core` | `15_dca` |
| `03_analysis/baseline_core` | `16_baseline_table`, `18_window_signs` |

The shared modules keep default paths from an earlier cohort version. The numbered scripts replace those paths before running them.

Code comments and console messages are in Korean.

## Environment

The analyses were run with Python 3.11.16 and a CUDA GPU for the LSTM and GRU-D runs. See `requirements.txt` for package versions. The runners are bash scripts (Git Bash on Windows works). Set the interpreter with `PY=/path/to/python bash 02_scr/runners/<runner>.sh`. If `PY` is not set, the runners use `python`.

## Input data

1. **Extracted tables in `01_data/01_processed_files/`** (`|`-separated). These are `icustays`, `demog`, `abx`, `culture`, `microbio`, `chartevents`, `labs_ce`, `labs_le`, `vaso`, `uo`, `mechvent`, and `gcs_raw_extract` (comma-separated). Raw-table extraction and the suspected-infection definition follow the MIMIC-Sepsis pipeline (<https://github.com/yongh7/MIMIC-sepsis>), as stated in the paper. The extraction code itself is not part of this repository.
2. **`01_data/01_mimic_icu/inputevents.csv`** from MIMIC-IV `icu/inputevents`.

## Reproducing the paper

Run the steps below from the repository root, in this order.

### 1. Cohort and features

```bash
mkdir -p 01_data/02_sepsis_shock 01_data/03_model_input
python 02_scr/01_preprocessing/01_backfill_stay_id.py     # stay_id for antibiotics and cultures
python 02_scr/01_preprocessing/02_find_onset.py           # suspected infection time (Table 1)
python 02_scr/01_preprocessing/03_windowed_sofa.py        # SOFA in the -48 h to +24 h window
python 02_scr/01_preprocessing/04_shock_onset.py          # septic shock onset
python 02_scr/01_preprocessing/05_prediction_times.py     # prediction times (seed 42)
python 02_scr/01_preprocessing/06_features.py             # x/m/Δt features (Table 3)
python 02_scr/01_preprocessing/07_prior_shock_flags.py    # flag: shock criteria already met before prediction time
python 02_scr/01_preprocessing/08_exclusion_flags.py      # flags: SOFA correction, late shock
python 02_scr/01_preprocessing/09_final_cohort.py         # final cohort (Table 2)
```

`08_exclusion_flags` also has optional parts A–D that need out-of-fold predictions from an earlier model version. They are skipped when those files are absent. The flags used by `09_final_cohort` do not depend on them.

### 2. Main models (Tables 5, 6, 8, 10; Figure 4)

```bash
bash 02_scr/runners/01_main.sh     # LSTM (6 channel combinations), GRU-D, XGBoost at 6/12/24 h, then 02_bootstrap_multimodel
python 02_scr/03_analysis/01_bootstrap.py 03_result/review_midB/midB_lstm_stable \
  '01_data/23_model_input_midB/features_4ch_horizon_{h}h_midB.csv' \
  '01_data/23_model_input_midB/cohort_horizon_{h}h_midB.csv' 6,12,24     # Tables 5 and 6
```

### 3. Sensitivity analyses (Tables 8 and 9, Section 3.3)

Each runner builds its input when noted, trains, and writes the summary. Run the preprocessing listed under "Run first" before the runner.

| Runner | Run first | Analysis |
|---|---|---|
| `02_negative_redraws.sh` (runs `10_negative_redraws`) | | `03_redraw_summary` |
| `03_admit_matched.sh` | `12_admit_matched_cohort` | `02_bootstrap_multimodel` |
| `04_hourly.sh` (runs `11_hourly_cohort`) | | `04_bootstrap_hourly` |
| `05_dt_lookback.sh` | `13_dt_lookback` | `06_dt_lookback_compare` |
| `06_dt_lookback_matched.sh` | `12_admit_matched_cohort`, `14_dt_lookback_matched` | `07_dt_lookback_compare_matched` |
| `07_no_lactate.sh` | `15_no_lactate` | `02_bootstrap_multimodel` |
| `08_no_map.sh` (runs `16_no_map`) | | `02_bootstrap_multimodel` |

Lead time in the hourly design (Table 9), after `04_hourly.sh`:

```bash
python 02_scr/03_analysis/05_leadtime.py 03_result/review_midB/hourly/use 6,12,24 --B 2000 \
  --shock 01_data/02_sepsis_shock/shock_concurrent.csv
```

The paper reports the stay-wide hourly sample (`hourly/use`).

### 4. SHAP and input ablation (Section 3.5, Table 11; Figure 5)

```bash
python 02_scr/03_analysis/08_shap.py               # SHAP for the 6 h LSTM
python 02_scr/03_analysis/09_shap_summary.py       # channel share by predicted-risk tertile
python 02_scr/03_analysis/10_news2_groups.py       # NEWS2 at prediction time
python 02_scr/03_analysis/11_shap_by_news2.py      # channel share by NEWS2 group
bash   02_scr/runners/09_ablation.sh               # remove input units in SHAP order (12_ablation, 13_ablation_summary)
bash   02_scr/runners/10_ablation_pattern.sh       # remove measurement-pattern units only
```

### 5. Calibration, decision curves, and tables

```bash
python 02_scr/03_analysis/14_calibration.py         # Table 7, Figure 3
python 02_scr/03_analysis/15_dca.py                 # Tables 12 and 13, Figure 6
python 02_scr/03_analysis/16_baseline_table.py      # Tables 1 and 4
python 02_scr/03_analysis/17_patient_counts.py      # unique patients (Table 1)
python 02_scr/03_analysis/18_window_signs.py        # window-sign rows of Table 4
python 02_scr/03_analysis/19_shock_record_timing.py # Section 3.1
```

The plotting code for Figures 4 and 5 is not included; the values they show come from the steps above. Figures 1 and 2 were drawn by hand.

## Notes on the code

- **LSTM settings** (`01_train_lstm`; Section 2.4 of the paper): hidden size 64, batch 64, Adam with learning rate 1e-3, up to 50 epochs with early stopping on validation loss (patience 10), and seeds 42–46. Folds are split by patient with `StratifiedGroupKFold(5)`.
- **Changes for this release** (computation unchanged):
  - Absolute paths in `07_prior_shock_flags`, `08_exclusion_flags`, and the runners were replaced with paths relative to the repository root.
  - `08_exclusion_flags` skips its optional parts A–D when the earlier predictions are absent.
  - The runners no longer wait on each other's log files, which was a job queue on the original machine. Run them in the order above.

## Citation

If you use this code, please cite the paper above.

## License

MIT. See `LICENSE`. The license covers the code only; MIMIC-IV data remain subject to the PhysioNet data use agreement.
