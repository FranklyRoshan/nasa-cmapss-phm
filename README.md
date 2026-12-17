# NASA C-MAPSS Remaining Useful Life (RUL) Prediction

An end-to-end machine learning and deep learning Prognostics and Health Management (PHM) workflow for predicting how many operating cycles a turbofan engine has left before failure, built on the NASA C-MAPSS dataset. Everything lives in one notebook, `main.ipynb`.

The project benchmarks **five traditional ML models** and **five deep learning architectures**, tunes only the best of each family, picks one final model using validation data alone, retrains it on all training engines, and evaluates it once on the official test engines.

> **Status:** the notebook has not been run on the real dataset as part of this README. No results are listed here on purpose. Run the notebook and read the numbers from its own output (see [Results](#results)).

## Workflow

```
Data ingestion and cleaning
  -> engine-level train/validation split and RUL labels
  -> leakage-safe, operating-condition-aware preprocessing
  -> five ML models + five DL models at default settings
  -> pick the best ML model and the best DL model
  -> tune only those two
  -> pick one final model (validation-tail RMSE)
  -> retrain on all training engines -> save artifacts
  -> reload from disk -> predict test engines -> error analysis -> verification
```

## Notebook map

| # | Chapter | What it does |
|---|---|---|
| 1 | Environment setup | Imports, one configuration cell, reproducibility helpers, shared metric and training functions |
| 2 | Data ingestion | Loads the C-MAPSS files (`local`, `kaggle_api`, or `mysql`) |
| 3 | Pre-EDA domain ETL | Cleaning and integrity checks |
| 4 | Split, imputation, RUL labels | Engine-level train/validation split, piecewise-linear RUL target |
| 5 | EDA | Operating conditions, flat sensors, outliers |
| 6 | Leakage-safe preprocessing | Per-operating-condition normalization fitted on training rows only |
| 7 | EDA on normalized data | Checks after normalization |
| 8 | Feature engineering for ML | Sliding windows and per-window statistics |
| 9 | ML benchmarking | Linear Regression (baseline), Elastic Net, Random Forest, XGBoost, SVR |
| 10 | DL data preparation | Window tensors, DataLoader, training utilities, model factory |
| 11 | DL benchmarking | LSTM, GRU, CNN-LSTM, TCN, Temporal Transformer |
| 12 | Hyperparameter optimization | One ML search and one DL search, for the two winners only |
| 13 | Final model selection | Compare everything, choose one model, record its configuration |
| 14 | Final training and test evaluation | Retrain on all training engines, save, reload, predict, score |
| 15 | Error analysis and interpretation | Errors by RUL group, by condition, worst engines, permutation importance |
| 16 | Final project verification | Executable leakage, alignment, and artifact checks |

## Models

| Family | Models | Scaling |
|---|---|---|
| Traditional ML | Linear Regression, Elastic Net, Random Forest, XGBoost, SVR | `StandardScaler` inside a `Pipeline` for Elastic Net and SVR only |
| Deep learning | LSTM, GRU, CNN-LSTM, TCN, Transformer | Inputs normalized in preprocessing; target scaled by `RUL_CAP` |

SVR is **optional**: set `RUN_SVR = True` in section 1.3 to benchmark it, or leave it `False` (the default) to run with the four other ML models. Every later chapter and the verification checks adapt automatically.

No model is assumed to win. Selection is based only on validation results.

## Evaluation

- **Primary selection metric:** validation-tail RMSE, computed on validation rows whose true RUL is below `VALIDATION_TAIL`.
- **Secondary:** MAE, NASA asymmetric score, training time, parameter count.
- **NASA score convention:** `error = predicted - actual`. Early predictions are penalized with `exp(-error/13) - 1`, late ones with `exp(error/10) - 1`, so late predictions cost more.
- **Test labels** are uncapped and are read for the first time in section 14.9. They are never used for benchmarking, tuning, or selection.

## Data leakage safeguards

- Train/validation split is by **engine**, never by window.
- Imputer, operating-condition model, sensor selection, and scalers are fitted on training rows only, then applied by transform.
- Windows contain only past cycles of a single engine.
- Test inference uses one final window per test engine.
- ML hyperparameter search uses `GroupKFold` grouped by engine, scored on the validation-tail metric.
- Chapter 16 checks all of this in code, including a probe that rewrites future cycles and confirms past features do not change.

## Requirements

Python 3.10+ and the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

`python-dotenv`, `kagglehub`, and `sqlalchemy` are imported at the top of the notebook, so install them even when `DATA_SOURCE = "local"`. Only `pymysql` is specific to `DATA_SOURCE = "mysql"`.

## How to run

1. Install the packages and restart the kernel.
2. Open `main_refactored.ipynb` and edit section 1.3 if needed:

   | Setting | Meaning |
   |---|---|
   | `DATASET_ID` | `FD001`, `FD002`, `FD003`, or `FD004` |
   | `DATA_SOURCE` | `local`, `kaggle_api`, or `mysql` |
   | `RUL_CAP`, `WINDOW_SIZE` | Target cap (default 125) and window length (default 30) |
   | `EPOCHS`, `EARLY_STOPPING_PATIENCE` | Neural network training budget |
   | `ML_SEARCH_ITER`, `DL_SEARCH_ITER`, `TUNE_EPOCHS`, `CV_FOLDS` | Tuning budget |
   | `QUICK_RUN` | `True` shrinks epochs and searches for a smoke test only. Keep `False` for real results. |

3. For `local` data, put the C-MAPSS `train_*.txt`, `test_*.txt`, and `RUL_*.txt` files in the folder named by the `CMAPSS_DATA_DIR` environment variable. Artifacts are written to `CMAPSS_OUT_DIR` (default `artifacts/`).
4. Use **Restart & Run All**. Chapters depend on each other, so run them in order.

**Runtime note:** SVR training grows roughly with the square of the number of rows, so it is the slowest ML model. Neural networks run on CPU by default.

## Saved artifacts

Written to the artifact folder by Chapters 13 to 15:

| File | Content |
|---|---|
| `final_<model>_<dataset>.{joblib,json,safetensors}` | The final model (scikit-learn, XGBoost JSON, or network weights) |
| `final_preprocessor_<dataset>.joblib` | Imputer, condition model, live sensors, scalers, window size, RUL cap |
| `final_<model>_<dataset>_metadata.json` | Model name, configuration, feature names, file names, validation scores |
| `final_<model>_<dataset>_results.json` | Validation and test metrics |
| `model_comparison_<dataset>.csv` | Validation comparison of all models |
| `..._error_analysis.csv`, `..._permutation_importance.csv` | Chapter 15 outputs |

`load_final_artifacts(metadata_path)` and `predict_raw_engines(artifacts, raw_test_table)` in section 14.7 rebuild the model and predict from these files alone, without any notebook variables.

## Results

Not included. After a full run, the key outputs are:

- Section 9.7 and 11.6: benchmark tables for the ten models
- Section 12.7: initial versus optimized comparison
- Section 13.3: the selected final model
- Section 14.10: test RMSE, MAE, and NASA score
- Chapter 15: where the errors come from

## Known limitations

- **Single validation split.** Early stopping, tuning, and selection all use the same validation engines, so very small differences between models can be noise. Section 13.3 prints the margin to the runner-up.
- **ML and DL inputs differ.** ML features include the `cycle` counter (and condition label for multi-condition data); DL windows contain only sensor values.
- **RUL cap floor.** Test labels are uncapped while training targets are capped, so engines with true RUL above the cap add an unavoidable error. Section 15.2 quantifies it.
- **Validation tail is an approximation** of the test RUL distribution, which uses one random cut point per engine.
- **Permutation importance** shows what the model relies on, not physical causes of wear.

## Dataset

NASA C-MAPSS turbofan engine degradation simulation (FD001 to FD004). Cite the original source when using the data: Saxena, A., Goebel, K., Simon, D., and Eklund, N., "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation," PHM 2008.
