# Predictive Maintenance Using LSTM (NASA C-MAPSS)

How does the **input window size** (10, 30 or 50 cycles) affect LSTM-based **Remaining Useful Life (RUL)** prediction for turbofan engines?

* Main dataset: C-MAPSS **FD001** (Kaggle `behrad3d/nasa-cmaps`)
* Cross-dataset evaluation: **FD003** (never trained on)
* Framework: PyTorch

## Results (from the notebook run, seed 42)

| Model | Train RMSE | Val RMSE | FD001 test RMSE | FD001 test MAE |
|---|---|---|---|---|
| Average-RUL baseline | – | – | 41.94 | 34.83 |
| LSTM, window 10 | 17.18 | 15.54 | 17.97 | 12.29 |
| **LSTM, window 30** | 12.73 | 11.66 | **13.38** | **9.63** |
| LSTM, window 50 | 11.20 | 10.18 | 14.78 | 10.56 |

All three LSTMs beat the baseline on FD001 (by 57% to 68%). On **FD003** (second fault mode, no retraining) they do **not**:
RMSE is about 49 against 41.3 for the baseline, so transfer to the new fault type is poor.

Caveats: one seed per window, 100 test engines, no hyper-parameter tuning, so the 4.6-cycle gap between windows may be partly noise.

## Project layout

```
notebooks/   full experiment: loading, EDA, RUL labels, baseline, LSTM, window study, FD003
gui/app.py   Streamlit app that loads the trained models
tests/       unit tests for the windowing and the app's helpers
```

## Run it

```bash
pip install -r requirements.txt
jupyter notebook notebooks/Predictive_Maintenance_LSTM_CMAPSS.ipynb   # run all cells -> writes outputs/
streamlit run gui/app.py
```

The notebook downloads the data with `kagglehub`, trains the three models and saves them under `outputs/models/`
(these files are git-ignored because they are generated).

## GUI features

* Load `test_FD001.txt` or `test_FD003.txt` (upload or path), plus an optional `RUL_FDxxx.txt`
* Single engine: predicted RUL, Healthy / Warning / Critical status, RUL trajectory, error against a true RUL
* Window 10 / 30 / 50 or an **ensemble** (average of the three)
* Sensor explorer for any retained sensor
* Fleet overview: every engine ranked by urgency, status counts, CSV download
* With the RUL file: RMSE, MAE and a predicted-vs-true scatter plot
* Adjustable status thresholds (display only, not part of the research)

## Team

Kamran Khan, Awais, Yousf, Ahmed, Adil
