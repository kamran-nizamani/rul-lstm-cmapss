# Predictive Maintenance Using LSTM (NASA C-MAPSS)

![tests](https://github.com/kamran-nizamani/rul-lstm-cmapss/actions/workflows/tests.yml/badge.svg)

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

## Plots from the notebook run

![Sensors for three engines](docs/images/01_sensors_three_engines.png)
![Capped RUL label](docs/images/02_rul_label.png)
![FD001 RMSE by window](docs/images/03_fd001_rmse_by_window.png)
![FD003 predicted vs true](docs/images/04_fd003_pred_vs_true.png)
![FD003 trajectories](docs/images/05_fd003_trajectories.png)

## Project layout

```
notebooks/   full experiment: loading, EDA, RUL labels, baseline, LSTM, window study, FD003
gui/app.py       Streamlit app that loads the trained models
gui/rul_core.py  model, windowing and prediction helpers (no Streamlit dependency)
tests/           unit tests, including a check against the notebook's last-window protocol
docs/images/     plots produced by the notebook run
.github/         CI that runs the tests on every push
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
* **Single engine:** predicted RUL, Healthy / Warning / Critical status, RUL trajectory, error against a true RUL,
  sensor explorer, and a warning when the engine is shorter than the window (front-padded input)
* **Compare engines:** overlay the predicted RUL trajectories of up to six engines
* **Fleet overview:** every engine ranked by urgency, status counts, CSV download; with the RUL file also RMSE, MAE
  and a predicted-vs-true scatter plot
* **Experiment results:** the notebook's measured tables and plots (works even before models exist)
* Window 10 / 30 / 50 or an **ensemble** (average of the three)
* Adjustable status thresholds (display only, not part of the research)

## Limitations

One seed per window, 100 test engines per dataset, no hyper-parameter tuning. The FD003 explanation (an unseen second
fault mode) is a plausible reason, not something the notebook tests. A natural next step is repeating the window
experiment over several seeds and training on both datasets.

## Team

Kamran Khan, Awais, Yousf, Ahmed, Adil
