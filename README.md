# TCS Stock Price Forecasting
### A Comparative Study of Statistical and Machine Learning Models

Forecasting the daily closing price of **Tata Consultancy Services (TCS.NS)** using five models, ranging from a random-walk baseline to deep learning. All five are evaluated on the same 60-day held-out test set.

## Dataset
- **Source:** Yahoo Finance via `yfinance` (ticker `TCS.NS`)
- **Period:** 1 Jan 2015 – 29 May 2026 (2,815 trading days, no missing values)
- **Test set:** last 60 business days (9 Mar – 29 May 2026)

## Approach
1. **EDA:** price and volume trends. Open, High and Low have a correlation above 0.999 with Close (redundant), and Dividends and Stock Splits are almost always zero.
2. **Stationarity:** ADF test. The raw price is non-stationary (p = 0.62) and log price after one difference is stationary (p < 0.001), so **d = 1**.
3. **ACF/PACF:** no significant lags, so **p = 0, q = 0**, which gives ARIMA(0,1,0), a random walk.
4. **Statistical models:** ARIMA(0,1,0) and Holt's Linear Trend (damped).
5. **Granger causality:** past volume does not predict price (all p > 0.05), so VAR was skipped and volume was dropped.
6. **ML models:** Random Forest and XGBoost on lag features (1, 2, 3, 5, 10 days) and 7- and 21-day rolling mean and standard deviation, all shifted to avoid data leakage.
7. **Deep learning:** 2-layer LSTM (PyTorch) on a 60-day sliding window. The scaler is fit on training data only.
8. **30-day future forecast** with XGBoost (recursive).

## Results (60-day test set)

| Model | MAE (₹) | RMSE (₹) | MAPE |
|---|---|---|---|
| **LSTM** | 48.82 | 62.45 | **2.05%** |
| **XGBoost** | 50.25 | 65.08 | **2.13%** |
| Random Forest | 67.31 | 79.08 | 2.87% |
| Holt's Linear | 137.23 | 159.42 | 5.94% |
| ARIMA(0,1,0) | 137.23 | 159.42 | 5.94% |

![All models vs actual](all_models.png)

## Key takeaways
- **The random walk is the honest baseline.** ARIMA(0,1,0) predicts "tomorrow = today", and Holt's collapses to the same flat forecast.
- **ML models cut MAPE by about 65%** compared with the baseline. LSTM and XGBoost are effectively tied on this single test window.
- **Every modelling choice came from a test result.** The tests (ADF, ACF/PACF, Granger) decided each choice, not assumptions.
- **Limitation:** the recursive 30-day forecast flattens after a few days because tree models can't extrapolate beyond the patterns they learned, so read long-range forecasts as direction only. Results come from one test window and are not financial advice.

## How to run
Open `TCS_Stock_Forecasting.ipynb` in Google Colab or Kaggle (with Internet ON) and select **Run all**. The notebook downloads the data itself.

**Libraries:** Python, pandas, NumPy, statsmodels, scikit-learn, XGBoost, PyTorch, Matplotlib, yfinance

## Author
**Leeshal Princia Monteiro**, MSc Data Science, Dayananda Sagar University, Bengaluru
