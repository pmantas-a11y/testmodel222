
# Technical Pattern Probability — Streamlit App

A minimal machine-learning app that uses classic technical indicators to estimate the probability a stock's **close will be higher after N trading days**.

## Features engineered
- RSI (14 by default)
- Bollinger Bands (MA, upper/lower, %B, bandwidth)
- MACD (12/26/9)
- Chaikin Money Flow (20)
- Momentum (N-day pct change)
- Daily MAs: 10/20/50/100/200 **and** deviations from each
- Weekly MAs: 10/20/50 **and** deviations from each
- Anchored VWAP (user-specified anchor; default = start date) and deviation

## Modeling
- Gradient Boosting classifier with **isotonic probability calibration**
- Walk-forward TimeSeriesSplit cross-validation (5 folds)
- Out-of-fold metrics: ROC-AUC, Brier score, accuracy
- Refit on all data to score the most recent bar and display the probability

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```


---

## 🚀 Deploy (free)

### Streamlit Community Cloud
1. Push this folder to a **public GitHub repo**.
2. Go to https://streamlit.io → "Deploy an app".
3. Select your repo and set **Main file path** to `app_simple.py` (or `app.py` for the full UI).
4. Click Deploy → you'll get a public URL in ~1–2 minutes.

### Hugging Face Spaces
1. Create a new **Space** → Type: *Streamlit*.
2. Connect your GitHub repo or upload these files.
3. It builds and gives you a public URL.

### API (optional)
Run `uvicorn fastapi_app:app --reload --port 8080` and call `GET /score?ticker=MSFT&horizon=5&calib=isotonic`.


## Simple UI

Run:
```bash
streamlit run app_simple.py
```

## Deploy to Streamlit Cloud

1. Create a new GitHub repo (e.g., `test-model556`).
2. Upload these files.
3. In Streamlit Community Cloud, set **Main file path** to `app_simple.py` and deploy.

## Quick publish to your repo

```bash
git init
git add .
git commit -m "Initial commit: tech pattern probability app"
git branch -M main
git remote add origin https://github.com/pmantas-a11y/test-model556.git
git push -u origin main
```
