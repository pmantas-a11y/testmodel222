
from fastapi import FastAPI, Query
import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV

app = FastAPI(title="Tech Pattern Probability API")

def build_features(df):
    # Minimal feature set for API latency; mirrors the app roughly
    close = df['Close']
    rsi_len=14
    delta = close.diff()
    gain = (delta.clip(lower=0)).rolling(rsi_len).mean()
    loss = (-delta.clip(upper=0)).rolling(rsi_len).mean()
    rs = gain / (loss.replace(0, np.nan))
    rsi = 100 - (100 / (1 + rs))

    ma20 = close.rolling(20).mean()
    sd20 = close.rolling(20).std()
    bb_upper = ma20 + 2*sd20
    bb_lower = ma20 - 2*sd20
    bb_pctb = (close - bb_lower) / (bb_upper - bb_lower)
    bb_bw = (bb_upper - bb_lower) / ma20

    ema_fast = close.ewm(span=12, adjust=False).mean()
    ema_slow = close.ewm(span=26, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = macd_line - macd_signal

    f = pd.DataFrame({
        "rsi": rsi,
        "bb_pctb": bb_pctb,
        "bb_bw": bb_bw,
        "macd": macd_line,
        "macd_signal": macd_signal,
        "macd_hist": macd_hist,
        "ma_10d": close.rolling(10).mean(),
        "ma_20d": close.rolling(20).mean(),
        "ma_50d": close.rolling(50).mean(),
        "ma_100d": close.rolling(100).mean(),
        "ma_200d": close.rolling(200).mean(),
    }).dropna()
    return f

@app.get("/score")
def score(ticker: str = Query(...), horizon: int = Query(5), calib: str = Query("isotonic")):
    data = yf.download(ticker, period="10y", auto_adjust=True, progress=False).dropna()
    feat = build_features(data)
    fut = feat['rsi'].shift(-horizon)  # dummy to align
    y = (data['Close'].reindex(feat.index).shift(-horizon) > data['Close'].reindex(feat.index)).astype(int).iloc[:-horizon]
    X = feat.iloc[:-horizon]
    method = 'isotonic' if calib.lower().startswith('iso') else 'sigmoid'
    base = GradientBoostingClassifier(random_state=42)
    clf = CalibratedClassifierCV(base, method=method, cv=3)
    clf.fit(X, y)
    p_up = float(clf.predict_proba(feat.iloc[[-1]])[:,1][0])
    return {"ticker": ticker.upper(), "horizon": horizon, "calibration": method, "prob_up": p_up, "prob_down": 1.0 - p_up}
