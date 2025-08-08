
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from datetime import datetime, timedelta

st.set_page_config(page_title="Tech Prob (Simple)", page_icon="✨", layout="wide")
st.title("✨ Technical Probability — Simple UI")

with st.sidebar:
    ticker = st.text_input("Ticker", "MSFT")
    horizon = st.number_input("Horizon (trading days)", 1, 60, 5)
    calib = st.radio("Calibration", ["Isotonic", "Platt (sigmoid)"], index=0)
    kelly_frac = st.slider("Kelly fraction", 0.05, 1.0, 0.25, 0.05)
    thresholds = st.text_input("Threshold ladder (comma separated)", "0.55,0.60,0.65")
    acct = st.number_input("Account equity ($)", min_value=1000, value=100000, step=1000)

    st.markdown("**Costs**")
    long_bps = st.number_input("Long round-trip (bps)", 0, 200, 10)
    short_bps = st.number_input("Short round-trip (bps)", 0, 300, 15)
    borrow_fee = st.number_input("Short borrow fee (annual %, prorated)", 0.0, 30.0, 2.0, 0.1)

    start_date = st.date_input("Start date", value=(datetime.today() - timedelta(days=365*8)))
    end_date = st.date_input("End date", value=datetime.today())

# Robust price loader

@st.cache_data(show_spinner=False)
def load_prices(ticker, start, end):
    import time, pandas as pd, numpy as np
    import yfinance as yf
    ticker = ticker.strip().upper()
    # Try 1: yfinance download with backoff
    for attempt in range(3):
        try:
            data = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False, threads=False)
            if isinstance(data, pd.DataFrame) and not data.empty:
                return data.dropna()
        except Exception:
            time.sleep(1.5 * (attempt+1))
    # Try 2: yfinance Ticker.history (sometimes works when download doesn't)
    try:
        T = yf.Ticker(ticker)
        data = T.history(start=start, end=end, auto_adjust=True)
        if isinstance(data, pd.DataFrame) and not data.empty:
            data = data.rename(columns={c: c.capitalize() for c in data.columns})
            return data.dropna()
    except Exception:
        pass
    # Try 3: Stooq (daily only), fallback symbol mapping (e.g., .us for US)
    try:
        import pandas as pd
        t = ticker.lower()
        if "." not in t:
            t = f"{t}.us"
        url = f"https://stooq.com/q/d/l/?s={t}&i=d"
        df = pd.read_csv(url)
        if not df.empty:
            df['Date'] = pd.to_datetime(df['Date'])
            df = df.set_index('Date').sort_index()
            df = df.rename(columns={'Open':'Open','High':'High','Low':'Low','Close':'Close','Volume':'Volume'})
            df = df.loc[(df.index >= pd.to_datetime(start)) & (df.index <= pd.to_datetime(end))]
            return df.dropna()
    except Exception:
        pass
    raise RuntimeError("Failed to load price data for ticker: %s. Try again, or change data source/dates." % ticker)


def rsi(series, length=14):
    d = series.diff()
    gain = d.clip(lower=0).rolling(length).mean()
    loss = -d.clip(upper=0).rolling(length).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def macd(series, fast=12, slow=26, signal=9):
    e1 = series.ewm(span=fast, adjust=False).mean()
    e2 = series.ewm(span=slow, adjust=False).mean()
    m = e1 - e2
    s = m.ewm(span=signal, adjust=False).mean()
    return m, s, m - s

def boll(series, n=20, k=2.0):
    ma = series.rolling(n).mean()
    sd = series.rolling(n).std()
    upper = ma + k*sd; lower = ma - k*sd
    pctb = (series - lower) / (upper - lower)
    bw = (upper - lower) / ma
    return pctb, bw

def cmf(df, n=20):
    clv = ((df['Close'] - df['Low']) - (df['High'] - df['Close'])) / (df['High'] - df['Low']).replace(0, np.nan)
    mfv = clv * df['Volume']
    return mfv.rolling(n).sum() / df['Volume'].rolling(n).sum()

def features(df):
    X = pd.DataFrame(index=df.index)
    X['rsi'] = rsi(df['Close'])
    macd_line, signal, hist = macd(df['Close'])
    X['macd'], X['macd_signal'], X['macd_hist'] = macd_line, signal, hist
    pctb, bw = boll(df['Close'])
    X['bb_pctb'], X['bb_bw'] = pctb, bw
    for w in [10,20,50,100,200]:
        ma = df['Close'].rolling(w).mean()
        X[f"mad_{w}d"] = (df['Close']-ma)/ma
    wk = df[['Close']].resample('W-FRI').last()
    for w in [10,20,50]:
        wk[f"ma_{w}w"] = wk['Close'].rolling(w).mean()
    wk = wk.reindex(df.index, method='ffill')
    for w in [10,20,50]:
        X[f"mad_{w}w"] = (df['Close']-wk[f"ma_{w}w"])/wk[f"ma_{w}w"]
    X['momentum'] = df['Close'].pct_change(10)
    X = X.dropna()
    return X

def labels(df, h):
    f = df['Close'].shift(-h)
    y = (f > df['Close']).astype(int)
    r = f/df['Close'] - 1.0
    return y.iloc[:-h], r.iloc[:-h]

def cost_adjust(ret_series, bps):
    return ret_series - (bps/10000.0)

try:
    px = load_prices(ticker, start_date, end_date)
    X = features(px)
    y, fwd = labels(px.loc[X.index], horizon)
    X = X.loc[y.index]

    tscv = TimeSeriesSplit(n_splits=5)
    oof = pd.Series(index=y.index, dtype=float)
    for tr, te in tscv.split(X):
        base = GradientBoostingClassifier(random_state=42)
        method = 'isotonic' if calib.startswith("Iso") else 'sigmoid'
        clf = CalibratedClassifierCV(base, method=method, cv=3).fit(X.iloc[tr], y.iloc[tr])
        oof.iloc[te] = clf.predict_proba(X.iloc[te])[:,1]
    auc = roc_auc_score(y, oof)
    brier = brier_score_loss(y, oof)

    # live probs
    base = GradientBoostingClassifier(random_state=42)
    method = 'isotonic' if calib.startswith("Iso") else 'sigmoid'
    clf = CalibratedClassifierCV(base, method=method, cv=3).fit(X, y)
    prob_up = float(clf.predict_proba(X.iloc[[-1]])[:,1][0])
    prob_dn = 1.0 - prob_up

    st.metric("Prob(UP)", f"{prob_up:.1%}")
    st.metric("Prob(DOWN)", f"{prob_dn:.1%}")
    c1, c2 = st.columns(2)
    c1.metric("ROC-AUC (OOF)", f"{auc:.3f}")
    c2.metric("Brier (OOF)", f"{brier:.3f}")

    # Ladders
    import numpy as np
    df_eval = pd.DataFrame({"proba": oof, "y": y, "fwd": fwd}).dropna()
    ths = [float(t.strip()) for t in thresholds.split(",") if t.strip()]
    def ladder(side="long"):
        rows = []
        for t in ths:
            if side=="long":
                cohort = df_eval.loc[df_eval['proba'] >= t]
                costs = long_bps
                rr = cohort['fwd'] - (costs/10000.0)
                y_side = (rr > 0).astype(int)
            else:
                cohort = df_eval.loc[df_eval['proba'] <= (1-t)]
                costs = short_bps + (borrow_fee/100.0)*(horizon/252.0)
                rr = -cohort['fwd'] - (costs/10000.0)
                y_side = (rr > 0).astype(int)
            if len(cohort) < 20:
                rows.append([t, len(cohort), np.nan, np.nan, np.nan, np.nan, np.nan])
                continue
            p = y_side.mean()
            gains = rr[rr>0]; losses = -rr[rr<=0]
            b = gains.mean()/losses.mean() if len(gains)>0 and len(losses)>0 else 1.0
            k = max(0.0, p - (1-p)/max(b,1e-6))
            k_use = k * kelly_frac
            last_price = float(px['Close'].iloc[-1])
            dollars = acct * k_use
            shares = int(dollars / last_price) if last_price>0 else 0
            rows.append([t, len(cohort), p, b, k, k_use, shares])
        cols = ["threshold","n","p(win)","b","kelly","deploy","shares"]
        return pd.DataFrame(rows, columns=cols)

    st.subheader("Long ladder")
    st.dataframe(ladder("long"))
    st.subheader("Short ladder")
    st.dataframe(ladder("short"))

    # live suggestion
    suggestion = ""
    ths_sorted = sorted(ths, reverse=True)
    long_trigger = next((t for t in ths_sorted if prob_up >= t), None)
    short_trigger = next((t for t in ths_sorted if prob_dn >= t), None)
    price = float(px['Close'].iloc[-1])
    if (long_trigger is not None) and (short_trigger is not None):
        suggestion = "Signals conflict (both ladders triggered). Reduce risk or skip."
    elif long_trigger is not None:
        k = [r for _,r in ladder("long").iterrows() if abs(r['threshold']-long_trigger)<1e-9][0]
        dollars = acct * float(k['deploy'])
        shares = int(dollars/price) if price>0 else 0
        suggestion = f"LONG ≥ {long_trigger:.2f} — ~${dollars:,.0f} (≈ {shares} sh)"
    elif short_trigger is not None:
        k = [r for _,r in ladder("short").iterrows() if abs(r['threshold']-short_trigger)<1e-9][0]
        dollars = acct * float(k['deploy'])
        shares = int(dollars/price) if price>0 else 0
        suggestion = f"SHORT ≥ {short_trigger:.2f} — ~${dollars:,.0f} (≈ {shares} sh)"
    else:
        suggestion = "No rung triggered."

    st.success(suggestion)

except Exception as e:
    st.error(f"Error: {e}")
