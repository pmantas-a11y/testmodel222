
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from datetime import datetime, timedelta

st.set_page_config(page_title="Tech Pattern Probability", page_icon="📈", layout="wide")

st.title("📈 Technical Pattern Probability — ML, Calibrated Probs, Kelly‑lite, Long & Short, Scan, Patterns")

# -------------------- Sidebar controls --------------------
with st.sidebar:
    ticker = st.text_input("Primary ticker", value="MSFT")
    start_date = st.date_input("Start date", value=(datetime.today() - timedelta(days=365*8)))
    end_date = st.date_input("End date", value=datetime.today())
    horizon = st.number_input("Prediction horizon (trading days)", min_value=1, max_value=60, value=5, step=1)

    st.markdown("### Indicator params")
    rsi_len = st.number_input("RSI length", min_value=2, max_value=50, value=14)
    bb_len = st.number_input("Bollinger lookback", min_value=5, max_value=60, value=20)
    bb_std = st.number_input("Bollinger stdev", min_value=1.0, max_value=4.0, value=2.0, step=0.5)
    macd_fast = st.number_input("MACD fast", min_value=2, max_value=30, value=12)
    macd_slow = st.number_input("MACD slow", min_value=5, max_value=50, value=26)
    macd_signal = st.number_input("MACD signal", min_value=2, max_value=20, value=9)
    cmf_len = st.number_input("Chaikin Money Flow length", min_value=5, max_value=60, value=20)
    mom_len = st.number_input("Momentum length", min_value=2, max_value=60, value=10)
    anchor_date = st.text_input("Anchored VWAP anchor (YYYY-MM-DD, default = start_date)", value="")

    st.markdown("### Averages to include")
    weekly_ma_windows = [10, 20, 50]
    daily_ma_windows = [10, 20, 50, 100, 200]

    st.markdown("### Model & calibration")
    calib_method = st.radio("Probability calibration", options=["Isotonic (non-parametric)", "Platt (sigmoid)"], index=0)
    model_desc = "GradientBoosting + " + ("isotonic" if calib_method.startswith("Isotonic") else "sigmoid (Platt)")

    st.markdown("### Trade thresholds (ladder)")
    ladder_text = st.text_input("Threshold rungs (comma-separated)", value="0.55,0.60,0.65")
    try:
        ladder = sorted([float(x.strip()) for x in ladder_text.split(",") if x.strip()], reverse=False)
        ladder = [x for x in ladder if 0.5 <= x <= 0.95]
    except Exception:
        ladder = [0.55, 0.60, 0.65]

    st.markdown("### Costs / slippage (basis points)")
    long_entry_bps = st.number_input("Long entry cost (bps)", min_value=0, max_value=200, value=2)
    long_exit_bps = st.number_input("Long exit cost (bps)", min_value=0, max_value=200, value=2)
    short_entry_bps = st.number_input("Short entry cost (bps)", min_value=0, max_value=200, value=3)
    short_exit_bps = st.number_input("Short exit cost (bps)", min_value=0, max_value=200, value=3)
    borrow_bps_annual = st.number_input("Short borrow (annual, bps)", min_value=0, max_value=2000, value=50)

    st.markdown("### Sizing")
    account_equity = st.number_input("Account equity ($)", min_value=1000, value=100000, step=1000)
    price_per_share = st.number_input("Est. price per share (optional)", min_value=0.0, value=0.0, help="If left 0, we'll use latest close.")
    kelly_fraction = st.slider("Fraction of Kelly to deploy", min_value=0.05, max_value=1.0, value=0.25, step=0.05)

    st.markdown("### Scan")
    scan_tickers_text = st.text_input("Scan tickers (comma-separated)", value="MSFT,AAPL,AMZN,NVDA,GOOGL")

# -------------------- Utilities --------------------
def rsi(series, length=14):
    delta = series.diff()
    gain = (delta.clip(lower=0)).rolling(length).mean()
    loss = (-delta.clip(upper=0)).rolling(length).mean()
    rs = gain / (loss.replace(0, np.nan))
    out = 100 - (100 / (1 + rs))
    return out

def bollinger_bands(series, length=20, n_std=2.0):
    ma = series.rolling(length).mean()
    sd = series.rolling(length).std()
    upper = ma + n_std * sd
    lower = ma - n_std * sd
    pctb = (series - lower) / (upper - lower)
    bandwidth = (upper - lower) / ma
    return upper, lower, ma, pctb, bandwidth

def macd(series, fast=12, slow=26, signal=9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

def chaikin_money_flow(df, length=20):
    clv = ((df['Close'] - df['Low']) - (df['High'] - df['Close'])) / (df['High'] - df['Low']).replace(0, np.nan)
    mfv = clv * df['Volume']
    cmf = mfv.rolling(length).sum() / df['Volume'].rolling(length).sum()
    return cmf

def anchored_vwap(df, anchor_dt):
    m = df.index >= anchor_dt
    vol = df.loc[m, 'Volume'].astype(float)
    tp = ((df.loc[m, 'High'] + df.loc[m, 'Low'] + df.loc[m, 'Close']) / 3.0).astype(float)
    cum_vol = vol.cumsum()
    cum_pv = (tp * vol).cumsum()
    vwap = cum_pv / cum_vol
    full = pd.Series(index=df.index, dtype=float)
    full.loc[m] = vwap.values
    return full

def add_ma_features(df, windows):
    for w in windows:
        df[f"ma_{w}d"] = df['Close'].rolling(w).mean()
        df[f"mad_{w}d"] = (df['Close'] - df[f"ma_{w}d"]) / df[f"ma_{w}d"]
    return df

def add_weekly_ma_features(df, windows):
    wk = df[['Close']].resample('W-FRI').last()
    for w in windows:
        wk[f"ma_{w}w"] = wk['Close'].rolling(w).mean()
    wk = wk.reindex(df.index, method='ffill')
    for w in windows:
        df[f"ma_{w}w"] = wk[f"ma_{w}w"]
        df[f"mad_{w}w"] = (df['Close'] - df[f"ma_{w}w"]) / df[f"ma_{w}w"]
    return df

def build_features(df):
    df = df.copy()
    df['rsi'] = rsi(df['Close'], rsi_len)
    up, lo, bbma, bbpb, bbbw = bollinger_bands(df['Close'], bb_len, bb_std)
    df['bb_upper'] = up
    df['bb_lower'] = lo
    df['bb_ma'] = bbma
    df['bb_pctb'] = bbpb
    df['bb_bw'] = bbbw
    m_line, s_line, hist = macd(df['Close'], macd_fast, macd_slow, macd_signal)
    df['macd'] = m_line; df['macd_signal'] = s_line; df['macd_hist'] = hist
    df['cmf'] = chaikin_money_flow(df, cmf_len)
    df['momentum'] = df['Close'].pct_change(mom_len)
    df = add_ma_features(df, daily_ma_windows)
    df = add_weekly_ma_features(df, weekly_ma_windows)
    anchor = pd.to_datetime(anchor_date) if anchor_date else df.index[0]
    df['avwap'] = anchored_vwap(df, anchor)
    df['avwap_dev'] = (df['Close'] - df['avwap']) / df['avwap']
    df = df.dropna().copy()
    return df

def make_labels(df, horizon):
    future_close = df['Close'].shift(-horizon)
    y = (future_close > df['Close']).astype(int)
    ret = (future_close / df['Close'] - 1.0)
    return y.iloc[:-horizon], ret.iloc[:-horizon]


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

def fit_model(X, y, method):
    base = GradientBoostingClassifier(random_state=42)
    clf = CalibratedClassifierCV(base, method=method, cv=3)
    clf.fit(X, y)
    return base, clf

def evaluate_timeseries(X, y, method):
    tscv = TimeSeriesSplit(n_splits=5)
    oof_proba = pd.Series(index=y.index, dtype=float)
    importances = pd.Series(0.0, index=X.columns, dtype=float)
    for train_idx, test_idx in tscv.split(X):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
        base = GradientBoostingClassifier(random_state=42)
        clf = CalibratedClassifierCV(base, method=method, cv=3)
        clf.fit(X_tr, y_tr)
        oof_proba.loc[X_te.index] = clf.predict_proba(X_te)[:,1]
        try:
            base.fit(X_tr, y_tr)
            importances += pd.Series(base.feature_importances_, index=X.columns)
        except Exception:
            pass
    importances /= max(1, tscv.get_n_splits())
    mask = oof_proba.notna()
    auc = roc_auc_score(y.loc[mask], oof_proba.loc[mask]) if mask.sum() else np.nan
    brier = brier_score_loss(y.loc[mask], oof_proba.loc[mask]) if mask.sum() else np.nan
    acc = accuracy_score(y.loc[mask], (oof_proba.loc[mask] >= 0.5).astype(int)) if mask.sum() else np.nan
    return oof_proba, importances, auc, brier, acc

def apply_costs_to_returns(ret_series, entry_bps, exit_bps):
    # Convert bps to decimal costs and subtract round-trip
    cost = (entry_bps + exit_bps) / 10000.0
    return ret_series - cost

def apply_short_costs(ret_series, entry_bps, exit_bps, borrow_bps_annual, horizon):
    cost_rt = (entry_bps + exit_bps) / 10000.0
    borrow = (borrow_bps_annual / 10000.0) * (horizon / 252.0)
    return ret_series - cost_rt - borrow

def kelly_from_cohort(cohort_rets):
    # cohort_rets are realized returns for the strategy (already cost-adjusted)
    wins = cohort_rets[cohort_rets > 0]
    losses = cohort_rets[cohort_rets <= 0]
    p = len(wins) / len(cohort_rets) if len(cohort_rets) else np.nan
    avg_gain = wins.mean() if len(wins) else np.nan
    avg_loss = -losses.mean() if len(losses) else np.nan
    if np.isnan(p) or np.isnan(avg_gain) or np.isnan(avg_loss) or avg_loss == 0:
        return dict(p=np.nan, b=np.nan, kelly=np.nan)
    b = float(avg_gain / avg_loss)
    fstar = float(p - (1 - p) / max(b, 1e-9))
    fstar = float(np.clip(fstar, 0.0, 1.0))
    return dict(p=p, b=b, kelly=fstar)

def pattern_library(feat, y, fwd_ret, horizon):
    rows = []
    # BB squeeze: bandwidth in bottom decile
    bw_q10 = feat['bb_bw'].quantile(0.10)
    mask_squeeze = feat['bb_bw'] <= bw_q10
    rows.append(("BB squeeze (bw ≤ 10th pct)", mask_squeeze))

    # Golden cross / death cross 50d vs 200d
    ma50 = feat['ma_50d']; ma200 = feat['ma_200d']
    cross_up = (ma50 > ma200) & (ma50.shift(1) <= ma200.shift(1))
    cross_down = (ma50 < ma200) & (ma50.shift(1) >= ma200.shift(1))
    rows.append(("Golden cross (50d>200d)", cross_up))
    rows.append(("Death cross (50d<200d)", cross_down))

    # MACD line crosses signal
    macd_up = (feat['macd'] > feat['macd_signal']) & (feat['macd'].shift(1) <= feat['macd_signal'].shift(1))
    macd_down = (feat['macd'] < feat['macd_signal']) & (feat['macd'].shift(1) >= feat['macd_signal'].shift(1))
    rows.append(("MACD bull cross", macd_up))
    rows.append(("MACD bear cross", macd_down))

    # RSI oversold/overbought
    rows.append(("RSI ≤ 30", feat['rsi'] <= 30))
    rows.append(("RSI ≥ 70", feat['rsi'] >= 70))

    out = []
    for name, m in rows:
        idx = y.index.intersection(feat.index[m].index)
        if len(idx) >= 20:
            winrate = y.loc[idx].mean()
            avg_ret = fwd_ret.loc[idx].mean()
            n = len(idx)
            out.append(dict(pattern=name, n=n, winrate=float(winrate), avg_ret=float(avg_ret)))
    return pd.DataFrame(out).sort_values("n", ascending=False)

# -------------------- Main logic --------------------
try:
    px = load_prices(ticker, start_date, end_date)
    if px.shape[0] < 300:
        st.warning("Not much history. Models work better with at least ~300 trading days.")
    feat = build_features(px)
    y, fwd_ret = make_labels(feat, horizon)
    X = feat.loc[y.index].drop(columns=['Open','High','Low','Adj Close','Volume'], errors='ignore')
    X = X.select_dtypes(include=[np.number]).copy()

    method = 'isotonic' if calib_method.startswith("Isotonic") else 'sigmoid'
    oof_proba_up, importances, auc, brier, acc = evaluate_timeseries(X, y, method)

    # Refit and get current probs
    base, clf = fit_model(X, y, method)
    latest_x = X.iloc[[-1]]
    prob_up = float(clf.predict_proba(latest_x)[:,1][0])
    prob_down = 1.0 - prob_up

    st.subheader(f"Results for {ticker} — horizon {horizon}d ({model_desc})")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Prob(UP in horizon)", f"{prob_up:.1%}")
    c2.metric("Prob(DOWN in horizon)", f"{prob_down:.1%}")
    c3.metric("AUC (OOF)", f"{auc:.3f}" if not np.isnan(auc) else "n/a")
    c4.metric("Brier (OOF)", f"{brier:.3f}" if not np.isnan(brier) else "n/a")
    st.caption("Walk‑forward OOF probabilities; calibrated. Accuracy at 0.5 threshold is for reference only.")

    # Build cohort tables for ladder thresholds for long & short
    df_eval = pd.DataFrame({"proba_up": oof_proba_up, "y": y, "fwd_ret": fwd_ret}).dropna()
    df_eval["proba_down"] = 1.0 - df_eval["proba_up"]

    def ladder_table(side):
        rows = []
        for thr in ladder:
            if side == "long":
                cohort = df_eval.loc[df_eval['proba_up'] >= thr]
                # realized returns for long are fwd_ret
                rets = cohort['fwd_ret']
                rets_costed = apply_costs_to_returns(rets, long_entry_bps, long_exit_bps)
            else:
                cohort = df_eval.loc[df_eval['proba_down'] >= thr]
                # realized returns for short are -fwd_ret
                rets = -cohort['fwd_ret']
                rets_costed = apply_short_costs(rets, short_entry_bps, short_exit_bps, borrow_bps_annual, horizon)
            stats = kelly_from_cohort(rets_costed.dropna())
            rows.append(dict(
                threshold=thr, n=len(cohort),
                p_win=stats['p'] if stats['p']==stats['p'] else np.nan,
                payoff_b=stats['b'] if stats['b']==stats['b'] else np.nan,
                kelly=stats['kelly'] if stats['kelly']==stats['kelly'] else np.nan
            ))
        return pd.DataFrame(rows)

    st.markdown("#### Ladder — Long side")
    tab_long = ladder_table("long")
    st.dataframe(tab_long)

    st.markdown("#### Ladder — Short side")
    tab_short = ladder_table("short")
    st.dataframe(tab_short)

    # Live suggestion
    last_price = float(px['Close'].iloc[-1]) if price_per_share <= 0 else float(price_per_share)
    def best_live(side, prob_now, table):
        # pick highest threshold triggered
        trig = table.loc[table['threshold'] <= prob_now].copy()
        if trig.empty: return None
        row = trig.sort_values('threshold').iloc[-1]
        kelly_used = float(np.clip((row['kelly'] if pd.notna(row['kelly']) else 0.0) * kelly_fraction, 0, 1))
        dollar = account_equity * kelly_used
        shares = int(dollar / last_price) if last_price > 0 else 0
        return dict(threshold=row['threshold'], kelly=row['kelly'], kelly_used=kelly_used, dollar=dollar, shares=shares)

    long_live = best_live("long", prob_up, tab_long)
    short_live = best_live("short", prob_down, tab_short)

    st.subheader("Live sizing suggestion")
    if long_live and (not short_live or prob_up >= prob_down):
        st.success(f"**LONG** (Prob≥{long_live['threshold']:.2f}) — deploy ~{long_live['kelly_used']:.2%} (Kelly {long_live['kelly']:.2%}) → ~${long_live['dollar']:,.0f} ≈ {long_live['shares']} shares @ ${last_price:,.2f}.")
    elif short_live:
        st.warning(f"**SHORT** (Prob≥{short_live['threshold']:.2f}) — deploy ~{short_live['kelly_used']:.2%} (Kelly {short_live['kelly']:.2%}) → ~${short_live['dollar']:,.0f} ≈ {short_live['shares']} shares @ ${last_price:,.2f}.")
    else:
        st.info("No rung triggered at current probabilities.")

    # Patterns
    st.subheader("Pattern library — hit rates (historical)")
    pat = pattern_library(feat.loc[y.index], y, fwd_ret, horizon)
    if len(pat):
        st.dataframe(pat)
    else:
        st.write("Not enough occurrences for patterns.")

    # Top features
    st.subheader("Top features by importance (approx)")
    st.dataframe(importances.sort_values(ascending=False).head(15))

    # Scan
    st.subheader("Scan — latest probabilities & rung triggers")
    scan_df = []
    scan_tickers = [t.strip().upper() for t in scan_tickers_text.split(",") if t.strip()]
    for tk in scan_tickers[:30]:
        try:
            px2 = load_prices(tk, start_date, end_date)
            feat2 = build_features(px2)
            y2, fwd_ret2 = make_labels(feat2, horizon)
            X2 = feat2.loc[y2.index].drop(columns=['Open','High','Low','Adj Close','Volume'], errors='ignore').select_dtypes(include=[np.number])
            if len(X2) < 200: 
                continue
            _, _, _, _, _ = None, None, None, None, None
            base2, clf2 = fit_model(X2, y2, method)
            p_up2 = float(clf2.predict_proba(X2.iloc[[-1]])[:,1][0])
            p_dn2 = 1.0 - p_up2
            # choose side & rung
            def best_rung(prob_now, ladd):
                trig = [r for r in ladd if r <= prob_now]
                return max(trig) if trig else np.nan
            scan_df.append(dict(ticker=tk, prob_up=p_up2, prob_down=p_dn2, rung_long=best_rung(p_up2, ladder), rung_short=best_rung(p_dn2, ladder)))
        except Exception:
            pass
    if len(scan_df):
        st.dataframe(pd.DataFrame(scan_df).sort_values("prob_up", ascending=False))
    else:
        st.write("No scan results (insufficient history or download issue).")

    st.caption("All probabilities are model‑based estimates from historical technicals; use judgment and risk controls. Not financial advice.")

except Exception as e:
    st.error(f"Error: {e}")
    st.stop()
