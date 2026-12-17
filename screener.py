"""
Core technical indicator, batch scanner, and IDX risk sizing engine (v2 - diagnostics & MultiIndex fix).
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf


def round_idx_tick(price: float, mode: str = "nearest") -> int:
    """Membulatkan harga ke fraksi harga resmi BEI (IDX)."""
    if price <= 0 or math.isnan(price):
        return 0
    if price < 200:
        tick = 1
    elif price < 500:
        tick = 2
    elif price < 2000:
        tick = 5
    elif price < 5000:
        tick = 10
    else:
        tick = 25

    ratio = price / tick
    if mode == "down":
        return int(math.floor(ratio) * tick)
    if mode == "up":
        return int(math.ceil(ratio) * tick)
    return int(round(ratio) * tick)


def calc_lot_size(capital_idr: float, risk_pct: float, entry: float, stop_loss: float) -> Tuple[int, float]:
    """Menghitung jumlah lot maksimal (1 lot = 100 lembar) sesuai batas risiko."""
    if capital_idr <= 0 or risk_pct <= 0 or entry <= stop_loss or stop_loss <= 0:
        return 0, 0.0
    risk_amount = capital_idr * (risk_pct / 100.0)
    risk_per_share = entry - stop_loss
    max_shares = risk_amount / risk_per_share
    max_lots_by_risk = int(max_shares // 100)
    max_lots_by_cap = int(capital_idr // (entry * 100))
    lots = max(0, min(max_lots_by_risk, max_lots_by_cap))
    position_value = lots * 100 * entry
    return lots, position_value


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Pastikan kolom OHLCV berbentuk datar (1D Series), aman untuk berbagai versi yfinance."""
    d = df.copy()
    if isinstance(d.columns, pd.MultiIndex):
        lvl0 = [str(x) for x in d.columns.get_level_values(0)]
        lvl1 = [str(x) for x in d.columns.get_level_values(1)]
        if "Close" in lvl0:
            d.columns = lvl0
        elif "Close" in lvl1:
            d.columns = lvl1
        else:
            d.columns = lvl0

    d = d.loc[:, ~d.columns.duplicated()]
    required = ["Open", "High", "Low", "Close", "Volume"]
    for col in required:
        if col not in d.columns:
            return pd.DataFrame()
        if isinstance(d[col], pd.DataFrame):
            d[col] = d[col].iloc[:, 0]
    return d[required].dropna(subset=["Close"])


def compute_indicators(df: pd.DataFrame, ut_key_value: float = 1.5, ut_atr_period: int = 10) -> pd.DataFrame:
    """Menghitung EMA, ADX, MACD, RSI, Stochastic, Bollinger Bands, Volume Ratio, ATR, dan UT Bot."""
    d = _normalize_ohlcv(df)
    if d.empty:
        return d

    close = d["Close"].astype(float)
    high = d["High"].astype(float)
    low = d["Low"].astype(float)
    vol = d["Volume"].astype(float)

    d["EMA20"] = close.ewm(span=20, adjust=False).mean()
    d["EMA50"] = close.ewm(span=50, adjust=False).mean()
    d["EMA200"] = close.ewm(span=200, adjust=False).mean()

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    d["MACD"] = ema12 - ema26
    d["MACD_Signal"] = d["MACD"].ewm(span=9, adjust=False).mean()
    d["MACD_Hist"] = d["MACD"] - d["MACD_Signal"]

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    d["RSI"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    lowest_14 = low.rolling(14).min()
    highest_14 = high.rolling(14).max()
    denom = (highest_14 - lowest_14).replace(0, np.nan)
    d["Stoch_K"] = ((close - lowest_14) / denom) * 100.0
    d["Stoch_D"] = d["Stoch_K"].rolling(3).mean()

    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    d["BB_Mid"] = bb_mid
    d["BB_Upper"] = bb_mid + 2.0 * bb_std
    d["BB_Lower"] = bb_mid - 2.0 * bb_std
    d["BB_Width"] = (d["BB_Upper"] - d["BB_Lower"]) / bb_mid.replace(0, np.nan)
    bb_width_pct = d["BB_Width"].rolling(60, min_periods=20).rank(pct=True)
    d["BB_Squeeze"] = bb_width_pct <= 0.25

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    d["ATR14"] = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_di = 100.0 * pd.Series(plus_dm, index=d.index).ewm(alpha=1 / 14, adjust=False).mean() / d["ATR14"].replace(0, np.nan)
    minus_di = 100.0 * pd.Series(minus_dm, index=d.index).ewm(alpha=1 / 14, adjust=False).mean() / d["ATR14"].replace(0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    d["ADX"] = dx.ewm(alpha=1 / 14, adjust=False).mean().fillna(0.0)
    d["Plus_DI"] = plus_di.fillna(0.0)
    d["Minus_DI"] = minus_di.fillna(0.0)

    d["Vol_MA20"] = vol.rolling(20).mean()
    d["Vol_Ratio"] = vol / d["Vol_MA20"].replace(0, np.nan)
    d["Value_IDR"] = close * vol
    d["Value_MA20_IDR"] = d["Value_IDR"].rolling(20).mean()

    atr_ut = tr.ewm(alpha=1 / ut_atr_period, min_periods=ut_atr_period, adjust=False).mean()
    n_loss = ut_key_value * atr_ut
    src = close.to_numpy()
    nl = n_loss.fillna(0.0).to_numpy()
    ts = np.zeros(len(d), dtype=float)
    for i in range(1, len(d)):
        prev_ts = ts[i - 1]
        if src[i] > prev_ts and src[i - 1] > prev_ts:
            ts[i] = max(prev_ts, src[i] - nl[i])
        elif src[i] < prev_ts and src[i - 1] < prev_ts:
            ts[i] = min(prev_ts, src[i] + nl[i])
        elif src[i] > prev_ts:
            ts[i] = src[i] - nl[i]
        else:
            ts[i] = src[i] + nl[i]
    d["UT_Stop"] = ts
    d["UT_Buy"] = (close > d["UT_Stop"]) & (close.shift(1) <= d["UT_Stop"].shift(1))
    d["UT_Sell"] = (close < d["UT_Stop"]) & (close.shift(1) >= d["UT_Stop"].shift(1))

    prev_swing_low = low.shift(1).rolling(10).min()
    d["Sweep_Bull"] = (low < prev_swing_low) & (close > prev_swing_low)

    return d


def evaluate_signal(
    ticker: str,
    df: pd.DataFrame,
    sector: str = "-",
    capital_idr: float = 10_000_000,
    risk_pct: float = 0.5,
) -> Optional[Dict]:
    """Menilai sinyal Buy/Sell berbasis regime ADX (Trending vs Sideways)."""
    if df is None or len(df) < 35:
        return None

    d = compute_indicators(df)
    if d.empty or len(d) < 35:
        return None

    last = d.iloc[-1]
    prev = d.iloc[-2]

    close = float(last["Close"])
    prev_close = float(prev["Close"])
    if close <= 0 or math.isnan(close):
        return None

    change_pct = ((close - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0
    adx = float(last["ADX"])
    rsi = float(last["RSI"])
    stoch_k = float(last["Stoch_K"]) if not pd.isna(last["Stoch_K"]) else 50.0
    vol_ratio = float(last["Vol_Ratio"]) if not pd.isna(last["Vol_Ratio"]) else 0.0
    val_ma20 = float(last["Value_MA20_IDR"]) if not pd.isna(last["Value_MA20_IDR"]) else 0.0
    atr = float(last["ATR14"]) if not pd.isna(last["ATR14"]) else close * 0.02

    regime = "Trending" if adx >= 20 else "Sideways"
    buy_score = 0
    sell_score = 0
    notes: List[str] = []

    if regime == "Trending":
        if close > last["EMA20"] and last["EMA20"] >= last["EMA50"]:
            buy_score += 2
            notes.append("Uptrend EMA20>EMA50")
        elif close < last["EMA20"] and last["EMA20"] <= last["EMA50"]:
            sell_score += 2
            notes.append("Downtrend EMA20<EMA50")

        if last["MACD"] > last["MACD_Signal"] and last["MACD_Hist"] >= prev["MACD_Hist"]:
            buy_score += 1
            notes.append("MACD Bullish")
        elif last["MACD"] < last["MACD_Signal"] and last["MACD_Hist"] <= prev["MACD_Hist"]:
            sell_score += 1
            notes.append("MACD Bearish")

        if bool(last["UT_Buy"]):
            buy_score += 2
            notes.append("UT Bot BUY Trigger")
        elif close > last["UT_Stop"]:
            buy_score += 1
        if bool(last["UT_Sell"]):
            sell_score += 2
            notes.append("UT Bot SELL Trigger")
        elif close < last["UT_Stop"]:
            sell_score += 1

        if vol_ratio >= 1.5 and change_pct > 0:
            buy_score += 1
            notes.append(f"Vol Spike {vol_ratio:.1f}x")
        elif vol_ratio >= 1.5 and change_pct < 0:
            sell_score += 1
            notes.append(f"Distribusi Vol {vol_ratio:.1f}x")
    else:
        if close <= last["BB_Lower"] * 1.02 or (rsi < 38 and stoch_k < 30):
            buy_score += 2
            notes.append("Oversold Area / Lower BB")
        if close >= last["BB_Upper"] * 0.98 or (rsi > 65 and stoch_k > 75):
            sell_score += 2
            notes.append("Overbought Area / Upper BB")

        if bool(last["BB_Squeeze"]):
            notes.append("BB Squeeze")
            if close > last["BB_Mid"] and vol_ratio >= 1.3:
                buy_score += 1
                notes.append("Breakout Prep")

        if bool(last["UT_Buy"]):
            buy_score += 1
            notes.append("UT Bot BUY")
        if bool(last["UT_Sell"]):
            sell_score += 1
            notes.append("UT Bot SELL")

    if bool(last["Sweep_Bull"]):
        buy_score += 1
        notes.append("Liquidity Sweep")

    net_score = buy_score - sell_score
    if net_score >= 4:
        signal = "STRONG BUY"
    elif net_score >= 2:
        signal = "BUY"
    elif net_score <= -4:
        signal = "STRONG SELL"
    elif net_score <= -2:
        signal = "SELL"
    else:
        signal = "NEUTRAL"

    risk_flag = ""
    if change_pct >= 18:
        risk_flag = "Waspada Dekat ARA"
    elif change_pct <= -12:
        risk_flag = "Waspada Dekat ARB"

    entry = round_idx_tick(close, "nearest")
    ut_stop_tick = round_idx_tick(float(last["UT_Stop"]), "down")
    atr_sl = round_idx_tick(close - 1.5 * atr, "down")

    if signal in ("BUY", "STRONG BUY") and 0 < ut_stop_tick < entry:
        sl = max(ut_stop_tick, atr_sl) if atr_sl < entry else ut_stop_tick
    else:
        sl = atr_sl if 0 < atr_sl < entry else round_idx_tick(close * 0.95, "down")

    risk_dist = max(entry - sl, entry * 0.01)
    tp1 = round_idx_tick(entry + 1.5 * risk_dist, "up")
    tp2 = round_idx_tick(entry + 2.5 * risk_dist, "up")
    lots, pos_val = calc_lot_size(capital_idr, risk_pct, entry, sl)

    return {
        "Ticker": ticker,
        "Sektor": sector,
        "Harga": int(round(close)),
        "Chg%": round(change_pct, 2),
        "Sinyal": signal,
        "Skor_Buy": buy_score,
        "Skor_Sell": sell_score,
        "Net_Skor": net_score,
        "Regime": regime,
        "ADX": round(adx, 1),
        "RSI": round(rsi, 1),
        "Vol_Ratio": round(vol_ratio, 2),
        "Val_MA20_Miliar": round(val_ma20 / 1e9, 2),
        "Entry": entry,
        "SL": sl,
        "TP1": tp1,
        "TP2": tp2,
        "Max_Lot": lots,
        "Nilai_Posisi_Rp": int(pos_val),
        "Risk_Flag": risk_flag,
        "Alasan": ", ".join(notes) if notes else "-",
    }


def _extract_ticker_df(data: pd.DataFrame, sym: str, num_symbols: int) -> pd.DataFrame:
    """Ambil DataFrame satu ticker dari hasil yf.download, tahan berbagai struktur MultiIndex."""
    if data is None or data.empty:
        return pd.DataFrame()
    if num_symbols == 1:
        return data
    if isinstance(data.columns, pd.MultiIndex):
        lvl0 = set(data.columns.get_level_values(0))
        lvl1 = set(data.columns.get_level_values(1))
        if sym in lvl0:
            return data[sym]
        if sym in lvl1:
            return data.xs(sym, axis=1, level=1)
    return pd.DataFrame()


def scan_idx_batch(
    tickers_df: pd.DataFrame,
    batch_size: int = 25,
    delay_sec: float = 0.8,
    period: str = "6mo",
    interval: str = "1d",
    capital_idr: float = 10_000_000,
    risk_pct: float = 0.5,
    progress_callback=None,
) -> Tuple[pd.DataFrame, Dict]:
    """Batch scan seluruh emiten di tickers_df dan kembalikan (DataFrame, diagnostics)."""
    if "ticker" not in tickers_df.columns:
        return pd.DataFrame(), {"ok": 0, "failed": 0, "errors": ["Kolom 'ticker' tidak ditemukan di CSV."]}

    records = tickers_df.to_dict("records")
    total = len(records)
    results: List[Dict] = []
    errors: List[str] = []
    failed = 0

    for start in range(0, total, batch_size):
        chunk = records[start : start + batch_size]
        yf_symbols = [f"{str(r['ticker']).strip().upper().replace('.JK', '')}.JK" for r in chunk if str(r.get("ticker", "")).strip()]
        sector_map = {str(r["ticker"]).strip().upper().replace(".JK", ""): str(r.get("sector", "-")) for r in chunk}

        data = None
        last_err = ""
        for attempt in range(2):
            try:
                data = yf.download(
                    tickers=yf_symbols,
                    period=period,
                    interval=interval,
                    group_by="ticker",
                    auto_adjust=True,
                    threads=False,
                    progress=False,
                )
                if data is not None and not data.empty:
                    break
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
                time.sleep(1.5 * (attempt + 1))

        if data is None or data.empty:
            failed += len(yf_symbols)
            if last_err:
                errors.append(f"Batch {start+1}-{start+len(yf_symbols)}: {last_err}")
            else:
                errors.append(f"Batch {start+1}-{start+len(yf_symbols)}: Data kosong dari Yahoo Finance.")
        else:
            for sym in yf_symbols:
                clean_ticker = sym.replace(".JK", "")
                try:
                    sub_df = _extract_ticker_df(data, sym, len(yf_symbols))
                    sub_df = sub_df.dropna(how="all")
                    row = evaluate_signal(
                        ticker=clean_ticker,
                        df=sub_df,
                        sector=sector_map.get(clean_ticker, "-"),
                        capital_idr=capital_idr,
                        risk_pct=risk_pct,
                    )
                    if row:
                        results.append(row)
                    else:
                        failed += 1
                except Exception as e:
                    failed += 1
                    if len(errors) < 5:
                        errors.append(f"{clean_ticker}: {type(e).__name__}: {e}")

        if progress_callback:
            progress_callback(min(start + batch_size, total), total)
        if start + batch_size < total:
            time.sleep(delay_sec)

    diag = {"ok": len(results), "failed": failed, "errors": errors[:5]}
    if not results:
        return pd.DataFrame(), diag

    out = pd.DataFrame(results)
    out = out.sort_values(by=["Net_Skor", "Vol_Ratio"], ascending=[False, False]).reset_index(drop=True)
    return out, diag


def fetch_single_stock(ticker: str, period: str = "6mo", interval: str = "1d") -> pd.DataFrame:
    """Ambil data historis satu emiten IDX untuk ditampilkan di tab chart."""
    sym = f"{ticker.strip().upper().replace('.JK', '')}.JK"
    df = yf.download(sym, period=period, interval=interval, auto_adjust=True, progress=False)
    if df is None or df.empty:
        return pd.DataFrame()
    return compute_indicators(df)