"""
Bot Crypto Otomatis — Event-Driven Trigger (LONG/BUY & SHORT/SELL).
Langsung kirim notif ke grup Tuban Academy (Topic: Big Crypto, ID 3)
begitu ada koin yang baru memicu sinyal di candle 15m yang sudah tutup.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import ccxt
import numpy as np
import pandas as pd

from telegram_bot import send_telegram_message

BOT_TOKEN = os.getenv("CRYPTO_TELEGRAM_BOT_TOKEN", "")
CHAT_ID = os.getenv("TELEGRAM_GROUP_CHAT_ID", "")
TOPIC_ID = os.getenv("CRYPTO_TELEGRAM_TOPIC_ID", "3")

PAIRS = [
    "BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT",
    "XRP/USDT", "DOGE/USDT", "AVAX/USDT", "SUI/USDT",
]
TIMEFRAME = "15m"
LIMIT = 150
CAPITAL_USDT = 1000.0
RISK_PCT = 0.25  # batas risiko 0.25% per trade


def fetch_ohlcv_with_fallback(symbol: str, timeframe: str = "15m", limit: int = 150) -> Tuple[Optional[pd.DataFrame], str]:
    """Coba tarik OHLCV dari Bybit, lalu fallback ke OKX / KuCoin / Gate.io jika geo-block."""
    exchanges = [
        ("bybit", ccxt.bybit),
        ("okx", ccxt.okx),
        ("kucoin", ccxt.kucoin),
        ("gateio", ccxt.gateio),
    ]
    for name, cls in exchanges:
        try:
            ex = cls({"enableRateLimit": True, "timeout": 10000})
            raw = ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
            if raw and len(raw) >= 60:
                df = pd.DataFrame(raw, columns=["Timestamp", "Open", "High", "Low", "Close", "Volume"])
                df["Timestamp"] = pd.to_datetime(df["Timestamp"], unit="ms", utc=True)
                return df, name
        except Exception:
            continue
    return None, "none"


def compute_crypto_indicators(df: pd.DataFrame, ut_key: float = 1.5, ut_atr: int = 10) -> pd.DataFrame:
    d = df.copy()
    c = d["Close"].astype(float)
    h = d["High"].astype(float)
    l = d["Low"].astype(float)
    v = d["Volume"].astype(float)

    d["EMA20"] = c.ewm(span=20, adjust=False).mean()
    d["EMA50"] = c.ewm(span=50, adjust=False).mean()

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    d["MACD"] = ema12 - ema26
    d["MACD_Signal"] = d["MACD"].ewm(span=9, adjust=False).mean()

    delta = c.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    loss = (-delta).clip(lower=0.0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    d["RSI"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    r_min = d["RSI"].rolling(14).min()
    r_max = d["RSI"].rolling(14).max()
    d["StochRSI"] = ((d["RSI"] - r_min) / (r_max - r_min).replace(0, np.nan)) * 100.0

    bb_mid = c.rolling(20).mean()
    bb_std = c.rolling(20).std()
    d["BB_Upper"] = bb_mid + 2.0 * bb_std
    d["BB_Lower"] = bb_mid - 2.0 * bb_std

    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    d["ATR14"] = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    d["Vol_Ratio"] = v / v.rolling(20).mean().replace(0, np.nan)

    # UT Bot Alerts
    atr_ut = tr.ewm(alpha=1 / ut_atr, min_periods=ut_atr, adjust=False).mean()
    nl = (ut_key * atr_ut).fillna(0.0).to_numpy()
    src = c.to_numpy()
    ts = np.zeros(len(d), dtype=float)
    for i in range(1, len(d)):
        p = ts[i - 1]
        if src[i] > p and src[i - 1] > p:
            ts[i] = max(p, src[i] - nl[i])
        elif src[i] < p and src[i - 1] < p:
            ts[i] = min(p, src[i] + nl[i])
        elif src[i] > p:
            ts[i] = src[i] - nl[i]
        else:
            ts[i] = src[i] + nl[i]
    d["UT_Stop"] = ts
    d["UT_Buy"] = (c > d["UT_Stop"]) & (c.shift(1) <= d["UT_Stop"].shift(1))
    d["UT_Sell"] = (c < d["UT_Stop"]) & (c.shift(1) >= d["UT_Stop"].shift(1))

    # Liquidity Sweep (bullish & bearish)
    prev_low = l.shift(1).rolling(10).min()
    prev_high = h.shift(1).rolling(10).max()
    d["Sweep_Long"] = (l < prev_low) & (c > prev_low)
    d["Sweep_Short"] = (h > prev_high) & (c < prev_high)
    return d


def evaluate_trigger(symbol: str, df: pd.DataFrame, exchange: str) -> Optional[Dict]:
    """Hanya memicu notif pada candle 15m TERAKHIR YANG SUDAH TUTUP (iloc[-2])."""
    d = compute_crypto_indicators(df)
    last = d.iloc[-2]  # candle yang baru saja close

    price = float(last["Close"])
    atr = float(last["ATR14"]) if not pd.isna(last["ATR14"]) else price * 0.01
    stoch = float(last["StochRSI"]) if not pd.isna(last["StochRSI"]) else 50.0
    vol_ratio = float(last["Vol_Ratio"]) if not pd.isna(last["Vol_Ratio"]) else 1.0

    direction = ""
    reasons: List[str] = []

    if bool(last["UT_Buy"]) and price >= last["EMA50"] * 0.995:
        direction = "LONG / BUY"
        reasons.append("UT Bot BUY Trigger")
        if bool(last["Sweep_Long"]):
            reasons.append("Liquidity Sweep Low")
        if last["MACD"] > last["MACD_Signal"]:
            reasons.append("MACD Bullish")
        if stoch < 80:
            reasons.append(f"StochRSI {stoch:.0f}")
    elif bool(last["UT_Sell"]) and price <= last["EMA50"] * 1.005:
        direction = "SHORT / SELL"
        reasons.append("UT Bot SELL Trigger")
        if bool(last["Sweep_Short"]):
            reasons.append("Liquidity Sweep High")
        if last["MACD"] < last["MACD_Signal"]:
            reasons.append("MACD Bearish")
        if stoch > 20:
            reasons.append(f"StochRSI {stoch:.0f}")
    else:
        return None

    if vol_ratio >= 1.3:
        reasons.append(f"Vol {vol_ratio:.1f}x")

    risk_dist = max(1.5 * atr, price * 0.004)
    if direction == "LONG / BUY":
        sl = price - risk_dist
        tp1 = price + 1.5 * risk_dist
        tp2 = price + 2.5 * risk_dist
    else:
        sl = price + risk_dist
        tp1 = price - 1.5 * risk_dist
        tp2 = price - 2.5 * risk_dist

    risk_usdt = CAPITAL_USDT * (RISK_PCT / 100.0)
    pos_usdt = risk_usdt / (risk_dist / price) if price > 0 else 0.0

    return {
        "symbol": symbol,
        "exchange": exchange.upper(),
        "direction": direction,
        "price": price,
        "sl": sl,
        "tp1": tp1,
        "tp2": tp2,
        "rsi": float(last["RSI"]),
        "vol_ratio": vol_ratio,
        "pos_usdt": pos_usdt,
        "risk_usdt": risk_usdt,
        "reasons": ", ".join(reasons),
        "ts": str(last["Timestamp"]),
    }


def format_crypto_card(s: Dict) -> str:
    emoji = "🟢" if "LONG" in s["direction"] else "🔴"
    return (
        f"{emoji} *{s['direction']} — {s['symbol']}* ({TIMEFRAME} | {s['exchange']})\n"
        f"Entry: `{s['price']:,.4f}`\n"
        f"SL: `{s['sl']:,.4f}` | TP1: `{s['tp1']:,.4f}` | TP2: `{s['tp2']:,.4f}`\n"
        f"RSI: `{s['rsi']:.1f}` | Vol Ratio: `{s['vol_ratio']:.2f}x`\n"
        f"Risiko 0.25%: `${s['risk_usdt']:.2f}` (Size ~`${s['pos_usdt']:,.0f}`)\n"
        f"Setup: _{s['reasons']}_\n"
        f"Candle: `{s['ts']}`"
    )


def main() -> None:
    triggered = 0
    for sym in PAIRS:
        df, ex_name = fetch_ohlcv_with_fallback(sym, timeframe=TIMEFRAME, limit=LIMIT)
        if df is None:
            print(f"[SKIP] {sym}: gagal tarik OHLCV dari semua exchange")
            continue
        sig = evaluate_trigger(sym, df, ex_name)
        if sig:
            ok, err = send_telegram_message(BOT_TOKEN, CHAT_ID, format_crypto_card(sig), topic_id=TOPIC_ID)
            if ok:
                triggered += 1
                print(f"[TERKIRIM] {sig['direction']} {sym} ({ex_name})")
            else:
                print(f"[GAGAL] {sym}: {err}")
        else:
            print(f"[NO TRIGGER] {sym} ({ex_name})")
    print(f"Total trigger baru terkirim: {triggered}")


if __name__ == "__main__":
    main()
