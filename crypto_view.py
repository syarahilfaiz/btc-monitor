import html
import re
import time
import xml.etree.ElementTree as ET
from datetime import timedelta, timezone
from email.utils import parsedate_to_datetime

import ccxt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Intraday Crypto Radar & Dashboard", layout="wide")

DEFAULT_MODAL_RP = 15_000_000
DEFAULT_RISK_PCT = 0.25  # 0,25%

RSS_FEEDS = {
    "CoinDesk": "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "Cointelegraph": "https://cointelegraph.com/rss",
    "Decrypt": "https://decrypt.co/feed",
}

ASSET_ALIASES = {
    "BTC": r"\b(bitcoin|btc)\b",
    "ETH": r"\b(ethereum|eth|ether)\b",
    "SOL": r"\b(solana|sol)\b",
    "BNB": r"\b(bnb|binance coin)\b",
    "XRP": r"\b(xrp|ripple)\b",
}

NEGASI = {
    "not", "no", "never", "without", "unlikely",
    "fails", "failed", "denies", "denied", "avoids", "avoid",
    "don't", "doesn't", "didn't", "won't", "can't", "isn't",
}

SENTIMEN_PATTERNS = [
    # Frasa prioritas (dicek duluan biar nggak kehitung dobel)
    (r"\ball[- ]time high\b|\bath\b", "all-time high", 1.5),
    (r"\brecord high\b", "record high", 1.5),
    (r"\ball[- ]time low\b|\batl\b", "all-time low", -1.5),
    (r"\betf inflows?\b", "ETF inflow", 1.5),
    (r"\betf outflows?\b", "ETF outflow", -1.5),
    (r"\bshort squeeze\b", "short squeeze", 1.0),
    (r"\blong squeeze\b", "long squeeze", -1.0),
    (r"\brate cuts?\b", "rate cut", 1.0),
    (r"\brate hikes?\b", "rate hike", -1.0),
    (r"\bbull run\b", "bull run", 1.2),
    (r"\bbear market\b", "bear market", -1.2),
    (r"\bsell[- ]?off\b", "sell-off", -1.2),
    (r"\brug ?pull\b", "rug pull", -1.5),
    (r"\bsec probe\b", "SEC probe", -1.2),
    (r"\bbuy pressure\b", "buy pressure", 0.8),
    # Positif
    (r"\binflows?\b", "inflow", 1.0),
    (r"\bbullish\b", "bullish", 1.0),
    (r"\bapprove[sd]?\b|\bapproval\b", "approval", 1.2),
    (r"\bsurg(?:e[sd]?|ing)\b", "surge", 1.0),
    (r"\brall(?:y|ies|ied|ying)\b", "rally", 1.0),
    (r"\bsoar(?:s|ed|ing)?\b", "soar", 1.0),
    (r"\bbreakout\b", "breakout", 1.0),
    (r"\brebound(?:s|ed|ing)?\b", "rebound", 0.8),
    (r"\brecover(?:s|ed|y|ing)?\b", "recovery", 0.8),
    (r"\badoption\b|\bpartnership\b", "adoption", 1.0),
    (r"\baccumulat(?:e[sd]?|ing|ion)\b", "accumulation", 1.0),
    (r"\bboost(?:s|ed|ing)?\b", "boost", 0.8),
    (r"\bgain(?:s|ed|ing)?\b", "gain", 0.8),
    (r"\bjump(?:s|ed|ing)?\b", "jump", 0.8),
    (r"\bpositive\b|\boptimis(?:m|tic)\b|\bupgrade\b", "positive", 0.8),
    (r"\bbuying\b", "buying", 0.7),
    # Waspada / Red Flag
    (r"\boutflows?\b", "outflow", -1.0),
    (r"\bbearish\b", "bearish", -1.0),
    (r"\breject(?:s|ed|ion)?\b", "reject", -1.2),
    (r"\bcrash(?:es|ed|ing)?\b", "crash", -1.5),
    (r"\bplung(?:e[sd]?|ing)\b", "plunge", -1.2),
    (r"\bdump(?:s|ed|ing)?\b", "dump", -1.2),
    (r"\bhack(?:s|ed|ing|er)?\b|\bexploit(?:s|ed|ing)?\b", "hack/exploit", -1.5),
    (r"\bscam\b|\bfraud\b", "scam/fraud", -1.5),
    (r"\blawsuit\b|\bsue[sd]?\b", "lawsuit", -1.2),
    (r"\bban(?:s|ned|ning)?\b|\bcrackdown\b", "ban/crackdown", -1.2),
    (r"\bbankrupt(?:cy)?\b|\binsolven(?:t|cy)\b", "bankruptcy", -1.5),
    (r"\bdelist(?:s|ed|ing)?\b", "delist", -1.2),
    (r"\bliquidat(?:e[sd]?|ion|ions)\b", "liquidation", -1.0),
    (r"\bdrop(?:s|ped|ping)?\b|\bfall(?:s|ing)?\b|\bfell\b", "drop", -0.8),
    (r"\bslump(?:s|ed|ing)?\b|\btumbl(?:e[sd]?|ing)\b", "slump", -1.0),
    (r"\bpanic\b|\bfear\b|\bnegative\b|\bwarning\b|\bdelay(?:s|ed)?\b", "warning/fear", -0.8),
    (r"\bdrain(?:s|ed|ing)?\b|\battack(?:s|ed)?\b", "attack/drain", -1.2),
]

st.sidebar.header("Pengaturan Chart")
symbol = st.sidebar.selectbox(
    "Pilih Pair (Indodax)",
    ["BTC/IDR", "ETH/IDR", "SOL/IDR", "BNB/IDR", "XRP/IDR"]
)
timeframe = st.sidebar.selectbox(
    "Pilih Timeframe",
    ["15m", "1h", "4h", "1d", "1w"],
    index=0  # default 15m
)

st.sidebar.subheader("Setting UT Bot Alerts")
ut_key = st.sidebar.number_input("Key Value", min_value=0.5, max_value=5.0, value=1.0, step=0.5)
ut_atr_period = st.sidebar.number_input("ATR Period", min_value=1, max_value=50, value=10, step=1)

st.sidebar.subheader("Setting Bollinger Bands")
bb_period = st.sidebar.number_input("BB Period", min_value=5, max_value=100, value=20, step=1)
bb_std = st.sidebar.number_input("BB Std Dev", min_value=1.0, max_value=4.0, value=2.0, step=0.5)
show_bb = st.sidebar.checkbox("Tampilkan Bollinger Bands", value=True)

st.sidebar.subheader("Setting MACD")
macd_fast = st.sidebar.number_input("Fast EMA", min_value=2, max_value=50, value=12, step=1)
macd_slow = st.sidebar.number_input("Slow EMA", min_value=5, max_value=100, value=26, step=1)
macd_signal = st.sidebar.number_input("Signal EMA", min_value=2, max_value=50, value=9, step=1)

auto_refresh = st.sidebar.checkbox("Auto-refresh tiap 60 detik", value=True)
if st.sidebar.button("Refresh Sekarang"):
    st.cache_data.clear()
    st.rerun()

st.title(f"📊 {symbol} ({timeframe}) — Intraday Liquidity Dashboard")


@st.cache_data(ttl=60)
def ambil_data(sym, tf):
    ex = ccxt.indodax()
    ohlcv = ex.fetch_ohlcv(sym, timeframe=tf, limit=250)
    data = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    data['timestamp'] = pd.to_datetime(data['timestamp'], unit='ms')
    return data


@st.cache_data(ttl=600)
def ambil_fear_greed():
    try:
        res = requests.get("https://api.alternative.me/fng/?limit=1", timeout=5).json()
        return int(res["data"][0]["value"]), res["data"][0]["value_classification"]
    except Exception:
        return None, "N/A"


@st.cache_data(ttl=600)
def ambil_vix():
    try:
        vix_df = yf.Ticker("^VIX").history(period="5d")
        if not vix_df.empty:
            latest = float(vix_df["Close"].iloc[-1])
            prev = float(vix_df["Close"].iloc[-2]) if len(vix_df) > 1 else latest
            return latest, latest - prev
    except Exception:
        pass
    return None, None


@st.cache_data(ttl=300)
def ambil_data_futures(symbol_indodax):
    coin = symbol_indodax.split("/")[0]
    funding_rate = None
    open_interest = None
    sumber = "N/A"

    # 1. Coba Bybit Public API (v5)
    try:
        sym_bybit = f"{coin}USDT"
        url = f"https://api.bybit.com/v5/market/tickers?category=linear&symbol={sym_bybit}"
        res = requests.get(url, timeout=5).json()
        item = res["result"]["list"][0]
        funding_rate = float(item["fundingRate"]) * 100
        open_interest = float(item["openInterestValue"])
        sumber = "Bybit"
    except Exception:
        # 2. Fallback ke OKX Public API kalo Bybit diblokir
        try:
            sym_okx = f"{coin}-USDT-SWAP"
            fr_res = requests.get(
                f"https://www.okx.com/api/v5/public/funding-rate?instId={sym_okx}",
                timeout=5
            ).json()
            oi_res = requests.get(
                f"https://www.okx.com/api/v5/public/open-interest?instType=SWAP&instId={sym_okx}",
                timeout=5
            ).json()
            funding_rate = float(fr_res["data"][0]["fundingRate"]) * 100
            open_interest = float(oi_res["data"][0]["oiCcy"])
            sumber = "OKX"
        except Exception:
            pass

    return {"funding": funding_rate, "oi": open_interest, "sumber": sumber}


def bersihkan_teks(teks):
    if not teks:
        return ""
    teks = html.unescape(teks)
    teks = re.sub(r"<[^>]+>", "", teks)
    return re.sub(r"\s+", " ", teks).strip()


def analisis_sentimen_berita(judul):
    teks = judul.lower()
    skor = 0.0
    pemicu = []
    used_spans = []

    for pola, label, bobot in SENTIMEN_PATTERNS:
        m = re.search(pola, teks)
        if not m:
            continue
        start, end = m.span()
        if any(not (end <= s or start >= e) for s, e in used_spans):
            continue
        used_spans.append((start, end))

        kata_sebelum = re.findall(r"[a-z']+", teks[:start])[-2:]
        terkena_negasi = any(w in NEGASI for w in kata_sebelum)
        eff_bobot = -bobot if terkena_negasi else bobot
        skor += eff_bobot
        pemicu.append(f"negasi {label}" if terkena_negasi else label)

    if skor >= 0.7:
        return "Positif", "🟢", skor, pemicu
    elif skor <= -0.7:
        return "Waspada / Red Flag", "🚨", skor, pemicu
    return "Netral", "⚪", skor, pemicu


@st.cache_data(ttl=600)
def ambil_berita_kripto():
    headers = {"User-Agent": "Mozilla/5.0 (compatible; CryptoDashboard/1.0)"}
    wib = timezone(timedelta(hours=7))
    semua = []
    judul_unik = set()
    sumber_gagal = []

    for sumber, url in RSS_FEEDS.items():
        try:
            res = requests.get(url, headers=headers, timeout=8)
            res.raise_for_status()
            root = ET.fromstring(res.content)
            items = root.findall(".//item")[:12]

            for item in items:
                title = bersihkan_teks(item.findtext("title"))
                link = (item.findtext("link") or "").strip()
                pub_raw = (item.findtext("pubDate") or "").strip()
                if not title:
                    continue

                key = title.lower()
                if key in judul_unik:
                    continue
                judul_unik.add(key)

                ts_sort = 0.0
                waktu_wib = "-"
                if pub_raw:
                    try:
                        dt = parsedate_to_datetime(pub_raw)
                        if dt.tzinfo is None:
                            dt = dt.replace(tzinfo=timezone.utc)
                        ts_sort = dt.timestamp()
                        waktu_wib = dt.astimezone(wib).strftime("%d %b %H:%M WIB")
                    except Exception:
                        waktu_wib = pub_raw[:22]

                semua.append({
                    "source": sumber,
                    "title": title,
                    "link": link,
                    "waktu_wib": waktu_wib,
                    "ts_sort": ts_sort,
                })
        except Exception:
            sumber_gagal.append(sumber)

    semua.sort(key=lambda x: x["ts_sort"], reverse=True)
    return semua, sumber_gagal


def deteksi_rezim(df, fng_val, vix_val):
    tiga = df.iloc[-4:-1]
    avg_bb_width = df['BB_Width'].tail(30).mean()
    cur_bb_width = tiga['BB_Width'].mean()

    turun_berturut = all(tiga['close'].iloc[i] < tiga['EMA_20'].iloc[i] for i in range(3))
    pct_change_3 = (tiga['close'].iloc[-1] - tiga['open'].iloc[0]) / tiga['open'].iloc[0]

    if pct_change_3 <= -0.04 and turun_berturut:
        return "FREE FALL", "🛑 STOP entry baru! Cuma urus exit/pengaman.", 0.0
    elif (vix_val is not None and vix_val > 25) or (cur_bb_width > avg_bb_width * 1.4):
        return "NERVOUS", "⚠️ Volatilitas tinggi — kurangi risiko jadi 0,125% (setengah).", 0.5
    elif cur_bb_width < avg_bb_width * 0.85:
        return "RANGING", "↔️ Sideways — prioritaskan Liquidity Sweep di tepi Bollinger Bands.", 1.0
    else:
        return "CALM", "✅ Trending normal — ikuti struktur & UT Stop.", 1.0


def cek_liquidity_sweep(df, lookback=15):
    candle = df.iloc[-2]
    hist = df.iloc[-(lookback + 2):-2]
    prev_low = hist['low'].min()
    prev_high = hist['high'].max()
    sweep_low = (candle['low'] < prev_low) and (candle['close'] > prev_low)
    sweep_high = (candle['high'] > prev_high) and (candle['close'] < prev_high)
    return sweep_low, sweep_high, prev_low, prev_high


# Ambil data pasar
df = ambil_data(symbol, timeframe)
fng_val, fng_label = ambil_fear_greed()
vix_val, vix_diff = ambil_vix()
fut = ambil_data_futures(symbol)
fr_str = f"{fut['funding']:+.4f}%" if fut['funding'] is not None else "-"
oi_str = f"{fut['oi']/1e3:,.1f}K koin" if fut['sumber'] == "OKX" and fut['oi'] is not None else (f"${fut['oi']/1e6:,.1f}M" if fut['oi'] is not None else "-")

# Hitung indikator
df['EMA_20'] = df['close'].ewm(span=20, adjust=False).mean()
df['EMA_50'] = df['close'].ewm(span=50, adjust=False).mean()
df['EMA_200'] = df['close'].ewm(span=200, adjust=False).mean()

df['BB_Mid'] = df['close'].rolling(window=bb_period).mean()
df['BB_Std'] = df['close'].rolling(window=bb_period).std()
df['BB_Upper'] = df['BB_Mid'] + (bb_std * df['BB_Std'])
df['BB_Lower'] = df['BB_Mid'] - (bb_std * df['BB_Std'])
df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / df['BB_Mid']

ema_fast = df['close'].ewm(span=macd_fast, adjust=False).mean()
ema_slow = df['close'].ewm(span=macd_slow, adjust=False).mean()
df['MACD'] = ema_fast - ema_slow
df['MACD_Signal'] = df['MACD'].ewm(span=macd_signal, adjust=False).mean()
df['MACD_Hist'] = df['MACD'] - df['MACD_Signal']

delta = df['close'].diff()
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)
avg_gain = gain.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
avg_loss = loss.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
rs = avg_gain / avg_loss
df['RSI_14'] = 100 - (100 / (1 + rs))
rsi_min = df['RSI_14'].rolling(window=14).min()
rsi_max = df['RSI_14'].rolling(window=14).max()
stoch_rsi = ((df['RSI_14'] - rsi_min) / (rsi_max - rsi_min)) * 100
df['StochRSI_K'] = stoch_rsi.rolling(window=3).mean()
df['StochRSI_D'] = df['StochRSI_K'].rolling(window=3).mean()

high_low = df['high'] - df['low']
high_close = np.abs(df['high'] - df['close'].shift())
low_close = np.abs(df['low'] - df['close'].shift())
tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
df['ATR'] = tr.ewm(alpha=1/ut_atr_period, adjust=False).mean()
df['nLoss'] = ut_key * df['ATR']

trail = [0.0] * len(df)
pos = [0] * len(df)
close_vals = df['close'].values
nloss_vals = df['nLoss'].values
for i in range(1, len(df)):
    prev_trail = trail[i - 1]
    if close_vals[i] > prev_trail and close_vals[i - 1] > prev_trail:
        trail[i] = max(prev_trail, close_vals[i] - nloss_vals[i])
    elif close_vals[i] < prev_trail and close_vals[i - 1] < prev_trail:
        trail[i] = min(prev_trail, close_vals[i] + nloss_vals[i])
    elif close_vals[i] > prev_trail:
        trail[i] = close_vals[i] - nloss_vals[i]
    else:
        trail[i] = close_vals[i] + nloss_vals[i]

    if close_vals[i - 1] < prev_trail and close_vals[i] > trail[i]:
        pos[i] = 1
    elif close_vals[i - 1] > prev_trail and close_vals[i] < trail[i]:
        pos[i] = -1
    else:
        pos[i] = 0

df['UT_Stop'] = trail
df['UT_Signal'] = pos

c = df.iloc[-2]
rezim, saran_rezim, pengali_risiko = deteksi_rezim(df, fng_val, vix_val)
sweep_low, sweep_high, prev_low, prev_high = cek_liquidity_sweep(df)

macd_trend = "BULLISH 🟢" if c['MACD'] > c['MACD_Signal'] else "BEARISH 🔴"
ema_trend = "BULLISH 🟢" if c['EMA_20'] > c['EMA_50'] else "BEARISH 🔴"

# Skoring utama (tetap sinkron sama monitor.py)
skor = 0.0
alasan = []

if c['EMA_20'] > c['EMA_50']:
    skor += 1; alasan.append("EMA 20 > EMA 50 (Bullish)")
else:
    skor -= 1; alasan.append("EMA 20 < EMA 50 (Bearish)")

if c['close'] > c['EMA_200']:
    skor += 1; alasan.append("Harga di atas EMA 200")
else:
    skor -= 1; alasan.append("Harga di bawah EMA 200")

if c['MACD'] > c['MACD_Signal']:
    skor += 1; alasan.append("MACD Bullish")
else:
    skor -= 1; alasan.append("MACD Bearish")

if c['StochRSI_K'] < 20:
    skor += 1; alasan.append(f"StochRSI Oversold ({c['StochRSI_K']:.1f})")
elif c['StochRSI_K'] > 80:
    skor -= 1; alasan.append(f"StochRSI Overbought ({c['StochRSI_K']:.1f})")

if c['close'] > c['UT_Stop']:
    skor += 1; alasan.append("UT Bot Bullish (di atas Stop)")
else:
    skor -= 1; alasan.append("UT Bot Bearish (di bawah Stop)")

if fng_val is not None:
    if fng_val <= 30:
        skor += 1; alasan.append(f"Fear & Greed {fng_val} (Extreme Fear)")
    elif fng_val >= 75:
        skor -= 1; alasan.append(f"Fear & Greed {fng_val} (Extreme Greed)")

if vix_val is not None:
    if vix_val < 18:
        skor += 0.5; alasan.append(f"VIX {vix_val:.1f} (Pasar tenang)")
    elif vix_val > 25:
        skor -= 0.5; alasan.append(f"VIX {vix_val:.1f} (Volatilitas tinggi)")

hold_map = {
    "15m": "1–4 jam (Intraday pendek)",
    "1h": "4–12 jam (Intraday penuh)",
    "4h": "1–3 hari (Swing pendek)",
    "1d": "3–14 hari (Swing menengah)",
    "1w": "1–3 bulan (Position trading)"
}
est_hold = hold_map.get(timeframe, "1–4 jam")

SKOR_KUAT = 2.5
SKOR_ARAH = 1.5

if rezim == "FREE FALL":
    keputusan = "🛑 DIBLOKIR — REZIM FREE FALL"
    box_fn = st.error
    est_hold = "STOP entry baru! Cuma urus exit/pengaman."
elif sweep_low and sweep_high:
    keputusan = "⚠️ SINYAL KONFLIK — WAIT (Sweep Dua Arah)"
    box_fn = st.warning
    est_hold = "Jangan buka posisi dulu"
elif sweep_low and skor <= -SKOR_ARAH:
    keputusan = "⚠️ SINYAL KONFLIK — WAIT (Sweep Low vs Skor Bearish)"
    box_fn = st.warning
    est_hold = "Jangan buka posisi dulu"
elif sweep_high and skor >= SKOR_ARAH:
    keputusan = "⚠️ SINYAL KONFLIK — WAIT (Sweep High vs Skor Bullish)"
    box_fn = st.warning
    est_hold = "Jangan buka posisi dulu"
elif sweep_low and skor >= SKOR_ARAH:
    keputusan = "🟢 RADAR LONG SEARAH (Sweep Low + Bullish)"
    box_fn = st.success
elif sweep_high and skor <= -SKOR_ARAH:
    keputusan = "🔴 RADAR SHORT SEARAH (Sweep High + Bearish)"
    box_fn = st.error
elif skor >= SKOR_KUAT:
    keputusan = "🟢 TIME TO BUY (LONG) — Kuat"
    box_fn = st.success
elif skor >= SKOR_ARAH:
    keputusan = "🟢 CENDERUNG BUY (Tunggu Konfirmasi)"
    box_fn = st.info
elif skor <= -SKOR_KUAT:
    keputusan = "🔴 TIME TO SELL (SHORT) — Kuat"
    box_fn = st.error
elif skor <= -SKOR_ARAH:
    keputusan = "🔴 CENDERUNG SELL (Tunggu Konfirmasi)"
    box_fn = st.warning
else:
    keputusan = "⚪ HOLD / WAIT (Pasar Netral)"
    box_fn = st.warning
    est_hold = "Jangan buka posisi baru"
    
info_sweep = ""
if sweep_low and sweep_high:
    info_sweep = f" | ⚡ **SWEEP DUA ARAH** (Low `Rp {prev_low:,.0f}` & High `Rp {prev_high:,.0f}`)"
elif sweep_low:
    info_sweep = f" | ⚡ **LIQUIDITY SWEEP LOW** (`Rp {prev_low:,.0f}`)"
elif sweep_high:
    info_sweep = f" | ⚡ **LIQUIDITY SWEEP HIGH** (`Rp {prev_high:,.0f}`)"

box_fn(
    f"### {keputusan}  (Skor: {skor:+.1f} / 6.5){info_sweep}\n"
    f"**Rezim Pasar:** `{rezim}` — {saran_rezim}  \n"
    f"**Futures ({fut['sumber']}):** Funding `{fr_str}` | OI `{oi_str}`  \n"
    f"**Estimasi Hold:** {est_hold}  \n"
    f"**Dasar Alasan:** " + " • ".join(alasan)
)

# 2 baris (4 kolom x 2) biar nggak ada teks kepotong
r1c1, r1c2, r1c3, r1c4 = st.columns(4)
r1c1.metric("Harga Close", f"Rp {c['close']:,.0f}")
r1c2.metric("Rezim Pasar", rezim)
r1c3.metric("EMA 20/50", ema_trend)
r1c4.metric("MACD", macd_trend)

r2c1, r2c2, r2c3, r2c4 = st.columns(4)
r2c1.metric("StochRSI", f"{c['StochRSI_K']:.0f}/{c['StochRSI_D']:.0f}")
r2c2.metric("Fear & Greed", f"{fng_val if fng_val is not None else '-'}/100", fng_label)
r2c3.metric("VIX Index", f"{vix_val:.2f}" if vix_val is not None else "-", f"{vix_diff:+.2f}" if vix_diff is not None else None)
r2c4.metric(f"Funding ({fut['sumber']})", fr_str, f"OI: {oi_str}")

data_grafik = df.tail(80).copy()
buy_signals = data_grafik[data_grafik['UT_Signal'] == 1]
sell_signals = data_grafik[data_grafik['UT_Signal'] == -1]

fig = make_subplots(
    rows=3, cols=1,
    shared_xaxes=True,
    vertical_spacing=0.06,
    row_heights=[0.55, 0.22, 0.23],
    subplot_titles=(
        f"Candlestick + UT Bot + EMA 20/50/200 + BB ({symbol})",
        "StochRSI (14, 3, 3)",
        f"MACD ({macd_fast}, {macd_slow}, {macd_signal})"
    )
)

fig.add_trace(go.Candlestick(
    x=data_grafik['timestamp'], open=data_grafik['open'], high=data_grafik['high'],
    low=data_grafik['low'], close=data_grafik['close'], name='Harga'
), row=1, col=1)

if show_bb:
    fig.add_trace(go.Scatter(x=data_grafik['timestamp'], y=data_grafik['BB_Upper'], line=dict(color='rgba(173,216,230,0.7)', width=1), name='BB Upper'), row=1, col=1)
    fig.add_trace(go.Scatter(x=data_grafik['timestamp'], y=data_grafik['BB_Lower'], line=dict(color='rgba(173,216,230,0.7)', width=1), fill='tonexty', fillcolor='rgba(173,216,230,0.1)', name='BB Lower'), row=1, col=1)
    fig.add_trace(go.Scatter(x=data_grafik['timestamp'], y=data_grafik['BB_Mid'], line=dict(color='rgba(173,216,230,0.5)', width=1, dash='dash'), name='BB Mid'), row=1, col=1)

fig.add_trace(go.Scatter(x=data_grafik['timestamp'], y=data_grafik['EMA_20'], line=dict(color='#2962FF', width=1.1), name='EMA 20'), row=1, col=1)
fig.add_trace(go.Scatter(x=data_grafik['timestamp'], y=data_grafik['EMA_50'], line=dict(color='#FF6D00', width=1.1), name='EMA 50'), row=1, col=1)
fig.add_trace(go.Scatter(x=data_grafik['timestamp'], y=data_grafik['EMA_200'], line=dict(color='#E91E63', width=1.1), name='EMA 200'), row=1, col=1)
fig.add_trace(go.Scatter(x=data_grafik['timestamp'], y=data_grafik['UT_Stop'], line=dict(color='#FFFFFF', width=1.2, dash='dot'), name='UT Stop'), row=1, col=1)

if not buy_signals.empty:
    fig.add_trace(go.Scatter(
        x=buy_signals['timestamp'], y=buy_signals['low'] * 0.996,
        mode='markers+text', marker=dict(symbol='triangle-up', size=12, color='#00E676'),
        text=['BUY'] * len(buy_signals), textposition='bottom center',
        textfont=dict(color='#00E676', size=11), name='UT BUY'
    ), row=1, col=1)

if not sell_signals.empty:
    fig.add_trace(go.Scatter(
        x=sell_signals['timestamp'], y=sell_signals['high'] * 1.004,
        mode='markers+text', marker=dict(symbol='triangle-down', size=12, color='#FF1744'),
        text=['SELL'] * len(sell_signals), textposition='top center',
        textfont=dict(color='#FF1744', size=11), name='UT SELL'
    ), row=1, col=1)

fig.add_trace(go.Scatter(x=data_grafik['timestamp'], y=data_grafik['StochRSI_K'], line=dict(color='#2962FF', width=1.5), name='%K (3)'), row=2, col=1)
fig.add_trace(go.Scatter(x=data_grafik['timestamp'], y=data_grafik['StochRSI_D'], line=dict(color='#FF1744', width=1.2), name='%D (3)'), row=2, col=1)
fig.add_hline(y=80, line_dash="dash", line_color="red", row=2, col=1)
fig.add_hline(y=20, line_dash="dash", line_color="green", row=2, col=1)

hist_colors = np.where(data_grafik['MACD_Hist'] >= 0, '#00E676', '#FF1744')
fig.add_trace(go.Bar(x=data_grafik['timestamp'], y=data_grafik['MACD_Hist'], marker_color=hist_colors, name='Histogram'), row=3, col=1)
fig.add_trace(go.Scatter(x=data_grafik['timestamp'], y=data_grafik['MACD'], line=dict(color='#2962FF', width=1.5), name='MACD'), row=3, col=1)
fig.add_trace(go.Scatter(x=data_grafik['timestamp'], y=data_grafik['MACD_Signal'], line=dict(color='#FF6D00', width=1.3), name='Signal'), row=3, col=1)
fig.add_hline(y=0, line_dash="dot", line_color="gray", row=3, col=1)

fig.update_layout(height=780, xaxis_rangeslider_visible=False, template="plotly_dark", margin=dict(l=20, r=20, t=40, b=20))
fig.update_yaxes(title_text="Harga (IDR)", row=1, col=1)
fig.update_yaxes(title_text="StochRSI", range=[0, 100], row=2, col=1)
fig.update_yaxes(title_text="MACD", row=3, col=1)
st.plotly_chart(fig, width='stretch')

# ==========================================================
# PANEL BERITA KRIPTO & SENTIMEN (Gaya list ringkas)
# ==========================================================
st.divider()
st.subheader("📰 Berita Kripto & Arah Sentimen")

coin_aktif = symbol.split("/")[0]
raw_berita, sumber_gagal = ambil_berita_kripto()

berita_terolah = []
for item in raw_berita:
    label_tampil, ikon, skor_s, pemicu = analisis_sentimen_berita(item["title"])
    salinan = dict(item)
    salinan["sentimen"] = label_tampil
    salinan["ikon"] = ikon
    salinan["skor_sentimen"] = skor_s
    salinan["pemicu"] = pemicu
    berita_terolah.append(salinan)

cakupan = st.radio(
    "Cakupan Berita",
    ["Semua Crypto", f"Khusus {coin_aktif}"],
    horizontal=True
)

pilihan_filter = st.multiselect(
    "Filter Sentimen",
    ["Positif", "Netral", "Waspada / Red Flag"],
    default=["Positif", "Netral", "Waspada / Red Flag"]
)

if cakupan == f"Khusus {coin_aktif}":
    pola_koin = ASSET_ALIASES.get(coin_aktif, rf"\b{re.escape(coin_aktif.lower())}\b")
    berita_cakupan = [b for b in berita_terolah if re.search(pola_koin, b["title"].lower())]
else:
    berita_cakupan = berita_terolah

if not berita_terolah:
    st.warning("Berita lagi belum bisa diambil dari feed RSS. Coba klik Refresh Sekarang bentar lagi.")
elif not berita_cakupan:
    st.info(f"Belum ketemu berita terbaru yang nyebut {coin_aktif}. Ganti cakupan ke Semua Crypto buat liat sentimen pasar umum.")
else:
    jml_total = len(berita_cakupan)
    jml_pos = sum(1 for b in berita_cakupan if b["sentimen"] == "Positif")
    jml_neg = sum(1 for b in berita_cakupan if b["sentimen"] == "Waspada / Red Flag")
    jml_net = jml_total - jml_pos - jml_neg
    skor_total = sum(b["skor_sentimen"] for b in berita_cakupan)

    if jml_pos > jml_neg:
        arah_news = "🟢 SENTIMEN BERITA: CENDERUNG POSITIF"
        news_box = st.success
    elif jml_neg > jml_pos:
        arah_news = "🚨 SENTIMEN BERITA: WASPADA / RED FLAG"
        news_box = st.error
    else:
        arah_news = "⚪ SENTIMEN BERITA: NETRAL / CAMPURAN"
        news_box = st.info

    news_box(
        f"**{arah_news}** (Skor Kumulatif: `{skor_total:+.1f}` dari `{jml_total}` berita)  \n"
        f"Positif: `{jml_pos}` | Netral: `{jml_net}` | Waspada / Red Flag: `{jml_neg}` — validasi tambahan aja, skor utama `6.5` tetap sama kayak `monitor.py`."
    )

    berita_tampil = [b for b in berita_cakupan if b["sentimen"] in pilihan_filter]

    if not pilihan_filter:
        st.info("Pilih minimal satu label di Filter Sentimen.")
    elif not berita_tampil:
        st.info("Nggak ada berita yang cocok sama filter yang dipilih.")
    else:
        baris_list = []
        for b in berita_tampil[:15]:
            judul_aman = b["title"].replace("[", "(").replace("]", ")")
            link_aman = b["link"]
            if link_aman.startswith(("http://", "https://")):
                teks_judul = f"[{judul_aman}]({link_aman})"
            else:
                teks_judul = judul_aman
            baris_list.append(
                f"* {b['ikon']} **{b['source']}** | {teks_judul} `[{b['sentimen']}]`"
            )
        st.markdown("\n".join(baris_list))
        st.caption("Update RSS otomatis tiap 10 menit · Sumber: CoinDesk, Cointelegraph, Decrypt")

if sumber_gagal:
    st.caption(f"Feed yang lagi nggak merespons: {', '.join(sumber_gagal)}")

st.divider()
c_calc, c_check = st.columns([1.2, 1])

with c_calc:
    st.subheader("🧮 Kalkulator Position Size (Otomatis Ikut Rezim)")
    modal = st.number_input("Total Modal (Rp)", value=DEFAULT_MODAL_RP, step=500_000)
    risiko_dasar = st.number_input("Risiko Dasar per Trade (%)", value=DEFAULT_RISK_PCT, step=0.05)
    arah = st.radio("Arah Transaksi", ["LONG", "SHORT"], horizontal=True)

    harga_entry = st.number_input("Harga Entry (Rp atau USD)", value=float(c['close']), format="%.2f")
    jarak_sl_persen = st.number_input("Jarak Stop Loss (%)", min_value=0.1, max_value=10.0, value=0.5, step=0.1)

    risiko_efektif_pct = risiko_dasar * pengali_risiko
    max_rugi_rp = modal * (risiko_efektif_pct / 100)
    ukuran_posisi_rp = (max_rugi_rp / (jarak_sl_persen / 100)) if pengali_risiko > 0 else 0

    if arah == "LONG":
        harga_sl = harga_entry * (1 - jarak_sl_persen / 100)
        harga_tp = harga_entry * (1 + (jarak_sl_persen * 2) / 100)
    else:
        harga_sl = harga_entry * (1 + jarak_sl_persen / 100)
        harga_tp = harga_entry * (1 - (jarak_sl_persen * 2) / 100)

    if pengali_risiko == 0.0:
        st.error("🛑 **Rezim FREE FALL:** Jangan buka posisi baru dulu.")
    else:
        st.info(
            f"**Rezim `{rezim}` (Pengali: {pengali_risiko}x)**  \n"
            f"**Batas Rugi ({risiko_efektif_pct:.3f}%):** Rp {max_rugi_rp:,.0f}  \n"
            f"**Ukuran Posisi Ideal:** Rp {ukuran_posisi_rp:,.0f}  \n"
            f"**Stop Loss:** {harga_sl:,.2f}  \n"
            f"**Take Profit (Min 1:2):** {harga_tp:,.2f}"
        )

with c_check:
    st.subheader("✅ Checklist Sebelum Entry")
    st.checkbox("1. Tren 4H / 1D & zona support/resistance 1H jelas")
    st.checkbox("2. CoinGlass (OI, Funding, Liquidation) sudah dicek")
    st.checkbox("3. Berita besar & sentimen pasar hari ini sudah dicek")
    st.checkbox("4. Terjadi Liquidity Sweep di 15M & MSS + Retest di 5M")
    st.checkbox("5. Risk/Reward minimal 1:2 & margin Isolated")

if auto_refresh:
    time.sleep(60)
    st.rerun()
