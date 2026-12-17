import time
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
        # 2. Fallback ke OKX Public API jika Bybit diblokir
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


df = ambil_data(symbol, timeframe)
fng_val, fng_label = ambil_fear_greed()
vix_val, vix_diff = ambil_vix()
fut = ambil_data_futures(symbol)
fr_str = f"{fut['funding']:+.4f}%" if fut['funding'] is not None else "-"
oi_str = f"{fut['oi']/1e3:,.1f}K koin" if fut['sumber'] == "OKX" and fut['oi'] is not None else (f"${fut['oi']/1e6:,.1f}M" if fut['oi'] is not None else "-")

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

if rezim == "FREE FALL":
    keputusan = "🛑 DIBLOKIR — REZIM FREE FALL"
    box_fn = st.error
    est_hold = "STOP entry baru! Cuma urus exit/pengaman."
elif skor >= 3:
    keputusan = "🟢 TIME TO BUY (LONG) — Kuat"
    box_fn = st.success
elif skor >= 1.5:
    keputusan = "🟢 CENDERUNG BUY (Tunggu Konfirmasi)"
    box_fn = st.info
elif skor <= -3:
    keputusan = "🔴 TIME TO SELL (SHORT) — Kuat"
    box_fn = st.error
elif skor <= -1.5:
    keputusan = "🔴 CENDERUNG SELL (Tunggu Konfirmasi)"
    box_fn = st.warning
else:
    keputusan = "⚪ HOLD / WAIT (Pasar Netral)"
    box_fn = st.warning
    est_hold = "Jangan buka posisi baru"

info_sweep = ""
if sweep_low:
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

# Pecah jadi 2 baris (4 kolom x 2) supaya tidak ada teks yang kepotong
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
    st.checkbox("3. Terjadi Liquidity Sweep di 15M")
    st.checkbox("4. Muncul MSS + Retest valid di 5M")
    st.checkbox("5. Risk/Reward minimal 1:2 & margin Isolated")

if auto_refresh:
    time.sleep(60)
    st.rerun()
