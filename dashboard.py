import time
import ccxt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(page_title="Dashboard Crypto + UT Bot + Hull Suite", layout="wide")

# Fungsi bantu WMA untuk Hull Moving Average (HMA)
def wma(series, length):
    weights = np.arange(1, length + 1)
    return series.rolling(length).apply(lambda prices: np.dot(prices, weights) / weights.sum(), raw=True)

def hma(series, length):
    half_length = max(int(length / 2), 1)
    sqrt_length = max(int(np.sqrt(length)), 1)
    return wma(2 * wma(series, half_length) - wma(series, length), sqrt_length)

# Sidebar pengaturan
st.sidebar.header("Pengaturan")
symbol = st.sidebar.selectbox(
    "Pilih Pair",
    ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT"]
)
timeframe = st.sidebar.selectbox(
    "Pilih Timeframe",
    ["15m", "1h", "4h", "1d"],
    index=1
)

st.sidebar.subheader("Setting UT Bot Alerts")
ut_key = st.sidebar.number_input("Key Value (Sensitivity)", min_value=0.5, max_value=5.0, value=1.0, step=0.5)
ut_atr_period = st.sidebar.number_input("ATR Period", min_value=1, max_value=50, value=10, step=1)

st.sidebar.subheader("Setting Hull Suite")
hull_len = st.sidebar.number_input("Hull Length", min_value=10, max_value=200, value=55, step=5)
show_hull = st.sidebar.checkbox("Tampilkan Hull Suite", value=True)

auto_refresh = st.sidebar.checkbox("Auto-refresh tiap 60 detik", value=True)
if st.sidebar.button("Refresh Sekarang"):
    st.rerun()

st.title(f"Dashboard {symbol} ({timeframe}) + UT Bot & Hull Suite")

# Ambil data dari Bybit
exchange = ccxt.bybit()
ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=250)
df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')

# Hitung EMA 21, 50, 200
df['EMA_21'] = df['close'].ewm(span=21, adjust=False).mean()
df['EMA_50'] = df['close'].ewm(span=50, adjust=False).mean()
df['EMA_200'] = df['close'].ewm(span=200, adjust=False).mean()

# Hitung Hull Suite (MHULL & SHULL)
df['HMA'] = hma(df['close'], hull_len)
df['MHULL'] = df['HMA']
df['SHULL'] = df['HMA'].shift(2)

# Hitung StochRSI (14, 3, 3)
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

# Hitung UT Bot Alerts (berbasis ATR Trailing Stop)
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
    prev_trail = trail[i-1]
    if close_vals[i] > prev_trail and close_vals[i-1] > prev_trail:
        trail[i] = max(prev_trail, close_vals[i] - nloss_vals[i])
    elif close_vals[i] < prev_trail and close_vals[i-1] < prev_trail:
        trail[i] = min(prev_trail, close_vals[i] + nloss_vals[i])
    elif close_vals[i] > prev_trail:
        trail[i] = close_vals[i] - nloss_vals[i]
    else:
        trail[i] = close_vals[i] + nloss_vals[i]

    if close_vals[i-1] < prev_trail and close_vals[i] > trail[i]:
        pos[i] = 1   # BUY
    elif close_vals[i-1] > prev_trail and close_vals[i] < trail[i]:
        pos[i] = -1  # SELL
    else:
        pos[i] = 0

df['UT_Stop'] = trail
df['UT_Signal'] = pos

# Status tren Hull Suite
terakhir = df.iloc[-1]
hull_trend = "BULLISH 🟢" if terakhir['MHULL'] > terakhir['SHULL'] else "BEARISH 🔴"

# Metrik utama
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Harga Sekarang", f"${terakhir['close']:,.2f}")
col2.metric("Hull Suite", hull_trend, f"${terakhir['MHULL']:,.2f}")
col3.metric("EMA 21 / 50", f"${terakhir['EMA_21']:,.0f} / ${terakhir['EMA_50']:,.0f}")
col4.metric("EMA 200", f"${terakhir['EMA_200']:,.2f}")
col5.metric("StochRSI %K / %D", f"{terakhir['StochRSI_K']:.1f} / {terakhir['StochRSI_D']:.1f}")

# Grafik 80 candle terakhir
data_grafik = df.tail(80).copy()
buy_signals = data_grafik[data_grafik['UT_Signal'] == 1]
sell_signals = data_grafik[data_grafik['UT_Signal'] == -1]

fig = make_subplots(
    rows=2, cols=1,
    shared_xaxes=True,
    vertical_spacing=0.08,
    row_heights=[0.7, 0.3],
    subplot_titles=(f"Candlestick + UT Bot + Hull Suite ({symbol})", "StochRSI (14, 3, 3)")
)

# Candlestick
fig.add_trace(go.Candlestick(
    x=data_grafik['timestamp'],
    open=data_grafik['open'],
    high=data_grafik['high'],
    low=data_grafik['low'],
    close=data_grafik['close'],
    name='Harga'
), row=1, col=1)

# Pita Hull Suite (Hijau saat Bullish, Merah saat Bearish)
if show_hull:
    bull_mhull = np.where(data_grafik['MHULL'] >= data_grafik['SHULL'], data_grafik['MHULL'], np.nan)
    bull_shull = np.where(data_grafik['MHULL'] >= data_grafik['SHULL'], data_grafik['SHULL'], np.nan)
    bear_mhull = np.where(data_grafik['MHULL'] < data_grafik['SHULL'], data_grafik['MHULL'], np.nan)
    bear_shull = np.where(data_grafik['MHULL'] < data_grafik['SHULL'], data_grafik['SHULL'], np.nan)

    # Bullish Band
    fig.add_trace(go.Scatter(x=data_grafik['timestamp'], y=bull_mhull, line=dict(color='#00E676', width=2), name='Hull Bullish', showlegend=True), row=1, col=1)
    fig.add_trace(go.Scatter(x=data_grafik['timestamp'], y=bull_shull, line=dict(color='#00E676', width=0), fill='tonexty', fillcolor='rgba(0, 230, 118, 0.2)', showlegend=False), row=1, col=1)

    # Bearish Band
    fig.add_trace(go.Scatter(x=data_grafik['timestamp'], y=bear_mhull, line=dict(color='#FF1744', width=2), name='Hull Bearish', showlegend=True), row=1, col=1)
    fig.add_trace(go.Scatter(x=data_grafik['timestamp'], y=bear_shull, line=dict(color='#FF1744', width=0), fill='tonexty', fillcolor='rgba(255, 23, 68, 0.2)', showlegend=False), row=1, col=1)

# Garis EMA & UT Trailing Stop
fig.add_trace(go.Scatter(x=data_grafik['timestamp'], y=data_grafik['EMA_21'], line=dict(color='#2962FF', width=1.1), name='EMA 21'), row=1, col=1)
fig.add_trace(go.Scatter(x=data_grafik['timestamp'], y=data_grafik['EMA_50'], line=dict(color='#FF6D00', width=1.1), name='EMA 50'), row=1, col=1)
fig.add_trace(go.Scatter(x=data_grafik['timestamp'], y=data_grafik['EMA_200'], line=dict(color='#E91E63', width=1.1), name='EMA 200'), row=1, col=1)
fig.add_trace(go.Scatter(x=data_grafik['timestamp'], y=data_grafik['UT_Stop'], line=dict(color='#FFFFFF', width=1.2, dash='dot'), name='UT Trailing Stop'), row=1, col=1)

# Label BUY (Hijau di bawah candle)
if not buy_signals.empty:
    fig.add_trace(go.Scatter(
        x=buy_signals['timestamp'],
        y=buy_signals['low'] * 0.996,
        mode='markers+text',
        marker=dict(symbol='triangle-up', size=12, color='#00E676'),
        text=['BUY'] * len(buy_signals),
        textposition='bottom center',
        textfont=dict(color='#00E676', size=11),
        name='UT BUY'
    ), row=1, col=1)

# Label SELL (Merah di atas candle)
if not sell_signals.empty:
    fig.add_trace(go.Scatter(
        x=sell_signals['timestamp'],
        y=sell_signals['high'] * 1.004,
        mode='markers+text',
        marker=dict(symbol='triangle-down', size=12, color='#FF1744'),
        text=['SELL'] * len(sell_signals),
        textposition='top center',
        textfont=dict(color='#FF1744', size=11),
        name='UT SELL'
    ), row=1, col=1)

# Panel bawah: StochRSI
fig.add_trace(go.Scatter(x=data_grafik['timestamp'], y=data_grafik['StochRSI_K'], line=dict(color='#2962FF', width=1.5), name='%K (3)'), row=2, col=1)
fig.add_trace(go.Scatter(x=data_grafik['timestamp'], y=data_grafik['StochRSI_D'], line=dict(color='#FF1744', width=1.2), name='%D (3)'), row=2, col=1)
fig.add_hline(y=80, line_dash="dash", line_color="red", row=2, col=1)
fig.add_hline(y=20, line_dash="dash", line_color="green", row=2, col=1)

fig.update_layout(
    height=680,
    xaxis_rangeslider_visible=False,
    template="plotly_dark",
    margin=dict(l=20, r=20, t=40, b=20)
)
fig.update_yaxes(title_text="Harga (USDT)", row=1, col=1)
fig.update_yaxes(title_text="StochRSI", range=[0, 100], row=2, col=1)

st.plotly_chart(fig, width='stretch')

if auto_refresh:
    time.sleep(60)
    st.rerun()