import csv
import os
import time
import ccxt
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from datetime import datetime

try:
    from config import (
        BOT_TOKEN, CHAT_IDS, TOPIC_ID, DASHBOARD_URL, WATCHLIST, TIMEFRAMES,
        MODAL_RP, RISK_PERCENT, MAX_DAILY_LOSS_PCT, EMERGENCY_BRAKE_ACTIVE
    )
except ImportError:
    BOT_TOKEN = os.getenv("BOT_TOKEN")
    CHAT_IDS = [cid.strip() for cid in os.getenv("CHAT_IDS", "").split(",") if cid.strip()]
    TOPIC_ID = os.getenv("TOPIC_ID")
    DASHBOARD_URL = os.getenv("DASHBOARD_URL", "https://tubanacademyindicatorcrypto.streamlit.app/")
    WATCHLIST = ["BTC/IDR", "ETH/IDR", "SOL/IDR", "BNB/IDR", "XRP/IDR"]
    TIMEFRAMES = ["15m", "1h", "4h", "1d", "1w"]
    MODAL_RP = 15_000_000
    RISK_PERCENT = 0.0025
    MAX_DAILY_LOSS_PCT = 0.0075
    EMERGENCY_BRAKE_ACTIVE = False

# Pengaturan ambang sinyal & konflik
SKOR_KUAT = 2.5
SKOR_ARAH = 1.5
KIRIM_ALERT_KONFLIK = True  # Ubah ke False kalo notif konflik mau di-skip total

exchange = ccxt.indodax()

last_alert_time = {}
last_daily_report_date = None
COOLDOWN_MAP = {
    "15m": 900,    # 15 menit
    "1h": 1800,    # 30 menit
    "4h": 3600,    # 60 menit
    "1d": 14400,   # 4 jam
    "1w": 43200    # 12 jam
}

# Pengaturan indikator (identik dengan crypto_view.py)
UT_KEY, UT_ATR_PERIOD = 1.0, 10
BB_PERIOD, BB_STD = 20, 2.0
MACD_FAST, MACD_SLOW, MACD_SIGNAL = 12, 26, 9

MAX_RISK_RP = MODAL_RP * RISK_PERCENT
MAX_DAILY_LOSS_RP = MODAL_RP * MAX_DAILY_LOSS_PCT
LOG_FILE = "alert_audit_log.csv"

macro_cache = {"time": 0, "fng_val": None, "fng_label": "N/A", "vix_val": None}
futures_cache = {"time": 0, "data": {}}


def kirim_telegram(pesan):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    for chat_id in CHAT_IDS:
        payload = {
            "chat_id": chat_id,
            "text": pesan,
            "parse_mode": "Markdown",
            "disable_web_page_preview": True
        }
        if TOPIC_ID and str(TOPIC_ID).strip().isdigit():
            payload["message_thread_id"] = int(str(TOPIC_ID).strip())
        try:
            res = requests.post(url, data=payload, timeout=10)
            if res.status_code != 200:
                print(f"Telegram menolak ke {chat_id}: {res.text}")
        except Exception as e:
            print(f"Gagal kirim Telegram ke {chat_id}: {e}")


def catat_audit_log(waktu, symbol, tf, rezim, alert_type, harga, kesimpulan, skor, fr_str, oi_str):
    file_ada = os.path.isfile(LOG_FILE)
    with open(LOG_FILE, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_ada:
            writer.writerow(["Waktu", "Aset", "TF", "Rezim", "Tipe Alert", "Harga Close", "Kesimpulan", "Skor", "Funding", "OI"])
        writer.writerow([waktu, symbol, tf, rezim, alert_type, harga, kesimpulan, f"{skor:+.1f}", fr_str, oi_str])


def ambil_data_makro():
    sekarang = time.time()
    if sekarang - macro_cache["time"] < 600:
        return macro_cache["fng_val"], macro_cache["fng_label"], macro_cache["vix_val"]

    fng_val, fng_label, vix_val = None, "N/A", None
    try:
        res = requests.get("https://api.alternative.me/fng/?limit=1", timeout=5).json()
        fng_val = int(res["data"][0]["value"])
        fng_label = res["data"][0]["value_classification"]
    except Exception:
        pass

    try:
        vix_df = yf.Ticker("^VIX").history(period="5d")
        if not vix_df.empty:
            vix_val = float(vix_df["Close"].iloc[-1])
    except Exception:
        pass

    macro_cache.update({"time": sekarang, "fng_val": fng_val, "fng_label": fng_label, "vix_val": vix_val})
    return fng_val, fng_label, vix_val


def ambil_data_futures(symbol_indodax):
    coin = symbol_indodax.split("/")[0]
    now = time.time()
    cache_key = f"{coin}_futures"

    if cache_key in futures_cache["data"] and (now - futures_cache["time"] < 300):
        return futures_cache["data"][cache_key]

    funding_rate = None
    open_interest = None
    sumber = "N/A"

    try:
        sym_bybit = f"{coin}USDT"
        url = f"https://api.bybit.com/v5/market/tickers?category=linear&symbol={sym_bybit}"
        res = requests.get(url, timeout=5).json()
        item = res["result"]["list"][0]
        funding_rate = float(item["fundingRate"]) * 100
        open_interest = float(item["openInterestValue"])
        sumber = "Bybit"
    except Exception:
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

    hasil = {"funding": funding_rate, "oi": open_interest, "sumber": sumber}
    futures_cache["data"][cache_key] = hasil
    futures_cache["time"] = now
    return hasil


def hitung_indikator(df):
    df['EMA_20'] = df['close'].ewm(span=20, adjust=False).mean()
    df['EMA_50'] = df['close'].ewm(span=50, adjust=False).mean()
    df['EMA_200'] = df['close'].ewm(span=200, adjust=False).mean()

    df['BB_Mid'] = df['close'].rolling(window=BB_PERIOD).mean()
    df['BB_Std'] = df['close'].rolling(window=BB_PERIOD).std()
    df['BB_Upper'] = df['BB_Mid'] + (BB_STD * df['BB_Std'])
    df['BB_Lower'] = df['BB_Mid'] - (BB_STD * df['BB_Std'])
    df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / df['BB_Mid']

    ema_fast = df['close'].ewm(span=MACD_FAST, adjust=False).mean()
    ema_slow = df['close'].ewm(span=MACD_SLOW, adjust=False).mean()
    df['MACD'] = ema_fast - ema_slow
    df['MACD_Signal'] = df['MACD'].ewm(span=MACD_SIGNAL, adjust=False).mean()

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
    df['ATR'] = tr.ewm(alpha=1/UT_ATR_PERIOD, adjust=False).mean()
    df['nLoss'] = UT_KEY * df['ATR']

    trail = [0.0] * len(df)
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

    df['UT_Stop'] = trail
    return df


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


def hitung_kesimpulan(c, fng_val, vix_val, tf):
    skor = 0.0
    alasan = []

    if c['EMA_20'] > c['EMA_50']:
        skor += 1; alasan.append("• EMA 20 > EMA 50 (Bullish)")
    else:
        skor -= 1; alasan.append("• EMA 20 < EMA 50 (Bearish)")

    if c['close'] > c['EMA_200']:
        skor += 1; alasan.append("• Harga di atas EMA 200")
    else:
        skor -= 1; alasan.append("• Harga di bawah EMA 200")

    if c['MACD'] > c['MACD_Signal']:
        skor += 1; alasan.append("• MACD Bullish")
    else:
        skor -= 1; alasan.append("• MACD Bearish")

    if c['StochRSI_K'] < 20:
        skor += 1; alasan.append(f"• StochRSI Oversold ({c['StochRSI_K']:.1f})")
    elif c['StochRSI_K'] > 80:
        skor -= 1; alasan.append(f"• StochRSI Overbought ({c['StochRSI_K']:.1f})")

    if c['close'] > c['UT_Stop']:
        skor += 1; alasan.append("• UT Bot Bullish (di atas Stop)")
    else:
        skor -= 1; alasan.append("• UT Bot Bearish (di bawah Stop)")

    if fng_val is not None:
        if fng_val <= 30:
            skor += 1; alasan.append(f"• Fear & Greed {fng_val} (Extreme Fear)")
        elif fng_val >= 75:
            skor -= 1; alasan.append(f"• Fear & Greed {fng_val} (Extreme Greed)")

    if vix_val is not None:
        if vix_val < 18:
            skor += 0.5; alasan.append(f"• VIX {vix_val:.1f} (Pasar tenang)")
        elif vix_val > 25:
            skor -= 0.5; alasan.append(f"• VIX {vix_val:.1f} (Volatilitas tinggi)")

    hold_map = {
        "15m": "1–4 jam (Intraday pendek)",
        "1h": "4–12 jam (Intraday penuh)",
        "4h": "1–3 hari (Swing pendek)",
        "1d": "3–14 hari (Swing menengah)",
        "1w": "1–3 bulan (Position trading)"
    }
    est_hold = hold_map.get(tf, "1–4 jam")

    if skor >= SKOR_KUAT:
        label_skor = "Bullish Kuat"
    elif skor >= SKOR_ARAH:
        label_skor = "Cenderung Bullish"
    elif skor <= -SKOR_KUAT:
        label_skor = "Bearish Kuat"
    elif skor <= -SKOR_ARAH:
        label_skor = "Cenderung Bearish"
    else:
        label_skor = "Netral"
        est_hold = "Jangan buka posisi baru"

    return label_skor, skor, est_hold, alasan


def cek_liquidity_sweep(df, lookback=15):
    candle = df.iloc[-2]
    hist = df.iloc[-(lookback + 2):-2]
    prev_low = hist['low'].min()
    prev_high = hist['high'].max()
    sweep_low = (candle['low'] < prev_low) and (candle['close'] > prev_low)
    sweep_high = (candle['high'] > prev_high) and (candle['close'] < prev_high)
    return sweep_low, sweep_high, prev_low, prev_high


def evaluasi_sinyal(sweep_low, sweep_high, skor, c, prev_low, prev_high, rezim):
    bb_low_hit = c['low'] <= c['BB_Lower']
    bb_high_hit = c['high'] >= c['BB_Upper']
    catatan = []

    if sweep_low and sweep_high:
        return {
            "judul": "⚠️ *SINYAL KONFLIK: SWEEP DUA ARAH*",
            "arah_utama": "⚪ *WAIT / JANGAN ENTRY DULU*",
            "arah_csv": "WAIT - Konflik (Sweep Dua Arah)",
            "info_sweep": f"Swing Disapu: Low `Rp {prev_low:,.0f}` & High `Rp {prev_high:,.0f}`\n",
            "konf_bb": f"BB: `Low {'Ya' if bb_low_hit else 'Tidak'} / High {'Ya' if bb_high_hit else 'Tidak'}`",
            "aksi_validasi": f"Tembus & tahan atas `Rp {prev_high:,.0f}` = *LONG* | Bawah `Rp {prev_low:,.0f}` = *SHORT*",
            "est_hold_override": "Jangan buka posisi dulu",
            "is_konflik": True,
            "catatan": ["Candle nyapu atas dan bawah sekaligus — volatilitas liar, rawan kena SL dua arah."],
            "tipe_log": "KONFLIK DUA ARAH",
        }

    if sweep_low:
        info_sweep = f"Swing Low Disapu: `Rp {prev_low:,.0f}`\n"
        konf_bb = f"BB Lower: `{'Ya' if bb_low_hit else 'Tidak'}`"
        if rezim == "RANGING" and not bb_low_hit:
            catatan.append("⚠️ Rezim RANGING tapi BB Lower belum kesentuh — validitas sweep lebih lemah.")

        if skor <= -SKOR_ARAH:
            catatan.insert(0, f"⚡ Sweep Low ngasih peluang pantul naik, tapi skor indikator + makro masih bearish (`{skor:+.1f}`).")
            return {
                "judul": "⚠️ *SINYAL KONFLIK: SWEEP LOW vs SKOR BEARISH*",
                "arah_utama": "⚪ *WAIT / JANGAN ENTRY DULU*",
                "arah_csv": "WAIT - Konflik (Sweep Low vs Bearish)",
                "info_sweep": info_sweep,
                "konf_bb": konf_bb,
                "aksi_validasi": f"Bullish MSS + Retest 5M = *LONG* | Tembus & tahan bawah `Rp {prev_low:,.0f}` = *SHORT*",
                "est_hold_override": "Jangan buka posisi dulu",
                "is_konflik": True,
                "catatan": catatan,
                "tipe_log": "KONFLIK SWEEP LOW",
            }
        elif skor >= SKOR_ARAH:
            return {
                "judul": "🟢 *RADAR LONG SEARAH: SWEEP LOW + SKOR BULLISH*",
                "arah_utama": "🟢 *LONG*",
                "arah_csv": "LONG (Searah)",
                "info_sweep": info_sweep,
                "konf_bb": konf_bb,
                "aksi_validasi": "Tunggu *Bullish MSS + Retest di 5M*",
                "est_hold_override": None,
                "is_konflik": False,
                "catatan": catatan,
                "tipe_log": "SWEEP LOW SEARAH",
            }
        else:
            catatan.insert(0, "Skor masih netral — jangan entry agresif sebelum konfirmasi 5M beneran kebentuk.")
            return {
                "judul": "🟢 *RADAR LONG (WASPADA): SWEEP LOW, SKOR NETRAL*",
                "arah_utama": "🟢 *PANTAU LONG (Konfirmasi Ketat)*",
                "arah_csv": "PANTAU LONG (Skor Netral)",
                "info_sweep": info_sweep,
                "konf_bb": konf_bb,
                "aksi_validasi": "Tunggu *Bullish MSS + Retest di 5M*",
                "est_hold_override": "Cuma setelah MSS + Retest 5M valid",
                "is_konflik": False,
                "catatan": catatan,
                "tipe_log": "SWEEP LOW NETRAL",
            }

    if sweep_high:
        info_sweep = f"Swing High Disapu: `Rp {prev_high:,.0f}`\n"
        konf_bb = f"BB Upper: `{'Ya' if bb_high_hit else 'Tidak'}`"
        if rezim == "RANGING" and not bb_high_hit:
            catatan.append("⚠️ Rezim RANGING tapi BB Upper belum kesentuh — validitas sweep lebih lemah.")

        if skor >= SKOR_ARAH:
            catatan.insert(0, f"⚡ Sweep High ngasih peluang tolak turun, tapi skor indikator + makro masih bullish (`{skor:+.1f}`).")
            return {
                "judul": "⚠️ *SINYAL KONFLIK: SWEEP HIGH vs SKOR BULLISH*",
                "arah_utama": "⚪ *WAIT / JANGAN ENTRY DULU*",
                "arah_csv": "WAIT - Konflik (Sweep High vs Bullish)",
                "info_sweep": info_sweep,
                "konf_bb": konf_bb,
                "aksi_validasi": f"Bearish MSS + Retest 5M = *SHORT* | Tembus & tahan atas `Rp {prev_high:,.0f}` = *LONG*",
                "est_hold_override": "Jangan buka posisi dulu",
                "is_konflik": True,
                "catatan": catatan,
                "tipe_log": "KONFLIK SWEEP HIGH",
            }
        elif skor <= -SKOR_ARAH:
            return {
                "judul": "🔴 *RADAR SHORT SEARAH: SWEEP HIGH + SKOR BEARISH*",
                "arah_utama": "🔴 *SHORT*",
                "arah_csv": "SHORT (Searah)",
                "info_sweep": info_sweep,
                "konf_bb": konf_bb,
                "aksi_validasi": "Tunggu *Bearish MSS + Retest di 5M*",
                "est_hold_override": None,
                "is_konflik": False,
                "catatan": catatan,
                "tipe_log": "SWEEP HIGH SEARAH",
            }
        else:
            catatan.insert(0, "Skor masih netral — jangan entry agresif sebelum konfirmasi 5M beneran kebentuk.")
            return {
                "judul": "🔴 *RADAR SHORT (WASPADA): SWEEP HIGH, SKOR NETRAL*",
                "arah_utama": "🔴 *PANTAU SHORT (Konfirmasi Ketat)*",
                "arah_csv": "PANTAU SHORT (Skor Netral)",
                "info_sweep": info_sweep,
                "konf_bb": konf_bb,
                "aksi_validasi": "Tunggu *Bearish MSS + Retest di 5M*",
                "est_hold_override": "Cuma setelah MSS + Retest 5M valid",
                "is_konflik": False,
                "catatan": catatan,
                "tipe_log": "SWEEP HIGH NETRAL",
            }

    if skor >= SKOR_KUAT:
        return {
            "judul": "🚀 *ALERT LONG: KONFLUENSI KUAT*",
            "arah_utama": "🟢 *LONG*",
            "arah_csv": "LONG (Konfluensi Kuat)",
            "info_sweep": "",
            "konf_bb": f"BB Lower: `{'Ya' if bb_low_hit else 'Tidak'}`",
            "aksi_validasi": "Tunggu *Bullish MSS + Retest di 5M*",
            "est_hold_override": None,
            "is_konflik": False,
            "catatan": catatan,
            "tipe_log": "TIME TO BUY",
        }

    if skor <= -SKOR_KUAT:
        return {
            "judul": "🔻 *ALERT SHORT: KONFLUENSI KUAT*",
            "arah_utama": "🔴 *SHORT*",
            "arah_csv": "SHORT (Konfluensi Kuat)",
            "info_sweep": "",
            "konf_bb": f"BB Upper: `{'Ya' if bb_high_hit else 'Tidak'}`",
            "aksi_validasi": "Tunggu *Bearish MSS + Retest di 5M*",
            "est_hold_override": None,
            "is_konflik": False,
            "catatan": catatan,
            "tipe_log": "TIME TO SELL",
        }

    return None


def kirim_daily_report():
    global last_daily_report_date
    now = datetime.now()
    hari_ini = now.strftime("%Y-%m-%d")

    if now.hour == 8 and last_daily_report_date != hari_ini:
        fng_val, fng_label, vix_val = ambil_data_makro()
        vix_str = f"{vix_val:.2f}" if vix_val is not None else "-"
        status_rem = "🔴 AKTIF (Trading Dijeda)" if EMERGENCY_BRAKE_ACTIVE else "🟢 AMAN (Siap Pantau)"

        pesan = (
            f"🌅 *DAILY REPORT — {hari_ini} (08:00 WIB)*\n"
            f"Status Rem Darurat: *{status_rem}*\n"
            f"Batas Loss Harian: `Rp {MAX_DAILY_LOSS_RP:,.0f} (0,75%)`\n"
            f"Risiko/Trade: `Rp {MAX_RISK_RP:,.0f} (0,25%)`\n"
            f"Fear & Greed: `{fng_val} ({fng_label})` | VIX: `{vix_str}`\n\n"
            f"📋 *Fokus Hari Ini:*\n"
            f"1. Cek tren BTC & ETH di TradingView (4H/1H)\n"
            f"2. Validasi Funding Rate, OI & Liquidation di CoinGlass\n"
            f"3. Tunggu sinyal *Sweep + MSS + Retest 5M*\n"
            f"🔗 Dashboard:\n{DASHBOARD_URL}"
        )
        kirim_telegram(pesan)
        last_daily_report_date = hari_ini


def scan_pasar():
    kirim_daily_report()

    if EMERGENCY_BRAKE_ACTIVE:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] REM DARURAT AKTIF — Pemindaian dijeda.")
        return

    sekarang = time.time()
    waktu_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    fng_val, fng_label, vix_val = ambil_data_makro()
    print(f"\n[{waktu_str}] Memindai {len(WATCHLIST)} aset x {len(TIMEFRAMES)} TF | FnG: {fng_val} | VIX: {f'{vix_val:.2f}' if vix_val else '-'}")

    for symbol in WATCHLIST:
        fut = ambil_data_futures(symbol)
        fr_str = f"{fut['funding']:+.4f}%" if fut['funding'] is not None else "-"
        oi_str = f"{fut['oi']/1e3:,.1f}K koin" if fut['sumber'] == "OKX" and fut['oi'] is not None else (f"${fut['oi']/1e6:,.1f}M" if fut['oi'] is not None else "-")

        for tf in TIMEFRAMES:
            try:
                ohlcv = exchange.fetch_ohlcv(symbol, timeframe=tf, limit=250)
                df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                df = hitung_indikator(df)

                rezim, saran_rezim, pengali_risiko = deteksi_rezim(df, fng_val, vix_val)
                sweep_low, sweep_high, prev_low, prev_high = cek_liquidity_sweep(df)
                c = df.iloc[-2]
                harga = c['close']
                trend_ema = "BULLISH" if c['EMA_20'] > c['EMA_50'] else "BEARISH"
                label_skor, skor, est_hold, alasan = hitung_kesimpulan(c, fng_val, vix_val, tf)

                key = (symbol, tf)
                last_t = last_alert_time.get(key, 0)
                boleh_kirim = (sekarang - last_t) >= COOLDOWN_MAP.get(tf, 900)

                if rezim == "FREE FALL":
                    print(f"  - {symbol} ({tf}) | REZIM: FREE FALL (Alert entry diblokir)")
                    continue

                sinyal = evaluasi_sinyal(sweep_low, sweep_high, skor, c, prev_low, prev_high, rezim)

                if sinyal and sinyal["is_konflik"] and not KIRIM_ALERT_KONFLIK:
                    print(f"  - {symbol} ({tf}) | Rezim: {rezim} | {sinyal['arah_csv']} (Alert disembunyikan) | Skor: {skor:+.1f}")
                    continue

                if sinyal and boleh_kirim:
                    risk_disesuaikan = MAX_RISK_RP * pengali_risiko
                    alasan_text = "\n".join(alasan)
                    vix_str = f"{vix_val:.2f}" if vix_val is not None else "-"
                    est_hold_tampil = sinyal["est_hold_override"] or est_hold
                    baris_catatan = ("\n" + "\n".join(sinyal["catatan"])) if sinyal["catatan"] else ""

                    if sinyal["is_konflik"]:
                        baris_risiko = f"4. Skip dulu — kalo tetap maksa setelah validasi, max risk *Rp {risk_disesuaikan:,.0f}* | Min R:R *1:2*"
                    else:
                        baris_risiko = f"4. Max Risk Saat Ini: *Rp {risk_disesuaikan:,.0f}* | Min R:R *1:2*"

                    pesan = (
                        f"{sinyal['judul']}\n"
                        f"Aset: *{symbol}* ({tf}) | Rezim: *{rezim}*\n"
                        f"Waktu: `{waktu_str}`\n"
                        f"Harga Close: `Rp {harga:,.0f}`\n"
                        f"{sinyal['info_sweep']}"
                        f"Trend (EMA 20/50): *{trend_ema}* | RSI: `{c['RSI_14']:.1f}` | {sinyal['konf_bb']}\n"
                        f"StochRSI: `{c['StochRSI_K']:.1f}/{c['StochRSI_D']:.1f}` | FnG: `{fng_val}` | VIX: `{vix_str}`\n"
                        f"Futures ({fut['sumber']}): Funding `{fr_str}` | OI `{oi_str}`\n\n"
                        f"📌 *Arah Utama:* {sinyal['arah_utama']}\n"
                        f"Skor Indikator+Makro: `{skor:+.1f} / 6.5` ({label_skor})\n"
                        f"Est. Hold: `{est_hold_tampil}`\n"
                        f"🚦 *Saran Rezim:* {saran_rezim}{baris_catatan}\n\n"
                        f"💡 *Dasar Alasan:*\n{alasan_text}\n\n"
                        f"📋 *Checklist Sebelum Entry:*\n"
                        f"1. Cek tren 4H & zona 1H di TradingView\n"
                        f"2. Cek OI / Funding / Liquidation di CoinGlass\n"
                        f"3. Validasi: {sinyal['aksi_validasi']}\n"
                        f"{baris_risiko}\n\n"
                        f"🔗 Dashboard:\n{DASHBOARD_URL}"
                    )
                    kirim_telegram(pesan)
                    catat_audit_log(waktu_str, symbol, tf, rezim, sinyal["tipe_log"], harga, sinyal["arah_csv"], skor, fr_str, oi_str)
                    last_alert_time[key] = sekarang
                    print(f"  [ALERT] {symbol} ({tf}) [{rezim}] -> {sinyal['arah_csv']} | Skor: {skor:+.1f} | FR: {fr_str}")
                else:
                    print(f"  - {symbol} ({tf}) | Rezim: {rezim} | Skor: {skor:+.1f} | FR: {fr_str}")

                time.sleep(1.5)
            except Exception as e:
                print(f"  - Error pada {symbol} ({tf}): {e}")


if __name__ == "__main__":
    scan_pasar()
