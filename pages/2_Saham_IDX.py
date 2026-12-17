"""
Halaman Saham Indonesia (IDX Radar) untuk Streamlit Cloud Multi-Page.
Taruh di: pages/2_Saham_IDX.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from news_engine import fetch_market_news, fetch_ticker_news
from screener import fetch_single_stock, scan_idx_batch
from telegram_bot import send_radar_summary, test_telegram_connection

st.set_page_config(
    page_title="IDX Radar — Saham Indonesia",
    page_icon="📊",
    layout="wide",
)

DEFAULT_TICKERS_PATH = ROOT_DIR / "idx_tickers.csv"


def _get_secret(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return os.getenv(key, default)


@st.cache_data(ttl=300)
def load_default_tickers() -> pd.DataFrame:
    if DEFAULT_TICKERS_PATH.exists():
        return pd.read_csv(DEFAULT_TICKERS_PATH)
    return pd.DataFrame({"ticker": ["CNMA", "TLKM", "ISAT", "PWON"], "sector": ["Consumer", "Infra", "Infra", "Property"]})


@st.cache_data(ttl=600)
def cached_market_news() -> pd.DataFrame:
    return fetch_market_news(limit_per_source=15)


st.title("📊 IDX Radar — Screener Saham Indonesia & News")
st.caption("Terintegrasi dengan web Crypto Radar • Alert otomatis ke grup Tuban Academy (Topic: Saham idx).")

with st.sidebar:
    st.header("Pengaturan Scan & Risiko")
    uploaded_csv = st.file_uploader(
        "Upload CSV Semua Emiten BEI (opsional)",
        type=["csv"],
        key="idx_csv_upload",
        help="Harus punya kolom 'ticker' (tanpa .JK). Kosongkan untuk pakai idx_tickers.csv bawaan.",
    )
    tickers_df = pd.read_csv(uploaded_csv) if uploaded_csv is not None else load_default_tickers()
    st.info(f"Daftar aktif: **{len(tickers_df)} emiten**")

    timeframe = st.selectbox("Timeframe Scan", ["1d", "1h"], index=0, key="idx_tf")
    period = st.selectbox("Rentang Data Historis", ["6mo", "1y", "3mo"], index=0, key="idx_period")
    batch_size = st.slider("Batch Size (anti rate-limit)", 10, 80, 25, step=5, key="idx_batch")
    delay_sec = st.slider("Jeda Antar Batch (detik)", 0.2, 3.0, 0.8, step=0.2, key="idx_delay")

    st.subheader("Manajemen Risiko")
    capital_idr = st.number_input("Modal Trading (Rp)", min_value=1_000_000, value=10_000_000, step=1_000_000, key="idx_cap")
    risk_pct = st.number_input("Batas Risiko per Trade (%)", min_value=0.1, max_value=5.0, value=0.5, step=0.1, key="idx_risk")
    min_val_miliar = st.number_input("Min. Nilai Transaksi Harian (Rp Miliar)", min_value=0.0, value=1.0, step=0.5, key="idx_liq")

    st.subheader("Notifikasi Telegram (Saham idx)")
    tg_token = st.text_input("Bot Token Saham", value=_get_secret("IDX_TELEGRAM_BOT_TOKEN"), type="password", key="idx_tg_token")
    tg_chat_id = st.text_input("Chat ID Grup", value=_get_secret("TELEGRAM_GROUP_CHAT_ID", "-1005996648421"), key="idx_tg_chat")
    tg_topic_id = st.text_input("Topic ID", value=_get_secret("IDX_TELEGRAM_TOPIC_ID", "2"), key="idx_tg_topic")
    auto_send_tg = st.checkbox("Otomatis kirim sinyal setelah scan", value=False, key="idx_auto_tg")

    if st.button("🔔 Tes Bot Telegram", width="stretch", key="idx_tg_test"):
        ok, msg = test_telegram_connection(tg_token, tg_chat_id, topic_id=tg_topic_id)
        if ok:
            st.success("Pesan tes berhasil masuk ke topik Saham idx!")
        else:
            st.error(f"Gagal kirim ke Telegram: {msg}")

tab_screener, tab_chart, tab_news = st.tabs(["🔎 All-IDX Screener", "📈 Chart & Berita Emiten", "📰 Market News Feed"])

with tab_screener:
    col_btn1, _ = st.columns([2, 6])
    run_scan = col_btn1.button("🚀 Mulai Scan Semua Emiten", type="primary", width="stretch", key="idx_run_scan")

    if run_scan:
        bar = st.progress(0, text="Memulai batch scan...")

        def _update(done: int, total: int):
            bar.progress(done / total, text=f"Memindai {done}/{total} emiten...")

        result_df, diag = scan_idx_batch(
            tickers_df=tickers_df,
            batch_size=batch_size,
            delay_sec=delay_sec,
            period=period,
            interval=timeframe,
            capital_idr=capital_idr,
            risk_pct=risk_pct,
            progress_callback=_update,
        )
        bar.empty()
        st.session_state["idx_scan_results"] = result_df
        st.session_state["idx_scan_diag"] = diag

        if auto_send_tg and not result_df.empty and tg_token and tg_chat_id:
            active_rows = result_df[
                (result_df["Sinyal"] != "NEUTRAL") & (result_df["Val_MA20_Miliar"] >= min_val_miliar)
            ].to_dict("records")
            if active_rows:
                sent, err = send_radar_summary(tg_token, tg_chat_id, active_rows, max_items=10, topic_id=tg_topic_id)
                if sent > 0:
                    st.success(f"Auto-kirim berhasil: {sent} sinyal masuk ke topik Saham idx.")
                else:
                    st.error(f"Auto-kirim Telegram gagal: {err}")

    df_res = st.session_state.get("idx_scan_results", pd.DataFrame())
    diag = st.session_state.get("idx_scan_diag")

    if diag is not None and df_res.empty:
        st.error(f"Scan selesai tapi **0 emiten berhasil diolah** (gagal: {diag.get('failed', 0)}).")
        if diag.get("errors"):
            st.code("\n".join(diag["errors"]))
        st.caption("Coba turunkan Batch Size ke 10, naikkan jeda ke 1.5 detik, atau cek koneksi jaringan.")
    elif df_res.empty:
        st.info("Klik **Mulai Scan Semua Emiten** untuk menarik sinyal Buy/Sell terbaru.")
    else:
        if diag and diag.get("failed", 0) > 0:
            st.warning(f"Berhasil scan **{diag['ok']}** emiten ({diag['failed']} dilewati/gagal).")

        f1, f2, f3 = st.columns(3)
        sig_filter = f1.multiselect(
            "Filter Sinyal",
            ["STRONG BUY", "BUY", "NEUTRAL", "SELL", "STRONG SELL"],
            default=["STRONG BUY", "BUY", "SELL", "STRONG SELL"],
            key="idx_sig_filter",
        )
        sectors = sorted(df_res["Sektor"].dropna().unique().tolist())
        sec_filter = f2.multiselect("Filter Sektor", sectors, default=sectors, key="idx_sec_filter")
        apply_liq = f3.checkbox("Terapkan Filter Likuiditas Min.", value=True, key="idx_apply_liq")

        filtered = df_res[df_res["Sinyal"].isin(sig_filter) & df_res["Sektor"].isin(sec_filter)]
        if apply_liq:
            filtered = filtered[filtered["Val_MA20_Miliar"] >= min_val_miliar]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Terscan", len(df_res))
        m2.metric("Sinyal Buy", int(filtered["Sinyal"].isin(["BUY", "STRONG BUY"]).sum()))
        m3.metric("Sinyal Sell", int(filtered["Sinyal"].isin(["SELL", "STRONG SELL"]).sum()))
        m4.metric("Lolos Filter", len(filtered))

        st.dataframe(filtered, width="stretch", hide_index=True)

        c_dl, c_tg = st.columns([2, 2])
        c_dl.download_button(
            "⬇️ Export CSV Hasil Scan",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="idx_radar_signals.csv",
            mime="text/csv",
            key="idx_dl_csv",
        )
        if c_tg.button("📨 Kirim Top 10 Sinyal ke Telegram", key="idx_send_top10"):
            active_rows = filtered[filtered["Sinyal"] != "NEUTRAL"].to_dict("records")
            if not active_rows:
                st.warning("Tidak ada sinyal Buy/Sell yang lolos filter saat ini.")
            else:
                sent, err = send_radar_summary(tg_token, tg_chat_id, active_rows, max_items=10, topic_id=tg_topic_id)
                if sent > 0:
                    st.success(f"Berhasil mengirim {sent} sinyal ke topik Saham idx.")
                else:
                    st.error(f"Gagal mengirim ke Telegram: {err}")

with tab_chart:
    ticker_options = tickers_df["ticker"].astype(str).str.upper().tolist()
    default_idx = ticker_options.index("CNMA") if "CNMA" in ticker_options else 0
    selected_ticker = st.selectbox("Pilih Kode Emiten", ticker_options, index=default_idx, key="idx_sel_ticker")
    custom_ticker = st.text_input("Atau ketik kode emiten lain (mis. BBCA, BUMI, WIFI)", "", key="idx_custom_ticker").strip().upper()
    active_ticker = custom_ticker if custom_ticker else selected_ticker

    if active_ticker:
        cdf = fetch_single_stock(active_ticker, period="6mo", interval=timeframe)
        if cdf.empty:
            st.warning(f"Data harga untuk {active_ticker}.JK tidak ditemukan.")
        else:
            fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.6, 0.2, 0.2])
            fig.add_trace(
                go.Candlestick(x=cdf.index, open=cdf["Open"], high=cdf["High"], low=cdf["Low"], close=cdf["Close"], name=active_ticker),
                row=1, col=1,
            )
            fig.add_trace(go.Scatter(x=cdf.index, y=cdf["EMA20"], name="EMA20", line=dict(width=1.2)), row=1, col=1)
            fig.add_trace(go.Scatter(x=cdf.index, y=cdf["EMA50"], name="EMA50", line=dict(width=1.2)), row=1, col=1)
            fig.add_trace(go.Scatter(x=cdf.index, y=cdf["UT_Stop"], name="UT Stop", line=dict(dash="dot", width=1.4)), row=1, col=1)
            fig.add_trace(go.Scatter(x=cdf.index, y=cdf["BB_Upper"], name="BB Upper", line=dict(width=0.8, color="rgba(150,150,150,0.5)")), row=1, col=1)
            fig.add_trace(go.Scatter(x=cdf.index, y=cdf["BB_Lower"], name="BB Lower", line=dict(width=0.8, color="rgba(150,150,150,0.5)")), row=1, col=1)
            fig.add_trace(go.Bar(x=cdf.index, y=cdf["Volume"], name="Volume"), row=2, col=1)
            fig.add_trace(go.Scatter(x=cdf.index, y=cdf["RSI"], name="RSI(14)"), row=3, col=1)
            fig.add_hline(y=70, line_dash="dash", row=3, col=1)
            fig.add_hline(y=30, line_dash="dash", row=3, col=1)
            fig.update_layout(height=680, xaxis_rangeslider_visible=False, title=f"Chart {active_ticker} ({timeframe})")
            st.plotly_chart(fig, width="stretch")

            st.subheader(f"📰 Berita Terbaru: {active_ticker}")
            tnews = fetch_ticker_news(active_ticker, limit=8)
            if tnews.empty:
                st.info("Belum ada berita terbaru yang terindeks untuk emiten ini.")
            else:
                for _, item in tnews.iterrows():
                    badge = "🚨" if "Red Flag" in item["Sentimen"] else ("🟢" if item["Sentimen"] == "Positif" else "⚪")
                    st.markdown(f"- {badge} **[{item['Sentimen']}]** [{item['Judul']}]({item['Link']}) — *{item['Waktu']}*")

with tab_news:
    st.subheader("Feed Berita Pasar Modal Indonesia")
    if st.button("🔄 Refresh Berita", key="idx_refresh_news"):
        cached_market_news.clear()
    news_df = cached_market_news()
    if news_df.empty:
        st.warning("Gagal memuat RSS berita saat ini. Cek koneksi internet.")
    else:
        sent_filter = st.multiselect(
            "Filter Sentimen",
            ["Positif", "Netral", "Waspada / Red Flag"],
            default=["Positif", "Netral", "Waspada / Red Flag"],
            key="idx_sent_filter",
        )
        nfilt = news_df[news_df["Sentimen"].isin(sent_filter)]
        for _, row in nfilt.iterrows():
            badge = "🚨" if "Red Flag" in row["Sentimen"] else ("🟢" if row["Sentimen"] == "Positif" else "⚪")
            st.markdown(f"- {badge} **{row['Sumber']}** | [{row['Judul']}]({row['Link']}) `[{row['Sentimen']}]`")
