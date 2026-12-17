import os
from pathlib import Path
import pandas as pd

from news_engine import fetch_ticker_news
from screener import scan_idx_batch
from telegram_bot import format_signal_card, send_telegram_message

BOT_TOKEN = os.getenv("IDX_TELEGRAM_BOT_TOKEN", "")
CHAT_ID = os.getenv("TELEGRAM_GROUP_CHAT_ID", "")
TOPIC_ID = os.getenv("IDX_TELEGRAM_TOPIC_ID", "2")

TICKERS_FILE = Path(__file__).parent / "idx_tickers.csv"


def check_red_flag_news(ticker: str) -> str:
    try:
        df_news = fetch_ticker_news(ticker, limit=5)
        if not df_news.empty:
            flags = df_news[df_news["Sentimen"].str.contains("Red Flag", na=False)]
            if not flags.empty:
                return f"\n🚨 *Red Flag News:* {flags.iloc[0]['Judul']}"
    except Exception:
        pass
    return ""


def main() -> None:
    tickers_df = pd.read_csv(TICKERS_FILE)
    result_df, diag = scan_idx_batch(
        tickers_df=tickers_df,
        batch_size=25,
        delay_sec=0.8,
        period="6mo",
        interval="1d",
        capital_idr=10_000_000,
        risk_pct=0.5,
    )
    print(f"Scan selesai -> OK: {diag['ok']} | Gagal: {diag['failed']}")
    if result_df.empty:
        print("Error:", diag.get("errors"))
        return

    filtered = result_df[
        (result_df["Sinyal"] != "NEUTRAL")
        & (result_df["Val_MA20_Miliar"] >= 1.0)
    ].head(10)

    sent = 0
    for _, row in filtered.iterrows():
        card = format_signal_card(row.to_dict()) + check_red_flag_news(row["Ticker"])
        ok, err = send_telegram_message(BOT_TOKEN, CHAT_ID, card, topic_id=TOPIC_ID)
        if ok:
            sent += 1
            print(f"[TERKIRIM] {row['Sinyal']} - {row['Ticker']}")
        else:
            print(f"[GAGAL] {row['Ticker']}: {err}")
    print(f"Total terkirim: {sent}")


if __name__ == "__main__":
    main()
