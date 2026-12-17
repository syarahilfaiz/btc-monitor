"""
Pengirim sinyal radar IDX ke Telegram (support Group Topics / message_thread_id).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import requests


def format_signal_card(row: Dict) -> str:
    """Format kartu sinyal ringkas siap kirim ke Telegram."""
    emoji = "🟢" if "BUY" in row["Sinyal"] else ("🔴" if "SELL" in row["Sinyal"] else "⚪")
    flag_line = f"\n⚠️ *Peringatan:* {row['Risk_Flag']}" if row.get("Risk_Flag") else ""
    return (
        f"{emoji} *{row['Sinyal']} — {row['Ticker']}* ({row['Regime']})\n"
        f"Harga: `Rp{row['Harga']:,}` ({row['Chg%']:+.2f}%)\n"
        f"Skor: Buy {row['Skor_Buy']} | Sell {row['Skor_Sell']} | ADX {row['ADX']} | RSI {row['RSI']}\n"
        f"Vol Ratio: `{row['Vol_Ratio']}x` | Nilai MA20: `Rp{row['Val_MA20_Miliar']} M`\n"
        f"Entry: `Rp{row['Entry']:,}` | SL: `Rp{row['SL']:,}`\n"
        f"TP1: `Rp{row['TP1']:,}` | TP2: `Rp{row['TP2']:,}`\n"
        f"Max Lot: `{row['Max_Lot']} lot` (~Rp{row['Nilai_Posisi_Rp']:,})\n"
        f"Alasan: _{row['Alasan']}_{flag_line}"
    )


def send_telegram_message(
    bot_token: str,
    chat_id: str,
    text: str,
    topic_id: Optional[str] = None,
) -> Tuple[bool, str]:
    """Kirim pesan teks ke chat/grup/topik Telegram dan kembalikan (sukses, detail)."""
    token = (bot_token or "").strip()
    cid = (chat_id or "").strip()
    if not token or not cid:
        return False, "Bot Token atau Chat ID masih kosong."
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": cid,
        "text": text,
        "parse_mode": "Markdown",
        "disable_web_page_preview": True,
    }
    tid = str(topic_id or "").strip()
    if tid.isdigit():
        payload["message_thread_id"] = int(tid)
    try:
        resp = requests.post(url, json=payload, timeout=10)
        if resp.status_code == 200:
            return True, "OK"
        try:
            desc = resp.json().get("description", resp.text)
        except Exception:
            desc = resp.text
        return False, f"HTTP {resp.status_code}: {desc}"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def test_telegram_connection(
    bot_token: str,
    chat_id: str,
    topic_id: Optional[str] = None,
) -> Tuple[bool, str]:
    """Kirim pesan tes singkat ke chat/topik Telegram."""
    return send_telegram_message(
        bot_token,
        chat_id,
        "✅ *IDX Radar terhubung!*\nNotifikasi sinyal saham Indonesia siap dikirim ke topik ini.",
        topic_id=topic_id,
    )


def send_radar_summary(
    bot_token: str,
    chat_id: str,
    rows: List[Dict],
    max_items: int = 10,
    topic_id: Optional[str] = None,
) -> Tuple[int, str]:
    """Kirim beberapa sinyal teratas sekaligus ke chat/topik Telegram."""
    sent = 0
    last_err = ""
    for r in rows[:max_items]:
        ok, err = send_telegram_message(bot_token, chat_id, format_signal_card(r), topic_id=topic_id)
        if ok:
            sent += 1
        else:
            last_err = err
    return sent, last_err
