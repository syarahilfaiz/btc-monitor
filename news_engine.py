"""
RSS News Aggregator & Indonesian Market Sentiment / Red-Flag Tagger.
Menggunakan RSS gratis dari CNBC Indonesia, Kontan, dan Google News per emiten.
"""
from __future__ import annotations

import urllib.parse
from typing import Dict, List

import feedparser
import pandas as pd

POSITIVE_KEYWORDS = [
    "laba naik", "laba bersih melesat", "melonjak", "dividen", "kontrak baru",
    "ekspansi", "buyback", "akuisisi", "rekomendasi beli", "surplus",
    "tumbuh", "cetak laba", "rekor", "investasi", "strategis", "menguat",
]

RISK_KEYWORDS = [
    "uma", "unusual market activity", "suspensi", "disuspensi", "pkpu",
    "pailit", "gagal bayar", "rugi", "anjlok", "arb", "delisting",
    "right issue", "dilusi", "sanksi", "turun tajam", "peringatan", "utang",
]

MARKET_FEEDS = {
    "CNBC Indonesia Market": "https://www.cnbcindonesia.com/market/rss",
    "Kontan Investasi": "https://investasi.kontan.co.id/rss",
    "CNBC Indonesia Umum": "https://www.cnbcindonesia.com/rss",
}


def tag_sentiment(text: str) -> str:
    """Memberi label sentimen & red-flag sederhana berbasis kata kunci."""
    low = (text or "").lower()
    if any(k in low for k in RISK_KEYWORDS):
        return "Waspada / Red Flag"
    if any(k in low for k in POSITIVE_KEYWORDS):
        return "Positif"
    return "Netral"


def _parse_feed(url: str, source_name: str, limit: int = 20) -> List[Dict]:
    items: List[Dict] = []
    try:
        parsed = feedparser.parse(url)
        for entry in parsed.entries[:limit]:
            title = entry.get("title", "").strip()
            summary = entry.get("summary", "").strip()
            link = entry.get("link", "").strip()
            published = entry.get("published", "")
            items.append(
                {
                    "Sumber": source_name,
                    "Judul": title,
                    "Sentimen": tag_sentiment(f"{title} {summary}"),
                    "Waktu": published,
                    "Link": link,
                }
            )
    except Exception:
        pass
    return items


def fetch_market_news(limit_per_source: int = 15) -> pd.DataFrame:
    """Mengambil berita pasar modal Indonesia terbaru dari RSS CNBC & Kontan."""
    all_items: List[Dict] = []
    for name, url in MARKET_FEEDS.items():
        all_items.extend(_parse_feed(url, name, limit=limit_per_source))
    if not all_items:
        return pd.DataFrame(columns=["Sumber", "Judul", "Sentimen", "Waktu", "Link"])
    df = pd.DataFrame(all_items).drop_duplicates(subset=["Judul"]).reset_index(drop=True)
    return df


def fetch_ticker_news(ticker: str, limit: int = 10) -> pd.DataFrame:
    """Mengambil berita spesifik satu emiten via Google News RSS (Bahasa Indonesia)."""
    q = urllib.parse.quote(f'"{ticker.upper()}" saham OR emiten BEI')
    url = f"https://news.google.com/rss/search?q={q}&hl=id&gl=ID&ceid=ID:id"
    items = _parse_feed(url, f"Google News ({ticker.upper()})", limit=limit)
    if not items:
        return pd.DataFrame(columns=["Sumber", "Judul", "Sentimen", "Waktu", "Link"])
    return pd.DataFrame(items)
