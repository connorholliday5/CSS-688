# Google News scraper via RSS: 3 separate searches (one per keyword)
import argparse
import csv
import json
import os
import re
import time
import feedparser

from dataclasses import dataclass, asdict
from typing import List, Dict

import requests
from bs4 import BeautifulSoup
import matplotlib.pyplot as plt



# Data container

@dataclass
class NewsItem:
    keyword: str   # which keyword produced this result
    title: str
    abstract: str  
    url: str
    source: str


# Google News scraping (RSS) for a single keyword

def scrape_google_news(keyword: str, limit: int) -> List[NewsItem]:
    """
    Use Google News RSS (stable) and feedparser to get items for one keyword.
    Returns up to `limit` NewsItem rows.
    """
    base = "https://news.google.com/rss/search"
    from urllib.parse import urlencode
    qs = urlencode({"q": keyword, "hl": "en-US", "gl": "US", "ceid": "US:en"})
    url = f"{base}?{qs}"

    feed = feedparser.parse(url)

    items: List[NewsItem] = []
    for entry in feed.entries[:limit]:
        title = entry.get("title", "").strip()
        link = entry.get("link", "").strip()

        src = "Google News"
        if "source" in entry and entry.source:
           
            src = entry.source.get("title", src)

        desc = entry.get("summary", "").strip()

        if title and link:
            items.append(
                NewsItem(
                    keyword=keyword,
                    title=title,
                    abstract=desc,
                    url=link,
                    source=src,
                )
            )

    return items

# Storage
def save_json_csv(items: List[NewsItem], prefix: str):
    json_path = os.path.join( f"{prefix}.json")
    csv_path = os.path.join( f"{prefix}.csv")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump([asdict(i) for i in items], f, ensure_ascii=False, indent=2)

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["Title", "Source", "Keyword", "Abstract", "URL"]
        )
        writer.writeheader()
        for it in items:
            writer.writerow({
                "Title": it.title,
                "Source": it.source,
                "Keyword": it.keyword,
                "Abstract": it.abstract,
                "URL": it.url,
            })

    return json_path, csv_path


# Plot
def count_terms_in_titles(items: List[NewsItem], terms: List[str]) -> Dict[str, int]:
    counts = {t: 0 for t in terms}
    for it in items:
        title_lower = it.title.lower()
        for t in terms:
            counts[t] += title_lower.count(t.lower())
    return counts

def plot_histogram(counts: Dict[str, int], prefix: str) -> str:
   
    path = os.path.join(f"{prefix}_hist.png")

    labels = list(counts.keys())
    values = [counts[k] for k in labels]

    plt.figure(figsize=(8, 5))
    plt.bar(labels, values)
    plt.title("Keyword Frequency in Google News Titles (RSS)")
    plt.xlabel("Keywords")
    plt.ylabel("Occurrences")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path

# Main
def main():
    parser = argparse.ArgumentParser(
        description="Scrape Google News (RSS) for 3 separate keywords and analyze keyword frequencies in titles."
    )
    parser.add_argument(
        "--queries",
        nargs="+",
        default=["ChatGPT", "Reinforcement Learning", "AI"],
        help="Three keywords to search (default: ChatGPT, Reinforcement Learning, AI)",
    )
    parser.add_argument("--limit", type=int, default=50, help="Max results per keyword (default 50)")
    parser.add_argument("--terms", nargs="+", help="Terms to count (default = same as queries)")
    args = parser.parse_args()

    keywords = args.queries
    terms = args.terms if args.terms else keywords

    all_items: List[NewsItem] = []
    for kw in keywords:
        print(f"\nGoogle News RSS for: {kw}")
        items = scrape_google_news(kw, args.limit)
        all_items.extend(items)
        prefix = f"google_{re.sub(r'[^A-Za-z0-9]+','_', kw)}_{args.limit}"
        json_path, csv_path = save_json_csv(items, prefix)
        print(f"Saved: {csv_path}")
        print(f"Saved: {json_path}")
        time.sleep(1)

    counts = count_terms_in_titles(all_items, terms)
    hist_prefix = f"google_q{len(keywords)}_{args.limit}"
    hist_path = plot_histogram(counts, hist_prefix)

    print("\n Summary")
    print(f"Total items (all keywords): {len(all_items)}")
    print(f"Counts: {counts}")
    print(f"Histogram: {hist_path}")


if __name__ == "__main__":
    main()
