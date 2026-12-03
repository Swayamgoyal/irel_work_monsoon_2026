"""
Large-scale Sindhi Wikipedia scraper via MediaWiki API.
Extracts full clean articles and saves to sindhi/data/raw/manual/
"""

import os
import sys
import time
import logging
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

API_URL = "https://sd.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "SindhiCorpusCollector/1.0 (academic research)"}

def get_random_titles(count=50):
    params = {
        "action": "query",
        "list": "random",
        "rnnamespace": "0",
        "rnlimit": str(count),
        "format": "json"
    }
    try:
        r = requests.get(API_URL, params=params, headers=HEADERS, timeout=10)
        if r.status_code == 200:
            data = r.json()
            return [p["title"] for p in data.get("query", {}).get("random", [])]
    except Exception as e:
        logger.warning(f"Error fetching titles: {e}")
    return []

def get_article_text(title):
    params = {
        "action": "parse",
        "page": title,
        "prop": "text",
        "format": "json",
        "redirects": "1"
    }
    try:
        r = requests.get(API_URL, params=params, headers=HEADERS, timeout=10)
        if r.status_code == 200:
            html = r.json().get("parse", {}).get("text", {}).get("*", "")
            soup = BeautifulSoup(html, "html.parser")
            for tag in ["script", "style", "table", "nav", "aside"]:
                for el in soup.find_all(tag):
                    el.decompose()
            text = soup.get_text()
            lines = [l.strip() for l in text.split("\n") if len(l.strip()) > 30]
            return "\n".join(lines)
    except Exception:
        pass
    return ""

def main(target_articles=1500):
    output_path = "sindhi/data/raw/manual/wikipedia_manual_large.txt"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    seen_titles = set()
    saved_count = 0
    total_chars = 0

    logger.info(f"Targeting {target_articles} Sindhi Wikipedia articles...")
    pbar = tqdm(total=target_articles, desc="Scraping Sindhi Wiki")

    with open(output_path, "a", encoding="utf-8") as out_f:
        while saved_count < target_articles:
            titles = get_random_titles(count=50)
            if not titles:
                time.sleep(2)
                continue
            for title in titles:
                if title in seen_titles:
                    continue
                seen_titles.add(title)
                text = get_article_text(title)
                if len(text) > 150:
                    out_f.write(text + "\n\n")
                    saved_count += 1
                    total_chars += len(text)
                    pbar.update(1)
                    if saved_count >= target_articles:
                        break
                time.sleep(0.05)

    pbar.close()
    logger.info(f"Saved {saved_count} articles ({total_chars:,} chars) -> {output_path}")

if __name__ == "__main__":
    main(target_articles=1500)
