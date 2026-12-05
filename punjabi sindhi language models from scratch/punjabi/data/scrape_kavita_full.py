"""
High-throughput scraper for Punjabi Kavita (punjabi-kavita.com)
Crawls large-scale poetry, prose, biographies, and literary texts.
"""

import os
import sys
import time
import logging
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

BASE_URL = "https://www.punjabi-kavita.com/"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

def fetch_soup(url):
    try:
        resp = requests.get(url, headers=HEADERS, timeout=8)
        if resp.status_code == 200:
            return BeautifulSoup(resp.content, "html.parser")
    except Exception:
        pass
    return None

def extract_content(soup):
    if not soup:
        return ""
    for tag in ["script", "style", "header", "footer", "nav", "aside"]:
        for el in soup.find_all(tag):
            el.decompose()
    text = soup.get_text()
    lines = []
    for line in text.split("\n"):
        line = line.strip()
        if len(line) > 25 and "punjabi-kavita" not in line.lower() and "copyright" not in line.lower():
            lines.append(line)
    return "\n".join(lines)

def process_url(url):
    soup = fetch_soup(url)
    text = extract_content(soup)
    if len(text) > 150:
        return text
    return None

def main(max_pages=3000):
    output_path = "punjabi/data/raw/manual/punjabi_kavita_main.txt"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    logger.info("Discovering URLs on punjabi-kavita.com...")
    home_soup = fetch_soup(BASE_URL)
    if not home_soup:
        logger.error("Could not load homepage")
        return

    visited_categories = set()
    category_links = set()
    for a in home_soup.find_all("a"):
        href = a.get("href")
        if href and href.endswith(".php") and not href.startswith("http"):
            category_links.add(urljoin(BASE_URL, href))

    logger.info(f"Found {len(category_links)} primary category pages.")

    # Expand to sub-pages
    all_pages = set(category_links)
    logger.info("Scanning for sub-pages...")
    for cat_url in list(category_links)[:100]:
        cat_soup = fetch_soup(cat_url)
        if cat_soup:
            for a in cat_soup.find_all("a"):
                href = a.get("href")
                if href and href.endswith(".php") and not href.startswith("http"):
                    all_pages.add(urljoin(BASE_URL, href))
        if len(all_pages) >= max_pages:
            break

    target_urls = list(all_pages)[:max_pages]
    logger.info(f"Starting parallel download of {len(target_urls)} pages...")

    saved_count = 0
    total_chars = 0
    with open(output_path, "a", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=8) as executor:
            future_to_url = {executor.submit(process_url, url): url for url in target_urls}
            for future in tqdm(as_completed(future_to_url), total=len(target_urls), desc="Crawling Kavita"):
                res = future.result()
                if res:
                    out_f.write(res + "\n\n")
                    saved_count += 1
                    total_chars += len(res)

    logger.info(f"Crawled {saved_count} pages ({total_chars:,} chars) -> {output_path}")

if __name__ == "__main__":
    main(max_pages=2000)
