"""
Multi-threaded scraper for Sindhi Adabi Board (sindhiadabiboard.org)
Crawls literary books, quarterly journals, and classical Sindhi prose.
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

BASE_URL = "http://www.sindhiadabiboard.org/"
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
        if len(line) > 25 and "sindhiadabiboard" not in line.lower() and "copyright" not in line.lower():
            lines.append(line)
    return "\n".join(lines)

def process_url(url):
    soup = fetch_soup(url)
    text = extract_content(soup)
    if len(text) > 200:
        return text
    return None

def main(max_pages=2000):
    output_path = "sindhi/data/raw/manual/sindhi_adabi_full.txt"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    logger.info("Discovering URLs on sindhiadabiboard.org...")
    home_soup = fetch_soup(BASE_URL)
    if not home_soup:
        logger.error("Could not load Sindhi Adabi homepage")
        return

    section_links = set()
    for a in home_soup.find_all("a"):
        href = a.get("href")
        if href and (href.endswith(".htm") or href.endswith(".html") or href.endswith(".php") or "/" in href) and not href.startswith("mailto:"):
            section_links.add(urljoin(BASE_URL, href))

    logger.info(f"Found {len(section_links)} section links.")

    all_pages = set(section_links)
    logger.info("Discovering book chapter pages...")
    for sec_url in list(section_links)[:50]:
        sec_soup = fetch_soup(sec_url)
        if sec_soup:
            for a in sec_soup.find_all("a"):
                href = a.get("href")
                if href and (href.endswith(".htm") or href.endswith(".html")):
                    all_pages.add(urljoin(sec_url, href))
        if len(all_pages) >= max_pages:
            break

    target_urls = list(all_pages)[:max_pages]
    logger.info(f"Starting parallel download of {len(target_urls)} Sindhi pages...")

    saved_count = 0
    total_chars = 0
    with open(output_path, "a", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=8) as executor:
            future_to_url = {executor.submit(process_url, url): url for url in target_urls}
            for future in tqdm(as_completed(future_to_url), total=len(target_urls), desc="Crawling Sindhi Adabi"):
                res = future.result()
                if res:
                    out_f.write(res + "\n\n")
                    saved_count += 1
                    total_chars += len(res)

    logger.info(f"Crawled {saved_count} pages ({total_chars:,} chars) -> {output_path}")

if __name__ == "__main__":
    main(max_pages=1500)
