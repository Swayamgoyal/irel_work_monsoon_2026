"""
Multi-threaded scraper to add ~35M+ manual tokens for Sindhi:
1. Crawls Sindh Express Part 2 (posts from pages 50 to 500).
2. Crawls Sindh Salamat Literature Part 2 (threads 1,000 to 30,000).
"""

import os
import sys
import re
import logging
import requests
from bs4 import BeautifulSoup
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import urllib3
urllib3.disable_warnings()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ResearchBot/1.0"}

def is_sindhi(text):
    return len(re.findall(r'[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]', text)) > 20

def fetch_sindh_express_page(page_num):
    url = f"https://sindhexpress.com.pk/wp-json/wp/v2/posts?per_page=100&page={page_num}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=15, verify=False)
        if r.status_code == 200:
            posts = r.json()
            articles = []
            for p in posts:
                content_html = p.get("content", {}).get("rendered", "")
                title_rendered = p.get("title", {}).get("rendered", "")
                soup = BeautifulSoup(content_html, "html.parser")
                text = soup.get_text(separator=" ").strip()
                full_text = f"{title_rendered}\n{text}".strip()
                if len(full_text) > 40 and is_sindhi(full_text):
                    articles.append(full_text)
            return page_num, articles
    except Exception:
        pass
    return page_num, []

def crawl_sindh_express_part2():
    output_txt = "sindhi/data/raw/manual/sindh_express_part2.txt"
    logger.info("Crawling Sindh Express Part 2 (pages 50 to 500)...")
    count = 0
    chars = 0
    with open(output_txt, "w", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=16) as executor:
            futures = {executor.submit(fetch_sindh_express_page, p): p for p in range(50, 450)}
            for future in tqdm(as_completed(futures), total=len(futures), desc="Scraping Sindh Express Pt2"):
                p_num, articles = future.result()
                for art in articles:
                    out_f.write(art + "\n\n")
                    count += 1
                    chars += len(art)
    logger.info(f"Finished Sindh Express Pt2: {count:,} articles ({chars:,} chars) -> {output_txt}")

def fetch_sindh_salamat_thread(thread_id):
    url = f"https://sindhsalamat.com/threads/{thread_id}/"
    try:
        r = requests.get(url, headers=HEADERS, timeout=12, verify=False)
        if r.status_code == 200:
            soup = BeautifulSoup(r.content, "html.parser")
            for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
                tag.decompose()
            text = soup.get_text(separator="\n").strip()
            lines = [l.strip() for l in text.split("\n") if len(l.strip()) > 30 and is_sindhi(l)]
            if lines:
                return thread_id, "\n".join(lines)
    except Exception:
        pass
    return thread_id, ""

def crawl_sindh_salamat_part2():
    output_txt = "sindhi/data/raw/manual/sindhsalamat_literature_part2.txt"
    # Sample threads 5,000 to 29,000
    target_ids = list(range(5000, 29000, 2))
    logger.info(f"Sampling {len(target_ids):,} threads from Sindh Salamat Part 2...")
    count = 0
    chars = 0
    with open(output_txt, "w", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=24) as executor:
            futures = {executor.submit(fetch_sindh_salamat_thread, tid): tid for tid in target_ids}
            for future in tqdm(as_completed(futures), total=len(target_ids), desc="Scraping Sindh Salamat Pt2"):
                tid, text = future.result()
                if text and len(text) > 80:
                    out_f.write(text + "\n\n")
                    count += 1
                    chars += len(text)
    logger.info(f"Finished Sindh Salamat Pt2: {count:,} threads ({chars:,} chars) -> {output_txt}")

def main():
    crawl_sindh_express_part2()
    crawl_sindh_salamat_part2()

if __name__ == "__main__":
    main()
