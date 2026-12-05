"""
Fast multi-threaded scraper for Sindhi News Portals (Awami Awaz and Pahenji Akhbar)
"""

import os
import sys
import logging
import requests
from bs4 import BeautifulSoup
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ResearchAcademicBot/1.0"}

def fetch_page(base_url, page_num):
    url = f"{base_url}/wp-json/wp/v2/posts?per_page=100&page={page_num}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=25, verify=False)
        if r.status_code == 200:
            posts = r.json()
            texts = []
            for p in posts:
                title = p.get("title", {}).get("rendered", "")
                content_html = p.get("content", {}).get("rendered", "")
                if content_html:
                    soup = BeautifulSoup(content_html, "html.parser")
                    body = soup.get_text(separator=" ").strip()
                    if len(body) > 30:
                        doc = f"{title}\n{body}" if title else body
                        texts.append(doc)
            return page_num, texts
    except Exception:
        pass
    return page_num, []

def scrape_portal(base_url, name, num_pages, output_txt):
    logger.info(f"Starting crawl for {name} ({num_pages} pages)...")
    total_docs = 0
    total_chars = 0
    with open(output_txt, "w", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=10) as executor:
            future_to_page = {executor.submit(fetch_page, base_url, p): p for p in range(1, num_pages + 1)}
            for future in tqdm(as_completed(future_to_page), total=num_pages, desc=f"Scraping {name}"):
                page_num, texts = future.result()
                if texts:
                    for t in texts:
                        out_f.write(t + "\n\n")
                        total_docs += 1
                        total_chars += len(t)
    logger.info(f"Finished {name}: {total_docs:,} articles ({total_chars:,} chars) -> {output_txt}")

def main():
    manual_dir = "sindhi/data/raw/manual"
    os.makedirs(manual_dir, exist_ok=True)
    
    # 1. Awami Awaz (600 pages = 60,000 articles)
    awami_out = os.path.join(manual_dir, "awamiawaz_news_full.txt")
    scrape_portal("https://awamiawaz.pk", "AwamiAwaz", 600, awami_out)
    
    # 2. Pahenji Akhbar (150 pages = 15,000 articles)
    pahenji_out = os.path.join(manual_dir, "pahenjiakhbar_news_full.txt")
    scrape_portal("https://pahenjiakhbar.com", "PahenjiAkhbar", 150, pahenji_out)

if __name__ == "__main__":
    main()
