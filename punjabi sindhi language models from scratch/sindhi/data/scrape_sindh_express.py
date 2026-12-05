"""
Scraper for Daily Sindh Express (28,000+ full news articles)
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

def fetch_page(page_num):
    url = f"https://sindhexpress.com.pk/wp-json/wp/v2/posts?per_page=100&page={page_num}"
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

def main(max_pages=280):
    output_txt = "sindhi/data/raw/manual/sindh_express_news_full.txt"
    os.makedirs(os.path.dirname(output_txt), exist_ok=True)
    logger.info(f"Starting crawl for Sindh Express ({max_pages} pages = ~28,000 articles)...")
    
    total_docs = 0
    total_chars = 0
    with open(output_txt, "w", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=10) as executor:
            future_to_page = {executor.submit(fetch_page, p): p for p in range(1, max_pages + 1)}
            for future in tqdm(as_completed(future_to_page), total=max_pages, desc="Scraping SindhExpress"):
                page_num, texts = future.result()
                if texts:
                    for t in texts:
                        out_f.write(t + "\n\n")
                        total_docs += 1
                        total_chars += len(t)
                        
    logger.info(f"Finished Sindh Express: {total_docs:,} articles ({total_chars:,} chars) -> {output_txt}")

if __name__ == "__main__":
    main(max_pages=280)
