"""
Deep Multi-threaded Scraper for Sindh Salamat Literature & Discussions
Crawls continuous long-form essays, poetry collections, and history from sindhsalamat.com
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

def fetch_thread(thread_id):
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

def scrape_sindh_salamat():
    output_txt = "sindhi/data/raw/manual/sindhsalamat_literature_full.txt"
    os.makedirs(os.path.dirname(output_txt), exist_ok=True)
    
    # Scrape thread IDs from 30,000 to 55,000
    target_ids = list(range(30000, 55000, 2))  # sampling 12,500 thread IDs
    logger.info(f"Scraping {len(target_ids):,} threads from Sindh Salamat literature archive...")
    
    total_docs = 0
    total_chars = 0
    with open(output_txt, "w", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=24) as executor:
            future_to_id = {executor.submit(fetch_thread, tid): tid for tid in target_ids}
            for future in tqdm(as_completed(future_to_id), total=len(target_ids), desc="Scraping Sindh Salamat"):
                tid, text = future.result()
                if text and len(text) > 80:
                    out_f.write(text + "\n\n")
                    total_docs += 1
                    total_chars += len(text)
                    
    logger.info(f"Finished Sindh Salamat: {total_docs:,} threads ({total_chars:,} chars) -> {output_txt}")

def main():
    scrape_sindh_salamat()

if __name__ == "__main__":
    main()
