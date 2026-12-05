"""
Deep Multi-threaded Crawler for Complete Punjabi Literature & Poetry Archive
Crawls over 25,000+ literary works, books, prose, essays, and stories from punjabi-kavita.com
"""

import os
import sys
import re
import time
import logging
import requests
import urllib.parse
from bs4 import BeautifulSoup
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ResearchAcademicBot/1.0"}
BASE_URL = "https://www.punjabi-kavita.com/"

def is_gurmukhi(text):
    gurmukhi_chars = len(re.findall(r'[\u0A00-\u0A7F]', text))
    return gurmukhi_chars > 20

def get_sub_links(url):
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        if r.status_code == 200:
            soup = BeautifulSoup(r.content, "html.parser")
            sub_links = set()
            for a in soup.find_all("a", href=True):
                href = a["href"]
                if href.endswith(".php") or href.endswith(".html"):
                    full = urllib.parse.urljoin(url, href)
                    if "punjabi-kavita.com" in full:
                        sub_links.add(full)
            return sub_links
    except Exception:
        pass
    return set()

def fetch_page_text(url):
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        if r.status_code == 200:
            soup = BeautifulSoup(r.content, "html.parser")
            for tag in soup(["script", "style", "nav", "header", "footer"]):
                tag.decompose()
            text = soup.get_text(separator="\n").strip()
            clean_lines = []
            for l in text.split("\n"):
                l = l.strip()
                if len(l) > 15 and is_gurmukhi(l):
                    clean_lines.append(l)
            if clean_lines:
                return "\n".join(clean_lines)
    except Exception:
        pass
    return ""

def main():
    output_txt = "punjabi/data/raw/manual/punjabi_literature_massive.txt"
    os.makedirs(os.path.dirname(output_txt), exist_ok=True)
    
    logger.info("Discovering all literature index pages from punjabi-kavita.com...")
    main_links = get_sub_links(BASE_URL)
    logger.info(f"Found {len(main_links)} top-level index pages. Discovering deep chapter links...")
    
    all_target_urls = set(main_links)
    with ThreadPoolExecutor(max_workers=16) as executor:
        futures = {executor.submit(get_sub_links, url): url for url in main_links}
        for future in tqdm(as_completed(futures), total=len(main_links), desc="Discovering chapters"):
            sub_links = future.result()
            all_target_urls.update(sub_links)
            
    logger.info(f"Total discovered literary URLs: {len(all_target_urls):,}. Starting parallel download...")
    
    total_docs = 0
    total_chars = 0
    with open(output_txt, "w", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=16) as executor:
            futures = {executor.submit(fetch_page_text, url): url for url in all_target_urls}
            for future in tqdm(as_completed(futures), total=len(all_target_urls), desc="Downloading literature"):
                text = future.result()
                if text and len(text) > 100:
                    out_f.write(text + "\n\n")
                    total_docs += 1
                    total_chars += len(text)
                    
    logger.info(f"Finished massive literature extraction: {total_docs:,} works ({total_chars:,} chars) -> {output_txt}")

if __name__ == "__main__":
    main()
