"""
Deep Multi-threaded Scraper for Long-Form Punjabi Stories, Novels, and Textbook Commentaries
1. Crawls all 1,430 chapters of Guru Granth Darpan (Prof. Sahib Singh's multi-volume prose commentary).
2. Crawls all full novels, short stories, folk tales, and children's stories from punjabikahani.punjabi-kavita.com.
"""

import os
import sys
import re
import urllib.parse
import logging
import requests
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

def is_gurmukhi(text):
    gurmukhi_chars = len(re.findall(r'[\u0A00-\u0A7F]', text))
    return gurmukhi_chars > 20

def fetch_darpan_page(page_num):
    url = f"http://gurugranthdarpan.net/{page_num:04d}.html"
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        if r.status_code == 200:
            soup = BeautifulSoup(r.content, "html.parser")
            for tag in soup(["script", "style", "nav", "header", "footer"]):
                tag.decompose()
            text = soup.get_text(separator="\n").strip()
            lines = [l.strip() for l in text.split("\n") if len(l.strip()) > 20 and is_gurmukhi(l)]
            if lines:
                return page_num, "\n".join(lines)
    except Exception:
        pass
    return page_num, ""

def scrape_darpan_commentary():
    output_txt = "punjabi/data/raw/manual/punjabi_darpan_prose_books.txt"
    os.makedirs(os.path.dirname(output_txt), exist_ok=True)
    logger.info("Scraping all 1,430 chapters of Guru Granth Darpan (Prof. Sahib Singh prose commentary)...")
    
    total_docs = 0
    total_chars = 0
    with open(output_txt, "w", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=16) as executor:
            future_to_page = {executor.submit(fetch_darpan_page, p): p for p in range(1, 1431)}
            for future in tqdm(as_completed(future_to_page), total=1430, desc="Scraping Darpan prose"):
                p_num, text = future.result()
                if text:
                    out_f.write(text + "\n\n")
                    total_docs += 1
                    total_chars += len(text)
    logger.info(f"Finished Darpan: {total_docs:,} chapters ({total_chars:,} chars) -> {output_txt}")

def fetch_kahani_page(url):
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        if r.status_code == 200:
            soup = BeautifulSoup(r.content, "html.parser")
            sub_links = set()
            for a in soup.find_all("a", href=True):
                href = a["href"]
                if href.endswith(".php") or href.endswith(".html"):
                    full = urllib.parse.urljoin(url, href)
                    if "punjabikahani.punjabi-kavita.com" in full:
                        sub_links.add(full)
            for tag in soup(["script", "style", "nav", "header", "footer"]):
                tag.decompose()
            text = soup.get_text(separator="\n").strip()
            lines = [l.strip() for l in text.split("\n") if len(l.strip()) > 20 and is_gurmukhi(l)]
            page_text = "\n".join(lines) if lines else ""
            return url, sub_links, page_text
    except Exception:
        pass
    return url, set(), ""

def scrape_punjabi_stories_and_novels():
    output_txt = "punjabi/data/raw/manual/punjabi_novels_and_stories_full.txt"
    os.makedirs(os.path.dirname(output_txt), exist_ok=True)
    base_url = "http://punjabikahani.punjabi-kavita.com/"
    
    logger.info("Discovering all novel & story collections from punjabikahani.punjabi-kavita.com...")
    _, initial_links, _ = fetch_kahani_page(base_url)
    all_story_urls = set(initial_links)
    
    with ThreadPoolExecutor(max_workers=16) as executor:
        futures = {executor.submit(fetch_kahani_page, url): url for url in initial_links}
        for future in tqdm(as_completed(futures), total=len(initial_links), desc="Discovering stories"):
            _, sub_links, _ = future.result()
            all_story_urls.update(sub_links)
            
    logger.info(f"Total discovered story URLs: {len(all_story_urls):,}. Downloading full stories...")
    
    total_docs = 0
    total_chars = 0
    with open(output_txt, "w", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=16) as executor:
            futures = {executor.submit(fetch_kahani_page, url): url for url in all_story_urls}
            for future in tqdm(as_completed(futures), total=len(all_story_urls), desc="Downloading stories & novels"):
                _, _, text = future.result()
                if text and len(text) > 100:
                    out_f.write(text + "\n\n")
                    total_docs += 1
                    total_chars += len(text)
    logger.info(f"Finished Stories: {total_docs:,} stories ({total_chars:,} chars) -> {output_txt}")

def main():
    # 1. Guru Granth Darpan Prose Textbook Commentary (1,430 chapters)
    scrape_darpan_commentary()
    
    # 2. Punjabi Novels, Short Stories, Folk Tales, Children Literature
    scrape_punjabi_stories_and_novels()

if __name__ == "__main__":
    main()
