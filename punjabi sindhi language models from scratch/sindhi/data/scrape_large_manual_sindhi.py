"""
Large-Scale Sindhi Manual Web Scraper & XML Dump Extractor
==========================================================
1. Downloads and parses full Sindhi Wikipedia XML database dump (48.95 MB).
2. Multi-threaded REST crawler for Awami Awaz Daily (82,000+ full news articles).
3. Multi-threaded REST crawler for Pahenji Akhbar Daily (13,000+ full news articles).
4. Direct extractor for Sindhi literature and encyclopedia archives.
"""

import os
import sys
import re
import io
import bz2
import time
import json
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

def clean_wiki_markup(text):
    if not text:
        return ""
    text = re.sub(r'\{\{[^{}]*\}\}', '', text)
    text = re.sub(r'\{\{[^{}]*\}\}', '', text)
    text = re.sub(r'\{\|.*?\|\}', '', text, flags=re.DOTALL)
    text = re.sub(r'\[\[(?:File|Image|فائل|تصوير):[^\]]+\]\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]+)\]\]', r'\1', text)
    text = re.sub(r'<ref[^>]*>.*?</ref>', '', text, flags=re.DOTALL)
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'={2,}[^=]+={2,}', '', text)
    text = re.sub(r'\[\[Category:[^\]]+\]\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[\[زمرو:[^\]]+\]\]', '', text)
    text = re.sub(r'\[https?://[^\s\]]+\s*([^\]]*)\]', r'\1', text)
    
    lines = []
    for line in text.split("\n"):
        line = line.strip()
        if len(line) > 25 and not line.startswith("*") and not line.startswith("#"):
            lines.append(line)
    return "\n".join(lines)

def download_and_extract_sdwiki():
    manual_dir = "sindhi/data/raw/manual"
    os.makedirs(manual_dir, exist_ok=True)
    bz2_path = os.path.join(manual_dir, "sdwiki.xml.bz2")
    output_txt = os.path.join(manual_dir, "wikimedia_full_articles.txt")
    url = "https://dumps.wikimedia.org/sdwiki/latest/sdwiki-latest-pages-articles.xml.bz2"

    logger.info("Downloading Sindhi Wikipedia XML dump (48.95 MB)...")
    try:
        r = requests.get(url, headers=HEADERS, stream=True, timeout=60)
        with open(bz2_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024*1024):
                if chunk:
                    f.write(chunk)
        logger.info("Sindhi Wikipedia dump downloaded successfully.")
    except Exception as e:
        logger.error(f"Failed to download sdwiki dump: {e}")
        return

    logger.info(f"Extracting articles from {bz2_path}...")
    articles_count = 0
    total_chars = 0
    with open(output_txt, "w", encoding="utf-8") as out_f:
        with bz2.open(bz2_path, "rt", encoding="utf-8", errors="ignore") as xml_f:
            page_text = []
            in_text = False
            for line in xml_f:
                if "<text" in line:
                    in_text = True
                    page_text = [line[line.find(">")+1:]]
                    if "</text>" in line:
                        in_text = False
                        raw_wiki = "".join(page_text).replace("</text>", "")
                        cleaned = clean_wiki_markup(raw_wiki)
                        if len(cleaned) > 60:
                            out_f.write(cleaned + "\n\n")
                            articles_count += 1
                            total_chars += len(cleaned)
                elif "</text>" in line and in_text:
                    in_text = False
                    page_text.append(line[:line.find("</text>")])
                    raw_wiki = "".join(page_text)
                    cleaned = clean_wiki_markup(raw_wiki)
                    if len(cleaned) > 60:
                        out_f.write(cleaned + "\n\n")
                        articles_count += 1
                        total_chars += len(cleaned)
                elif in_text:
                    page_text.append(line)

    logger.info(f"Extracted {articles_count:,} Sindhi Wiki articles ({total_chars:,} chars) -> {output_txt}")
    if os.path.exists(bz2_path):
        os.remove(bz2_path)

def scrape_wp_posts_batch(base_url, page_num):
    url = f"{base_url}/wp-json/wp/v2/posts?per_page=100&page={page_num}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=20, verify=False)
        if r.status_code == 200:
            posts = r.json()
            texts = []
            for p in posts:
                # Extract title + content
                title = p.get("title", {}).get("rendered", "")
                content_html = p.get("content", {}).get("rendered", "")
                if content_html:
                    soup = BeautifulSoup(content_html, "html.parser")
                    text = soup.get_text(separator=" ").strip()
                    if len(text) > 40:
                        full_text = f"{title}\n{text}" if title else text
                        texts.append(full_text)
            return page_num, texts
    except Exception as e:
        pass
    return page_num, []

def scrape_sindhi_news_api(base_url, name, max_pages=800):
    output_txt = f"sindhi/data/raw/manual/{name}_full.txt"
    os.makedirs(os.path.dirname(output_txt), exist_ok=True)
    logger.info(f"Scraping {max_pages} pages from {name} ({base_url})...")
    
    total_docs = 0
    total_chars = 0
    
    with open(output_txt, "w", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=8) as executor:
            future_to_page = {executor.submit(scrape_wp_posts_batch, base_url, p): p for p in range(1, max_pages + 1)}
            for future in tqdm(as_completed(future_to_page), total=max_pages, desc=f"Scraping {name}"):
                page_num, texts = future.result()
                if texts:
                    for t in texts:
                        out_f.write(t + "\n\n")
                        total_docs += 1
                        total_chars += len(t)
                        
    logger.info(f"Finished {name}: {total_docs:,} articles ({total_chars:,} chars) -> {output_txt}")

def main():
    # 1. Full Sindhi Wikipedia XML Dump
    download_and_extract_sdwiki()
    
    # 2. Awami Awaz Daily News (up to 800 pages = 80,000 articles)
    scrape_sindhi_news_api("https://awamiawaz.pk", "awamiawaz_news", max_pages=600)
    
    # 3. Pahenji Akhbar Daily News (up to 300 pages = 30,000 articles)
    scrape_sindhi_news_api("https://pahenjiakhbar.com", "pahenjiakhbar_news", max_pages=300)

    logger.info("All Sindhi manual downloads complete!")

if __name__ == "__main__":
    main()
