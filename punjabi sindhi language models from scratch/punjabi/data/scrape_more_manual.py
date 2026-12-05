"""
Multi-threaded scraper to add ~35M+ manual tokens for Punjabi:
1. Downloads and extracts full Wikisource literature database (33.35 MB bzip2 XML).
2. Crawls deep regional news & editorial archive from Ajit Daily (ftp.ajitjalandhar.com).
"""

import os
import sys
import re
import bz2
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

def is_gurmukhi(text):
    return len(re.findall(r'[\u0A00-\u0A7F]', text)) > 20

def clean_wiki_markup(text):
    if not text:
        return ""
    text = re.sub(r'\{\{[^{}]*\}\}', '', text)
    text = re.sub(r'\{\{[^{}]*\}\}', '', text)
    text = re.sub(r'\{\|.*?\|\}', '', text, flags=re.DOTALL)
    text = re.sub(r'\[\[(?:File|Image|ਤਸਵੀਰ|ਚਿੱਤਰ):[^\]]+\]\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]+)\]\]', r'\1', text)
    text = re.sub(r'<ref[^>]*>.*?</ref>', '', text, flags=re.DOTALL)
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'={2,}[^=]+={2,}', '', text)
    text = re.sub(r'\[https?://[^\s\]]+\s*([^\]]*)\]', r'\1', text)
    
    lines = []
    for line in text.split("\n"):
        line = line.strip()
        if len(line) > 20 and not line.startswith("*") and not line.startswith("#"):
            lines.append(line)
    return "\n".join(lines)

def download_and_extract_wikisource():
    bz2_path = "punjabi/data/raw/manual/pawikisource_full.xml.bz2"
    output_txt = "punjabi/data/raw/manual/wikisource_extra_books.txt"
    url = "https://dumps.wikimedia.org/pawikisource/latest/pawikisource-latest-pages-articles.xml.bz2"
    
    logger.info(f"Downloading {url}...")
    r = requests.get(url, headers=HEADERS, stream=True, timeout=30)
    with open(bz2_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024*1024):
            if chunk:
                f.write(chunk)
                
    logger.info(f"Extracting Wikisource books from {bz2_path}...")
    count = 0
    chars = 0
    with open(output_txt, "w", encoding="utf-8") as out_f:
        with bz2.open(bz2_path, "rt", encoding="utf-8", errors="ignore") as xml_f:
            page_text = []
            in_text = False
            for line in tqdm(xml_f, desc="Parsing pawikisource"):
                if "<text" in line:
                    in_text = True
                    page_text = [line[line.find(">")+1:]]
                    if "</text>" in line:
                        in_text = False
                        cleaned = clean_wiki_markup("".join(page_text).replace("</text>", ""))
                        if len(cleaned) > 50:
                            out_f.write(cleaned + "\n\n")
                            count += 1
                            chars += len(cleaned)
                elif "</text>" in line and in_text:
                    in_text = False
                    page_text.append(line[:line.find("</text>")])
                    cleaned = clean_wiki_markup("".join(page_text))
                    if len(cleaned) > 50:
                        out_f.write(cleaned + "\n\n")
                        count += 1
                        chars += len(cleaned)
                elif in_text:
                    page_text.append(line)
                    
    logger.info(f"Extracted Wikisource: {count:,} books/docs ({chars:,} chars) -> {output_txt}")
    try:
        os.remove(bz2_path)
    except:
        pass

def fetch_ajit_article(news_id):
    url = f"https://ftp.ajitjalandhar.com/news/2026/{news_id}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=8)
        if r.status_code == 200:
            soup = BeautifulSoup(r.content, "html.parser")
            for tag in soup(["script", "style", "nav", "header", "footer"]):
                tag.decompose()
            text = soup.get_text(separator="\n").strip()
            lines = [l.strip() for l in text.split("\n") if len(l.strip()) > 30 and is_gurmukhi(l)]
            if lines:
                return news_id, "\n".join(lines)
    except Exception:
        pass
    return news_id, ""

def crawl_ajit_news():
    output_txt = "punjabi/data/raw/manual/ajit_news_archive_large.txt"
    # Target IDs across recent regional ranges
    target_ids = [f"{cat}/{nid}" for cat in [51, 75, 158, 160, 200, 250] for nid in range(5280000, 5296000, 2)]
    logger.info(f"Sampling {len(target_ids):,} news articles from Ajit Daily archive...")
    
    count = 0
    chars = 0
    with open(output_txt, "w", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=24) as executor:
            futures = {executor.submit(fetch_ajit_article, nid): nid for nid in target_ids}
            for future in tqdm(as_completed(futures), total=len(target_ids), desc="Scraping Ajit"):
                nid, text = future.result()
                if text and len(text) > 80:
                    out_f.write(text + "\n\n")
                    count += 1
                    chars += len(text)
    logger.info(f"Finished Ajit Archive: {count:,} articles ({chars:,} chars) -> {output_txt}")

def main():
    download_and_extract_wikisource()
    crawl_ajit_news()

if __name__ == "__main__":
    main()
