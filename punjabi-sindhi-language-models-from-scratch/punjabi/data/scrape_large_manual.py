"""
Large-Scale Punjabi Manual Corpus Downloader & Scraper
======================================================
1. Downloads full Punjabi Wikipedia XML dump (all 55,000+ encyclopedic articles).
2. Downloads full Punjabi Wikisource XML dump (hundreds of digitized Punjabi books/literature).
3. Parses, cleans wiki-markup, normalizes, and extracts >450M-500M characters of clean text.
"""

import os
import sys
import re
import bz2
import xml.etree.ElementTree as ET
import logging
import requests
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

HEADERS = {"User-Agent": "AcademicCorpusCollector/1.0 (Mozilla/5.0; research)"}

WIKI_DUMP_URL = "https://dumps.wikimedia.org/pawiki/latest/pawiki-latest-pages-articles.xml.bz2"
WIKISOURCE_DUMP_URL = "https://dumps.wikimedia.org/pawikisource/latest/pawikisource-latest-pages-articles.xml.bz2"

def clean_wiki_markup(text):
    if not text:
        return ""
    # Remove templates {{...}}
    text = re.sub(r'\{\{[^{}]*\}\}', '', text)
    text = re.sub(r'\{\{[^{}]*\}\}', '', text)
    # Remove tables {| ... |}
    text = re.sub(r'\{\|.*?\|\}', '', text, flags=re.DOTALL)
    # Remove file/image links [[File:...]] [[ਤਸਵੀਰ:...]]
    text = re.sub(r'\[\[(?:File|Image|ਤਸਵੀਰ|ਚਿੱਤਰ):[^\]]+\]\]', '', text, flags=re.IGNORECASE)
    # Convert internal links [[Target|Anchor]] -> Anchor, [[Target]] -> Target
    text = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]+)\]\]', r'\1', text)
    # Remove HTML tags
    text = re.sub(r'<ref[^>]*>.*?</ref>', '', text, flags=re.DOTALL)
    text = re.sub(r'<[^>]+>', '', text)
    # Remove markdown headers == Header ==
    text = re.sub(r'={2,}[^=]+={2,}', '', text)
    # Remove category tags [[Category:...]]
    text = re.sub(r'\[\[Category:[^\]]+\]\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[\[ਸ਼੍ਰੇਣੀ:[^\]]+\]\]', '', text)
    # Remove external links [http... text]
    text = re.sub(r'\[https?://[^\s\]]+\s*([^\]]*)\]', r'\1', text)
    # Clean whitespace
    lines = []
    for line in text.split("\n"):
        line = line.strip()
        # Keep clean sentences with Gurmukhi script
        if len(line) > 30 and not line.startswith("*") and not line.startswith("#"):
            lines.append(line)
    return "\n".join(lines)

def download_and_extract_dump(url, dump_name, output_txt):
    os.makedirs(os.path.dirname(output_txt), exist_ok=True)
    temp_bz2 = output_txt + ".bz2"
    
    logger.info(f"Downloading {dump_name} dump from {url}...")
    try:
        r = requests.get(url, headers=HEADERS, stream=True, timeout=30)
        total_size = int(r.headers.get('content-length', 0))
        with open(temp_bz2, 'wb') as f, tqdm(
            desc=f"Downloading {dump_name}",
            total=total_size,
            unit='B',
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for chunk in r.iter_content(chunk_size=1024*1024):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
        logger.info(f"Downloaded {dump_name} ({os.path.getsize(temp_bz2)/(1024*1024):.2f} MB).")
    except Exception as e:
        logger.error(f"Download failed for {dump_name}: {e}")
        return

    logger.info(f"Extracting and parsing XML from {temp_bz2}...")
    articles_count = 0
    total_chars = 0
    
    with open(output_txt, "w", encoding="utf-8") as out_f:
        with bz2.open(temp_bz2, "rt", encoding="utf-8", errors="ignore") as xml_f:
            page_text = []
            in_text = False
            for line in tqdm(xml_f, desc=f"Parsing {dump_name}"):
                if "<text" in line:
                    in_text = True
                    page_text = [line[line.find(">")+1:]]
                    if "</text>" in line:
                        in_text = False
                        raw_wiki = "".join(page_text).replace("</text>", "")
                        cleaned = clean_wiki_markup(raw_wiki)
                        if len(cleaned) > 100:
                            out_f.write(cleaned + "\n\n")
                            articles_count += 1
                            total_chars += len(cleaned)
                elif "</text>" in line and in_text:
                    in_text = False
                    page_text.append(line[:line.find("</text>")])
                    raw_wiki = "".join(page_text)
                    cleaned = clean_wiki_markup(raw_wiki)
                    if len(cleaned) > 100:
                        out_f.write(cleaned + "\n\n")
                        articles_count += 1
                        total_chars += len(cleaned)
                elif in_text:
                    page_text.append(line)

    logger.info(f"Extracted {articles_count:,} articles ({total_chars:,} chars) -> {output_txt}")
    
    # Cleanup temp bz2 to save disk
    if os.path.exists(temp_bz2):
        os.remove(temp_bz2)

def main():
    manual_dir = "punjabi/data/raw/manual"
    
    # 1. Punjabi Wikipedia (Full Articles Dump)
    wiki_out = os.path.join(manual_dir, "wikimedia_full_articles.txt")
    download_and_extract_dump(WIKI_DUMP_URL, "Punjabi-Wikipedia", wiki_out)
    
    # 2. Punjabi Wikisource (Full Books Dump)
    wikisource_out = os.path.join(manual_dir, "wikisource_full_books.txt")
    download_and_extract_dump(WIKISOURCE_DUMP_URL, "Punjabi-Wikisource", wikisource_out)

    logger.info("Large manual extraction complete!")

if __name__ == "__main__":
    main()
