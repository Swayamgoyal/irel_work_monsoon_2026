"""
Streaming parser for Punjabi Wikipedia Meta-Current XML Dump (Complete encyclopedia + regional history)
"""

import os
import sys
import re
import bz2
import logging
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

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
    text = re.sub(r'\[\[Category:[^\]]+\]\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[\[ਸ਼੍ਰੇਣੀ:[^\]]+\]\]', '', text)
    text = re.sub(r'\[https?://[^\s\]]+\s*([^\]]*)\]', r'\1', text)
    
    lines = []
    for line in text.split("\n"):
        line = line.strip()
        if len(line) > 20 and not line.startswith("*") and not line.startswith("#"):
            lines.append(line)
    return "\n".join(lines)

def extract_meta_dump(bz2_path, output_txt):
    if not os.path.exists(bz2_path):
        logger.warning(f"File {bz2_path} does not exist.")
        return

    logger.info(f"Extracting full meta-current encyclopedia from {bz2_path} ({os.path.getsize(bz2_path)/(1024*1024):.2f} MB)...")
    articles_count = 0
    total_chars = 0
    
    with open(output_txt, "w", encoding="utf-8") as out_f:
        with bz2.open(bz2_path, "rt", encoding="utf-8", errors="ignore") as xml_f:
            page_text = []
            in_text = False
            for line in tqdm(xml_f, desc="Parsing pawiki-meta"):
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

    logger.info(f"Extracted {articles_count:,} encyclopedia pages ({total_chars:,} chars) -> {output_txt}")

def main():
    bz2_path = "punjabi/data/raw/manual/pawiki_meta.xml.bz2"
    output_txt = "punjabi/data/raw/manual/wikimedia_meta_current_full.txt"
    extract_meta_dump(bz2_path, output_txt)

if __name__ == "__main__":
    main()
