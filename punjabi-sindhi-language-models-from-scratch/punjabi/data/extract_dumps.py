"""
High-speed streaming parser for Punjabi Wikimedia & Wikisource dumps.
Extracts and cleans full Punjabi text articles and digitized books.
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
    
    lines = []
    for line in text.split("\n"):
        line = line.strip()
        # Keep clean sentences with Gurmukhi script
        if len(line) > 25 and not line.startswith("*") and not line.startswith("#"):
            lines.append(line)
    return "\n".join(lines)

def extract_dump(bz2_path, output_txt, desc_name):
    if not os.path.exists(bz2_path):
        logger.warning(f"File {bz2_path} does not exist yet.")
        return

    logger.info(f"Extracting {desc_name} from {bz2_path} ({os.path.getsize(bz2_path)/(1024*1024):.2f} MB)...")
    articles_count = 0
    total_chars = 0
    
    with open(output_txt, "w", encoding="utf-8") as out_f:
        with bz2.open(bz2_path, "rt", encoding="utf-8", errors="ignore") as xml_f:
            page_text = []
            in_text = False
            for line in tqdm(xml_f, desc=f"Parsing {desc_name}"):
                if "<text" in line:
                    in_text = True
                    page_text = [line[line.find(">")+1:]]
                    if "</text>" in line:
                        in_text = False
                        raw_wiki = "".join(page_text).replace("</text>", "")
                        cleaned = clean_wiki_markup(raw_wiki)
                        if len(cleaned) > 80:
                            out_f.write(cleaned + "\n\n")
                            articles_count += 1
                            total_chars += len(cleaned)
                elif "</text>" in line and in_text:
                    in_text = False
                    page_text.append(line[:line.find("</text>")])
                    raw_wiki = "".join(page_text)
                    cleaned = clean_wiki_markup(raw_wiki)
                    if len(cleaned) > 80:
                        out_f.write(cleaned + "\n\n")
                        articles_count += 1
                        total_chars += len(cleaned)
                elif in_text:
                    page_text.append(line)

    logger.info(f"Extracted {articles_count:,} docs ({total_chars:,} chars) -> {output_txt}")

def main():
    manual_dir = "punjabi/data/raw/manual"
    
    wiki_bz2 = os.path.join(manual_dir, "pawiki.xml.bz2")
    wiki_out = os.path.join(manual_dir, "wikimedia_full_articles.txt")
    if os.path.exists(wiki_bz2) and os.path.getsize(wiki_bz2) > 80 * 1024 * 1024:
        extract_dump(wiki_bz2, wiki_out, "Punjabi-Wikipedia")
        
    wikisource_bz2 = os.path.join(manual_dir, "pawikisource.xml.bz2")
    wikisource_out = os.path.join(manual_dir, "wikisource_full_books.txt")
    if os.path.exists(wikisource_bz2) and os.path.getsize(wikisource_bz2) > 25 * 1024 * 1024:
        extract_dump(wikisource_bz2, wikisource_out, "Punjabi-Wikisource")

if __name__ == "__main__":
    main()
