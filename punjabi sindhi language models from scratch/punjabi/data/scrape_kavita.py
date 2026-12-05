"""
Scraper for Punjabi Kahani (punjabikahani.punjabi-kavita.com)
Crawls literary stories and saves them to punjabi/data/raw/manual/
"""

import os
import sys
import time
import logging
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

BASE_URL = "https://punjabikahani.punjabi-kavita.com/"

def get_soup(url):
    try:
        resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        if resp.status_code == 200:
            return BeautifulSoup(resp.content, "html.parser")
    except Exception as e:
        logger.warning(f"Failed to fetch {url}: {e}")
    return None

def extract_story_text(soup):
    if not soup:
        return ""
    for tag in ["script", "style", "header", "footer", "nav", "aside"]:
        for el in soup.find_all(tag):
            el.decompose()
    text = soup.get_text()
    clean_lines = []
    for line in text.split("\n"):
        line = line.strip()
        # Filter out UI boilerplate
        if len(line) > 35 and "punjabikahani" not in line.lower() and "copyright" not in line.lower():
            clean_lines.append(line)
    return "\n".join(clean_lines)

def main(max_stories=500):
    output_path = "punjabi/data/raw/manual/punjabi_kavita_stories.txt"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    logger.info("Fetching author/category list...")
    home_soup = get_soup(BASE_URL)
    if not home_soup:
        logger.error("Could not load homepage!")
        return

    # Find author links
    author_links = set()
    for a in home_soup.find_all("a"):
        href = a.get("href")
        if href and href.endswith(".php") and not href.startswith("http") and href not in ["pkcontactus.php"]:
            author_links.add(urljoin(BASE_URL, href))

    logger.info(f"Found {len(author_links)} author/category pages.")

    # Find individual story links
    story_links = set()
    for author_url in tqdm(list(author_links), desc="Finding stories"):
        author_soup = get_soup(author_url)
        if not author_soup:
            continue
        for a in author_soup.find_all("a"):
            href = a.get("href")
            if href and href.endswith(".php") and not href.startswith("http") and href not in ["pkcontactus.php"]:
                full_url = urljoin(BASE_URL, href)
                if full_url not in author_links:
                    story_links.add(full_url)
        if len(story_links) >= max_stories * 2:
            break

    logger.info(f"Found {len(story_links)} individual story URLs.")

    # Scrape story contents
    saved_docs = 0
    total_chars = 0

    with open(output_path, "a", encoding="utf-8") as f:
        for story_url in tqdm(list(story_links)[:max_stories], desc="Scraping stories"):
            soup = get_soup(story_url)
            story_text = extract_story_text(soup)
            if len(story_text) > 200:
                f.write(story_text + "\n\n")
                saved_docs += 1
                total_chars += len(story_text)
            time.sleep(0.1)

    logger.info(f"Saved {saved_docs} stories ({total_chars:,} chars) -> {output_path}")

if __name__ == "__main__":
    main(max_stories=300)
