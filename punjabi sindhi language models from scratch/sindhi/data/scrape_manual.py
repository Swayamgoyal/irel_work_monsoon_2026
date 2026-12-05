"""
Sindhi (Model L) — Manual Data Collection (Web Scraping)
=========================================================
Scrapes text from Sindhi websites to meet the ≥20% manual data requirement.
This script collects text from:
  1. Sindhi Wikipedia (via MediaWiki API)
  2. Daily Kawish newspaper
  3. Awami Awaz newspaper
  4. Sindhi Adabi Board / Sindhi Language Authority

Usage:
    python scrape_manual.py --output_dir sindhi/data/raw/manual
    python scrape_manual.py --output_dir sindhi/data/raw/manual --source wikipedia
"""

import os
import sys
import json
import time
import argparse
import logging
import re
from datetime import datetime
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Setup logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# Polite delay between requests (seconds)
REQUEST_DELAY = 1.0
USER_AGENT = (
    "Mozilla/5.0 (compatible; LMA-Project-DataCollector/1.0; "
    "academic research; +https://github.com)"
)
HEADERS = {"User-Agent": USER_AGENT}


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """
    Basic text cleaning: remove excessive whitespace, HTML remnants, URLs.

    Args:
        text: Raw text string.

    Returns:
        Cleaned text string.
    """
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'https?://\S+', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def is_arabic_script(text: str, threshold: float = 0.3) -> bool:
    """
    Check if text contains enough Arabic-script characters (used by Sindhi).
    Covers the main Arabic block + supplement + extended-A.

    Args:
        text: Text to check.
        threshold: Minimum fraction of Arabic-script characters.

    Returns:
        True if text passes the Arabic-script threshold.
    """
    if not text:
        return False
    arabic_chars = sum(
        1 for c in text
        if ('\u0600' <= c <= '\u06FF')       # Arabic
        or ('\u0750' <= c <= '\u077F')        # Arabic Supplement
        or ('\u08A0' <= c <= '\u08FF')        # Arabic Extended-A
        or ('\uFB50' <= c <= '\uFDFF')        # Arabic Pres. Forms-A
        or ('\uFE70' <= c <= '\uFEFF')        # Arabic Pres. Forms-B
    )
    total_alpha = sum(1 for c in text if c.isalpha())
    if total_alpha == 0:
        return False
    return (arabic_chars / total_alpha) >= threshold


def save_texts(texts: list, output_path: str, source_name: str) -> dict:
    """
    Save collected texts to a file and return metadata.

    Args:
        texts: List of text strings.
        output_path: Output file path.
        source_name: Name of the source.

    Returns:
        Metadata dict.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    total_chars = 0
    doc_count = 0

    with open(output_path, "w", encoding="utf-8") as f:
        for text in texts:
            text = text.strip()
            if text and len(text) > 30 and is_arabic_script(text):
                f.write(text + "\n")
                total_chars += len(text)
                doc_count += 1

    logger.info(
        f"[{source_name}] Saved {doc_count:,} documents "
        f"({total_chars:,} chars) -> {output_path}"
    )
    return {
        "source": source_name,
        "documents": doc_count,
        "characters": total_chars,
        "file": output_path,
        "collection_method": "manual_scraping",
    }


# ---------------------------------------------------------------------------
# Source 1: Sindhi Wikipedia (MediaWiki API)
# ---------------------------------------------------------------------------

def scrape_wikipedia(output_dir: str, max_pages: int = 50000) -> dict:
    """
    Fetch Sindhi Wikipedia articles using the MediaWiki API.
    Counts as 'manual' because we fetch and process articles ourselves.

    Args:
        output_dir: Directory to save output.
        max_pages: Maximum number of pages to fetch.

    Returns:
        Metadata dict.
    """
    logger.info(f"Scraping Sindhi Wikipedia (max {max_pages} pages)...")
    output_path = os.path.join(output_dir, "wikipedia_manual.txt")

    api_url = "https://sd.wikipedia.org/w/api.php"
    texts = []
    apcontinue = ""
    pages_fetched = 0

    with tqdm(total=max_pages, desc="Wikipedia API") as pbar:
        while pages_fetched < max_pages:
            params = {
                "action": "query",
                "list": "allpages",
                "aplimit": 50,
                "format": "json",
            }
            if apcontinue:
                params["apcontinue"] = apcontinue

            try:
                resp = requests.get(api_url, params=params, headers=HEADERS, timeout=30)
                resp.raise_for_status()
                data = resp.json()
            except Exception as e:
                logger.warning(f"API error: {e}, retrying in 5s...")
                time.sleep(5)
                continue

            pages = data.get("query", {}).get("allpages", [])
            if not pages:
                break

            page_ids = "|".join(str(p["pageid"]) for p in pages)
            content_params = {
                "action": "query",
                "pageids": page_ids,
                "prop": "extracts",
                "explaintext": True,
                "format": "json",
            }

            try:
                resp2 = requests.get(
                    api_url, params=content_params, headers=HEADERS, timeout=30
                )
                resp2.raise_for_status()
                content_data = resp2.json()
            except Exception as e:
                logger.warning(f"Content fetch error: {e}")
                time.sleep(5)
                continue

            for pid, page_info in content_data.get("query", {}).get("pages", {}).items():
                extract = page_info.get("extract", "")
                if extract and len(extract.strip()) > 100:
                    cleaned = clean_text(extract)
                    if is_arabic_script(cleaned, threshold=0.3):
                        texts.append(cleaned)
                        pages_fetched += 1
                        pbar.update(1)

                if pages_fetched >= max_pages:
                    break

            if "continue" in data:
                apcontinue = data["continue"].get("apcontinue", "")
            else:
                break

            time.sleep(REQUEST_DELAY)

    return save_texts(texts, output_path, "wikipedia_api")


# ---------------------------------------------------------------------------
# Source 2: Generic news scraper (reused for multiple Sindhi newspapers)
# ---------------------------------------------------------------------------

def scrape_news_site(
    base_url: str,
    output_dir: str,
    source_name: str,
    sitemap_paths: list = None,
    max_pages: int = 10000,
) -> dict:
    """
    Generic news website scraper for Sindhi newspapers.

    Args:
        base_url: Base URL of the news website.
        output_dir: Directory to save output.
        source_name: Name for logging.
        sitemap_paths: List of sitemap URLs to try.
        max_pages: Maximum pages to scrape.

    Returns:
        Metadata dict.
    """
    logger.info(f"Scraping {source_name} ({base_url})...")
    output_path = os.path.join(output_dir, f"{source_name}.txt")

    article_urls = set()

    # Try sitemaps first
    if sitemap_paths:
        for sitemap_url in sitemap_paths:
            try:
                resp = requests.get(sitemap_url, headers=HEADERS, timeout=30)
                if resp.status_code == 200:
                    soup = BeautifulSoup(resp.content, "lxml")
                    for loc in soup.find_all("loc"):
                        url = loc.text.strip()
                        if url and url != base_url:
                            article_urls.add(url)
                    logger.info(f"Found {len(article_urls)} URLs from sitemap")
            except Exception as e:
                logger.warning(f"Sitemap error ({sitemap_url}): {e}")

    # Fallback: crawl homepage
    if not article_urls:
        logger.info("No sitemap found, crawling from homepage...")
        try:
            resp = requests.get(base_url, headers=HEADERS, timeout=30)
            soup = BeautifulSoup(resp.content, "html.parser")
            for a_tag in soup.find_all("a", href=True):
                href = a_tag["href"]
                full_url = urljoin(base_url, href)
                if base_url in full_url and full_url != base_url:
                    article_urls.add(full_url)
        except Exception as e:
            logger.warning(f"Homepage crawl error: {e}")

    logger.info(f"Found {len(article_urls)} potential article URLs")

    # Scrape articles
    texts = []
    for url in tqdm(
        list(article_urls)[:max_pages], desc=f"Scraping {source_name}"
    ):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            if resp.status_code != 200:
                continue

            soup = BeautifulSoup(resp.content, "html.parser")

            for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
                tag.decompose()

            article_body = (
                soup.find("article")
                or soup.find("div", class_=re.compile(r"article|content|entry|post|story"))
                or soup.find("main")
            )

            if article_body:
                text = article_body.get_text(separator=" ", strip=True)
            else:
                paragraphs = soup.find_all("p")
                text = " ".join(p.get_text(strip=True) for p in paragraphs)

            text = clean_text(text)
            if text and len(text) > 100 and is_arabic_script(text, threshold=0.3):
                texts.append(text)

        except Exception as e:
            logger.debug(f"Error scraping {url}: {e}")
            continue

        time.sleep(REQUEST_DELAY)

    return save_texts(texts, output_path, source_name)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """
    Main entry point. Runs manual data collection for Sindhi from
    Wikipedia and news websites.
    """
    parser = argparse.ArgumentParser(
        description="Manual data collection for Sindhi (web scraping)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="sindhi/data/raw/manual",
        help="Directory to save scraped text files",
    )
    parser.add_argument(
        "--source",
        type=str,
        choices=["all", "wikipedia", "kawish", "awami", "sindhi_adabi"],
        default="all",
        help="Which source to scrape (default: all)",
    )
    parser.add_argument(
        "--max_pages",
        type=int,
        default=50000,
        help="Max pages to scrape per source",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    results = []

    # Wikipedia
    if args.source in ("all", "wikipedia"):
        results.append(scrape_wikipedia(args.output_dir, args.max_pages))

    # Daily Kawish
    if args.source in ("all", "kawish"):
        results.append(scrape_news_site(
            base_url="https://www.kawish.com.pk",
            output_dir=args.output_dir,
            source_name="kawish",
            sitemap_paths=[
                "https://www.kawish.com.pk/sitemap.xml",
                "https://www.kawish.com.pk/sitemap_index.xml",
            ],
            max_pages=args.max_pages,
        ))

    # Awami Awaz
    if args.source in ("all", "awami"):
        results.append(scrape_news_site(
            base_url="https://awamiawaz.com",
            output_dir=args.output_dir,
            source_name="awami_awaz",
            sitemap_paths=[
                "https://awamiawaz.com/sitemap.xml",
                "https://awamiawaz.com/sitemap_index.xml",
            ],
            max_pages=args.max_pages,
        ))

    # Sindhi Adabi Board
    if args.source in ("all", "sindhi_adabi"):
        results.append(scrape_news_site(
            base_url="https://www.sindhiadabiboard.org",
            output_dir=args.output_dir,
            source_name="sindhi_adabi",
            sitemap_paths=[
                "https://www.sindhiadabiboard.org/sitemap.xml",
            ],
            max_pages=args.max_pages,
        ))

    # Save metadata
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "language": "sindhi",
        "script": "arabic",
        "collection_type": "manual",
        "sources": results,
        "total_documents": sum(r.get("documents", 0) for r in results),
        "total_characters": sum(r.get("characters", 0) for r in results),
    }

    metadata_path = os.path.join(args.output_dir, "manual_metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    logger.info(f"\n{'='*60}")
    logger.info(f"Manual Collection Summary — Sindhi (Model L)")
    logger.info(f"{'='*60}")
    for r in results:
        logger.info(f"  {r.get('source', 'unknown'):20s}: {r.get('documents', 0):>10,} docs")
    logger.info(f"  {'TOTAL':20s}: {metadata['total_documents']:>10,} docs")
    logger.info(f"  {'TOTAL CHARS':20s}: {metadata['total_characters']:>10,} chars")
    logger.info(f"Metadata saved to {metadata_path}")


if __name__ == "__main__":
    main()
