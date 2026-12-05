"""
Punjabi (Model H) — Manual Data Collection (Web Scraping)
===========================================================
Scrapes text from Punjabi websites to meet the ≥20% manual data requirement.
This script collects text from:
  1. Punjabi Wikipedia (via MediaWiki API)
  2. Ajit Daily newspaper
  3. Jagbani / Punjab Kesari
  4. Punjabi Tribune

Usage:
    python scrape_manual.py --output_dir punjabi/data/raw/manual
    python scrape_manual.py --output_dir punjabi/data/raw/manual --source wikipedia
    python scrape_manual.py --output_dir punjabi/data/raw/manual --source ajit --max_pages 1000
"""

import os
import sys
import json
import time
import argparse
import logging
import re
from datetime import datetime
from urllib.parse import urljoin, quote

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
    Basic text cleaning: remove excessive whitespace, normalize line breaks,
    strip HTML remnants.

    Args:
        text: Raw text string.

    Returns:
        Cleaned text string.
    """
    # Remove HTML tags if any remain
    text = re.sub(r'<[^>]+>', ' ', text)
    # Remove URLs
    text = re.sub(r'https?://\S+', '', text)
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def is_gurmukhi(text: str, threshold: float = 0.3) -> bool:
    """
    Check if text contains enough Gurmukhi script characters.

    Args:
        text: Text to check.
        threshold: Minimum fraction of Gurmukhi characters required.

    Returns:
        True if text passes the Gurmukhi threshold.
    """
    if not text:
        return False
    gurmukhi_chars = sum(1 for c in text if '\u0A00' <= c <= '\u0A7F')
    total_alpha = sum(1 for c in text if c.isalpha())
    if total_alpha == 0:
        return False
    return (gurmukhi_chars / total_alpha) >= threshold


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
            if text and len(text) > 30 and is_gurmukhi(text):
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
# Source 1: Punjabi Wikipedia (MediaWiki API)
# ---------------------------------------------------------------------------

def scrape_wikipedia(output_dir: str, max_pages: int = 50000) -> dict:
    """
    Fetch Punjabi Wikipedia articles using the MediaWiki API.
    This counts as 'manual' because we are fetching and processing
    the articles ourselves via the API, not using a pre-packaged dataset.

    Args:
        output_dir: Directory to save output.
        max_pages: Maximum number of pages to fetch.

    Returns:
        Metadata dict.
    """
    logger.info(f"Scraping Punjabi Wikipedia (max {max_pages} pages)...")
    output_path = os.path.join(output_dir, "wikipedia_manual.txt")

    api_url = "https://pa.wikipedia.org/w/api.php"
    texts = []
    apcontinue = ""
    pages_fetched = 0

    with tqdm(total=max_pages, desc="Wikipedia API") as pbar:
        while pages_fetched < max_pages:
            # Get list of all pages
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

            # Fetch content for these pages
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
                    if is_gurmukhi(cleaned, threshold=0.3):
                        texts.append(cleaned)
                        pages_fetched += 1
                        pbar.update(1)

                if pages_fetched >= max_pages:
                    break

            # Pagination
            if "continue" in data:
                apcontinue = data["continue"].get("apcontinue", "")
            else:
                break

            time.sleep(REQUEST_DELAY)

    return save_texts(texts, output_path, "wikipedia_api")


# ---------------------------------------------------------------------------
# Source 2: News Website Scraper (generic)
# ---------------------------------------------------------------------------

def scrape_news_site(
    base_url: str,
    output_dir: str,
    source_name: str,
    sitemap_paths: list = None,
    max_pages: int = 10000,
) -> dict:
    """
    Generic news website scraper. Discovers article URLs from sitemaps
    or category pages and extracts article text.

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

    # Try to find article URLs from sitemap
    article_urls = set()

    if sitemap_paths:
        for sitemap_url in sitemap_paths:
            try:
                resp = requests.get(sitemap_url, headers=HEADERS, timeout=30)
                if resp.status_code == 200:
                    soup = BeautifulSoup(resp.content, "lxml")
                    # XML sitemap
                    for loc in soup.find_all("loc"):
                        url = loc.text.strip()
                        if url and url != base_url:
                            article_urls.add(url)
                    logger.info(f"Found {len(article_urls)} URLs from sitemap")
            except Exception as e:
                logger.warning(f"Sitemap error ({sitemap_url}): {e}")

    # If no sitemap URLs found, try crawling from the homepage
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

            # Remove script, style, nav elements
            for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
                tag.decompose()

            # Extract text from article body
            # Try common article selectors
            article_body = (
                soup.find("article")
                or soup.find("div", class_=re.compile(r"article|content|entry|post|story"))
                or soup.find("main")
            )

            if article_body:
                text = article_body.get_text(separator=" ", strip=True)
            else:
                # Fallback: get all paragraph text
                paragraphs = soup.find_all("p")
                text = " ".join(p.get_text(strip=True) for p in paragraphs)

            text = clean_text(text)
            if text and len(text) > 100 and is_gurmukhi(text, threshold=0.3):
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
    Main entry point. Runs manual data collection for Punjabi from
    Wikipedia and news websites.
    """
    parser = argparse.ArgumentParser(
        description="Manual data collection for Punjabi (web scraping)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="punjabi/data/raw/manual",
        help="Directory to save scraped text files",
    )
    parser.add_argument(
        "--source",
        type=str,
        choices=["all", "wikipedia", "ajit", "jagbani", "tribune"],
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

    # Ajit Daily
    if args.source in ("all", "ajit"):
        results.append(scrape_news_site(
            base_url="https://www.ajitjalandhar.com",
            output_dir=args.output_dir,
            source_name="ajit_daily",
            sitemap_paths=[
                "https://www.ajitjalandhar.com/sitemap.xml",
                "https://www.ajitjalandhar.com/sitemap_index.xml",
            ],
            max_pages=args.max_pages,
        ))

    # Jagbani
    if args.source in ("all", "jagbani"):
        results.append(scrape_news_site(
            base_url="https://jagbani.punjabkesari.in",
            output_dir=args.output_dir,
            source_name="jagbani",
            sitemap_paths=[
                "https://jagbani.punjabkesari.in/sitemap.xml",
                "https://jagbani.punjabkesari.in/sitemap_index.xml",
            ],
            max_pages=args.max_pages,
        ))

    # Punjabi Tribune
    if args.source in ("all", "tribune"):
        results.append(scrape_news_site(
            base_url="https://www.punjabitribuneonline.com",
            output_dir=args.output_dir,
            source_name="punjabi_tribune",
            sitemap_paths=[
                "https://www.punjabitribuneonline.com/sitemap.xml",
                "https://www.punjabitribuneonline.com/sitemap_index.xml",
            ],
            max_pages=args.max_pages,
        ))

    # Save metadata
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "language": "punjabi",
        "script": "gurmukhi",
        "collection_type": "manual",
        "sources": results,
        "total_documents": sum(r.get("documents", 0) for r in results),
        "total_characters": sum(r.get("characters", 0) for r in results),
    }

    metadata_path = os.path.join(args.output_dir, "manual_metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    logger.info(f"\n{'='*60}")
    logger.info(f"Manual Collection Summary — Punjabi (Model H)")
    logger.info(f"{'='*60}")
    for r in results:
        logger.info(f"  {r.get('source', 'unknown'):20s}: {r.get('documents', 0):>10,} docs")
    logger.info(f"  {'TOTAL':20s}: {metadata['total_documents']:>10,} docs")
    logger.info(f"  {'TOTAL CHARS':20s}: {metadata['total_characters']:>10,} chars")
    logger.info(f"Metadata saved to {metadata_path}")


if __name__ == "__main__":
    main()
