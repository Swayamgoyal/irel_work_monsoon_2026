"""
Sindhi (Model L) — AI4Bharat Sangraha Dataset Downloader
===========================================================
Downloads the verified Sindhi (snd) parquet shards from AI4Bharat Sangraha:
  - verified/snd/data-0.parquet (897.28 MB)
  - verified/snd/data-1.parquet (448.63 MB)

Total: ~1.35 GB compressed Parquet -> ~3.5 GB raw text (~800M+ tokens)
Extracted text is saved to sindhi/data/raw/downloaded/sindhi_sangraha.txt

Usage:
    python sindhi/data/download_sangraha_sindhi.py
"""

import os
import sys
import json
import logging
import time
import requests
import pandas as pd
from datetime import datetime

# ---------------------------------------------------------------------------
# Setup logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

PARQUET_URLS = [
    ("https://huggingface.co/datasets/ai4bharat/sangraha/resolve/main/verified/snd/data-0.parquet", "data-0.parquet"),
    ("https://huggingface.co/datasets/ai4bharat/sangraha/resolve/main/verified/snd/data-1.parquet", "data-1.parquet"),
]

OUTPUT_DIR = "sindhi/data/raw/downloaded"


def download_file(url: str, output_path: str, description: str, max_retries: int = 15):
    """Download a file with HTTP Range resume support and auto-retry."""
    logger.info(f"Downloading {description} from {url}...")
    
    for attempt in range(1, max_retries + 1):
        downloaded = 0
        mode = "wb"
        if os.path.exists(output_path):
            downloaded = os.path.getsize(output_path)
            mode = "ab"

        headers = {"User-Agent": "Mozilla/5.0"}
        if downloaded > 0:
            headers["Range"] = f"bytes={downloaded}-"

        try:
            with requests.get(url, headers=headers, stream=True, timeout=60) as r:
                if r.status_code == 416:
                    logger.info(f"{description} already fully downloaded ({downloaded / (1024*1024):.1f} MB).")
                    return
                r.raise_for_status()

                content_range = r.headers.get("Content-Range")
                if content_range:
                    total_size = int(content_range.split("/")[-1])
                else:
                    total_size = int(r.headers.get("Content-Length", 0)) + downloaded

                if downloaded >= total_size and total_size > 0:
                    logger.info(f"{description} already fully downloaded ({downloaded / (1024*1024):.1f} MB).")
                    return

                with open(output_path, mode) as out_file:
                    for chunk in r.iter_content(chunk_size=2 * 1024 * 1024):
                        if chunk:
                            out_file.write(chunk)
                            downloaded += len(chunk)
                            if total_size > 0:
                                percent = (downloaded / total_size) * 100
                                print(f"\rDownloading {description}: {downloaded / (1024*1024):.1f} MB / {total_size / (1024*1024):.1f} MB ({percent:.1f}%)", end="")
                            else:
                                print(f"\rDownloading {description}: {downloaded / (1024*1024):.1f} MB", end="")
                    print()
                logger.info(f"Finished downloading {description} -> {output_path}")
                return

        except Exception as e:
            logger.warning(f"\nDownload attempt {attempt}/{max_retries} interrupted: {e}. Retrying in 3 seconds...")
            time.sleep(3)


def extract_parquet_text(parquet_paths: list, output_txt_path: str):
    """Read Parquet files and write clean text to output_txt_path."""
    logger.info("Extracting text from Sangraha parquet shards...")
    total_docs = 0
    total_chars = 0

    with open(output_txt_path, "w", encoding="utf-8") as fout:
        for path in parquet_paths:
            logger.info(f"Reading {path}...")
            df = pd.read_parquet(path)
            # Find text column
            text_col = "text" if "text" in df.columns else df.columns[0]
            
            for text in df[text_col]:
                if pd.isna(text):
                    continue
                text = str(text).strip()
                if text:
                    fout.write(text.replace("\n", " ") + "\n")
                    total_docs += 1
                    total_chars += len(text)
            
            # Clean up parquet shard to save disk space
            if os.path.exists(path):
                os.remove(path)

    logger.info(f"Extracted {total_docs:,} documents ({total_chars:,} chars) -> {output_txt_path}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    parquet_paths = []
    for url, filename in PARQUET_URLS:
        local_p = os.path.join(OUTPUT_DIR, filename)
        download_file(url, local_p, filename)
        parquet_paths.append(local_p)

    output_txt = os.path.join(OUTPUT_DIR, "sindhi_sangraha.txt")
    extract_parquet_text(parquet_paths, output_txt)

    logger.info(f"\nAI4Bharat Sangraha Sindhi Corpus download and extraction complete!")


if __name__ == "__main__":
    main()
