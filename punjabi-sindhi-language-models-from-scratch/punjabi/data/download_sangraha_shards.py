"""
High-speed downloader for AI4Bharat Sangraha synthetic Punjabi dataset (pan_Guru).
Downloads parquet shards, extracts raw text, and saves to punjabi/data/raw/downloaded/
"""

import os
import sys
import io
import logging
import requests
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

BASE_URL = "https://huggingface.co/datasets/ai4bharat/sangraha/resolve/main/synthetic/pan_Guru/wiki_pan_Guru_{:04d}_of_0063.parquet"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AcademicResearchBot/1.0"}

def download_and_extract_shard(shard_id):
    url = BASE_URL.format(shard_id)
    try:
        r = requests.get(url, headers=HEADERS, timeout=60)
        if r.status_code == 200:
            df = pd.read_parquet(io.BytesIO(r.content))
            if "text" in df.columns:
                texts = df["text"].dropna().tolist()
                return shard_id, texts
    except Exception as e:
        logger.warning(f"Error on shard {shard_id}: {e}")
    return shard_id, []

def main(num_shards=35):
    output_path = "punjabi/data/raw/downloaded/sangraha_punjabi_synthetic.txt"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    logger.info(f"Starting download of {num_shards} Sangraha Gurmukhi shards (~1.2B characters)...")
    
    total_docs = 0
    total_chars = 0

    with open(output_path, "w", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=6) as executor:
            future_to_shard = {executor.submit(download_and_extract_shard, i): i for i in range(num_shards)}
            for future in tqdm(as_completed(future_to_shard), total=num_shards, desc="Downloading Sangraha"):
                shard_id, texts = future.result()
                if texts:
                    for t in texts:
                        t = t.strip()
                        if len(t) > 30:
                            out_f.write(t + "\n")
                            total_docs += 1
                            total_chars += len(t)

    logger.info(f"Finished! Saved {total_docs:,} docs ({total_chars:,} chars / ~{int(total_chars/4.296):,} tokens) -> {output_path}")

if __name__ == "__main__":
    main(num_shards=35)
