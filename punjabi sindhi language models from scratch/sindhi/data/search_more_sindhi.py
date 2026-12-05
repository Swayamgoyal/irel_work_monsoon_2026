"""
Search and inspect all available Sindhi datasets on HuggingFace
"""
import urllib.request
import json

candidates = [
    "ai4bharat/sangraha",
    "uonlp/oscar",
    "oscar-corpus/OSCAR-2301",
    "oscar-corpus/OSCAR-2201",
    "uonlp/c4",
    "allenai/c4",
    "uonlp/indic-corp",
    "arnizamani/Sindhi-texts-big-dataset",
    "aakashMeghwar01/sindhi-corpus-clean",
    "aakashMeghwar01/sindhi-corpus-langid-clean",
    "ambile-official/Sindhi_Mega_Corpus_118_Million_Tokens",
    "sherrycodes911/Sindhi-NLP-Corpus",
    "Kashif786/sindhi-gold-corpus-mlm",
    "Kashif786/tokenized-sindhi-texts-512",
]

print("=== INSPECTING HF SINDHI CANDIDATE DATASETS ===")
for repo in candidates:
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        res = urllib.request.urlopen(req)
        files = json.loads(res.read().decode('utf-8'))
        total_size = sum(f.get('size', 0) for f in files)
        print(f"[FOUND] {repo:50s}: {len(files)} items, {total_size / (1024*1024):.2f} MB ({total_size / (1024*1024*1024):.3f} GB)")
    except Exception as e:
        print(f"[FAIL]  {repo:50s}: {e}")
