"""
Shared paths and helpers for every Part A script.

Variant 2 -> Model L = the Sindhi model from the individual project.

Everything that is reused across scripts lives here, so each script only
contains the logic of its own question:
    - where the project checkpoints / data live
    - loading the tokenizer, a checkpoint, and the reasoning splits
    - scoring a model on the three test sets (free-generation exact match,
      the same metric the Phase 3 report used)
"""

import json
import os
import sys

import sentencepiece as spm
import torch

# Make `import common...` work when a script is run as `python partA/xxx.py`.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from common.eval.reasoning import generation_accuracy  # noqa: E402
from common.model.config import GPTConfig  # noqa: E402
from common.model.gpt import GPTLanguageModel  # noqa: E402
from common.synth.engine import read_jsonl  # noqa: E402

# --------------------------------------------------------------------------
# Paths. The individual-project folder holds the 300 MB checkpoints and the
# 30k-example train split; override with the LMA_PROJECT_DIR env variable if
# it lives somewhere else.
# --------------------------------------------------------------------------
PROJECT_DIR = os.environ.get(
    "LMA_PROJECT_DIR",
    os.path.join(os.path.dirname(ROOT), "individual-project-Swayamgoyal"),
)
PRETRAINED_CKPT = os.path.join(PROJECT_DIR, "sindhi", "model", "checkpoints", "best.pt")
FULL_FT_CKPT = os.path.join(PROJECT_DIR, "sindhi", "model", "finetuned", "best.pt")
PHASE3_DATA = os.path.join(PROJECT_DIR, "sindhi", "reasoning", "data")

SP_MODEL = os.path.join(ROOT, "assets", "sindhi_sp_32000.model")
LANG_SPEC = os.path.join(ROOT, "assets", "sindhi_language_spec.yaml")

DATA_DIR = os.path.join(ROOT, "data")
TEST_DIR = os.path.join(DATA_DIR, "test_sets")
PRETRAIN_VAL_BIN = os.path.join(DATA_DIR, "pretrain_val", "sindhi_val.bin")
OUT_DIR = os.path.join(ROOT, "outputs", "partA")
CKPT_DIR = os.path.join(ROOT, "outputs", "partA", "checkpoints")
FIG_DIR = os.path.join(ROOT, "figures")

# The three test sets the brief asks for, in the order they appear in tables.
TEST_SETS = {
    "seen_entities": os.path.join(TEST_DIR, "test_seen_entities.jsonl"),
    "unseen_entities": os.path.join(TEST_DIR, "test_unseen_entities.jsonl"),
    "unseen_wording": os.path.join(TEST_DIR, "test_unseen_wording.jsonl"),
}


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_sp() -> spm.SentencePieceProcessor:
    return spm.SentencePieceProcessor(model_file=SP_MODEL)


def load_model(path: str, device: torch.device) -> GPTLanguageModel:
    """Rebuild the project's GPT from a checkpoint and load its weights."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = GPTLanguageModel(GPTConfig.from_dict(ckpt["model_config"]))
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval()


def load_split(name: str):
    """A Phase 3 split (train / val / test_iid / test_ood) as Example objects."""
    return read_jsonl(os.path.join(PHASE3_DATA, f"{name}.jsonl"))


def load_test_sets():
    return {k: read_jsonl(v) for k, v in TEST_SETS.items()}


def evaluate_test_sets(model, sp, device, test_sets, max_examples=None) -> dict:
    """
    Free-generation exact match on each test set: greedy decode from
    `<bos> prompt <sep>`, take the text after the generated `<ans>`, and
    compare it to the gold answer string.
    """
    out = {}
    for name, exs in test_sets.items():
        r = generation_accuracy(model, exs, sp, device, max_examples=max_examples)
        out[name] = {
            "accuracy": r["accuracy"],
            "parseable_rate": r["parseable_rate"],
            "by_task": r["by_task"],
            "n": r["n"],
        }
    return out


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
