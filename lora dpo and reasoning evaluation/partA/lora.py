"""
A1 — LoRA written from scratch (no peft).

LoRA replaces a frozen linear layer  y = W0 x + b  with

        y = W0 x + b + (alpha / r) * B A x

    W0 : (out, in)  pretrained weight, FROZEN
    A  : (r,  in)   trainable, random init
    B  : (out, r)   trainable, ZERO init
    r  : rank, much smaller than in/out, so B A is a low-rank update

Only A and B get gradients and optimizer state. Because B starts at zero,
B A = 0 at step 0 and the wrapped model computes exactly what the pretrained
model computes (checked bit-for-bit in `check_step0` below).

Variant 2 targets: every feed-forward projection in every block. The project
FFN is GELU, so that is fc_in (up, 320 -> 1280) and fc_out (down, 1280 -> 320)
in each of the 12 blocks: 24 wrapped layers.

Run:  python partA/lora.py      (prints the A1 parameter table + step-0 check)
"""

import math
import os

import torch
import torch.nn as nn

from shared import OUT_DIR, PRETRAINED_CKPT, get_device, load_model, save_json

# Names of the variant's target sub-modules inside each TransformerBlock.ffn.
FFN_TARGETS = ("fc_in", "fc_out")
ALPHA_DEFAULT = 16    # fixed for every rank (see train_lora.py)


class LoRALinear(nn.Module):
    """A frozen nn.Linear plus a trainable low-rank update B A, scaled by alpha/r."""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():          # W0 and its bias: frozen
            p.requires_grad_(False)

        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        in_f, out_f = base.in_features, base.out_features
        # A gets the same init nn.Linear uses for its own weight (Kaiming
        # uniform), so A x has a sensible, non-zero scale from step 0.
        self.lora_A = nn.Parameter(torch.empty(r, in_f))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # B = 0  =>  B A = 0  =>  the update is exactly zero at step 0.
        self.lora_B = nn.Parameter(torch.zeros(out_f, r))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., in). Compute (x A^T) B^T, never forming the (out, in)
        # matrix B A: that costs r*(in+out) multiply-adds per token
        # instead of in*out.
        update = (x @ self.lora_A.t()) @ self.lora_B.t()
        return self.base(x) + self.scaling * update

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        """W0 + (alpha/r) B A: what the layer would be after merging."""
        return self.base.weight + self.scaling * (self.lora_B @ self.lora_A)


# ---------------------------------------------------------------------------
# Trainable rows for the two task tokens <sep> (id 4) and <ans> (id 6).
#
# Why this is needed: <sep> and <ans> were reserved in Phase 1 but NEVER
# occur in the pretraining corpus. With tied embeddings, every pretraining
# step pushed their output rows DOWN (softmax gradient on a token that is
# never the target), so the pretrained model ranks <ans> ~31,933rd of 32,000
# tokens on ordinary text. Full finetuning simply retrains those rows. With
# the embedding frozen and LoRA only on the FFN, the model must bend its
# hidden state hard to ever emit <ans>, and it barely learns the format
# (measured: <ans> emitted in ~5% of val generations).
#
# Fix: a zero-initialised delta for just those two rows (2 x 320 = 640
# params). The token embedding and lm_head are tied, so the same delta is
# added on the input side (embedding lookup) and on the output side (their
# logits). Zero init keeps step 0 identical to the pretrained model.
# ---------------------------------------------------------------------------


class TokenRowDelta(nn.Module):
    def __init__(self, token_ids, d_model):
        super().__init__()
        self.register_buffer("ids", torch.tensor(token_ids, dtype=torch.long), persistent=False)
        self.tok_delta = nn.Parameter(torch.zeros(len(token_ids), d_model))


class EmbeddingWithDelta(nn.Module):
    """Frozen embedding lookup + delta for the chosen rows."""

    def __init__(self, base: nn.Embedding, delta: TokenRowDelta):
        super().__init__()
        self.base, self.delta = base, delta

    def forward(self, idx):
        out = self.base(idx)
        for k in range(len(self.delta.ids)):
            hit = (idx == self.delta.ids[k]).unsqueeze(-1).to(out.dtype)
            out = out + hit * self.delta.tok_delta[k]
        return out


class HeadWithDelta(nn.Module):
    """Frozen (tied) output head; logits of the chosen tokens get + h . delta."""

    def __init__(self, base: nn.Linear, delta: TokenRowDelta):
        super().__init__()
        self.base, self.delta = base, delta

    def forward(self, h):
        logits = self.base(h)
        extra = h @ self.delta.tok_delta.t().to(h.dtype)          # (..., n_rows)
        return logits.index_add(-1, self.delta.ids, extra.to(logits.dtype))


def apply_lora(model: nn.Module, r: int, alpha: float, token_ids=(4, 6)) -> list:
    """
    Freeze the whole model, then swap every FFN projection for a LoRALinear,
    and (unless token_ids is empty) add trainable deltas for the <sep>/<ans>
    rows of the tied embedding. Returns the list of wrapped module names.
    """
    for p in model.parameters():
        p.requires_grad_(False)

    wrapped = []
    for i, block in enumerate(model.blocks):
        for name in FFN_TARGETS:
            base = getattr(block.ffn, name)
            lora = LoRALinear(base, r, alpha).to(base.weight.device)
            setattr(block.ffn, name, lora)
            wrapped.append(f"blocks.{i}.ffn.{name}")

    if token_ids:
        dev = model.token_embedding.weight.device
        delta = TokenRowDelta(list(token_ids), model.cfg.d_model).to(dev)
        model.token_delta = delta
        model.token_embedding = EmbeddingWithDelta(model.token_embedding, delta)
        model.lm_head = HeadWithDelta(model.lm_head, delta)
        wrapped.append(f"token rows {list(token_ids)} (tied embedding / lm_head)")
    return wrapped


def _is_adapter(name: str) -> bool:
    return "lora_" in name or "tok_delta" in name


def lora_parameters(model: nn.Module):
    """Every trainable adapter tensor: LoRA A/B plus the token-row delta."""
    seen, out = set(), []
    for n, p in model.named_parameters():
        if _is_adapter(n) and id(p) not in seen:
            seen.add(id(p)); out.append(p)
    return out


def count_params(model: nn.Module) -> dict:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    tok = sum(p.numel() for n, p in model.named_parameters() if "tok_delta" in n)
    adapters = sum(p.numel() for n, p in model.named_parameters() if _is_adapter(n))
    base = total - adapters               # the original 25,118,080
    return {
        "trainable": trainable,
        "lora_AB": trainable - tok,
        "token_rows": tok,
        "base_model": base,
        "total_with_lora": total,
        "pct_of_base_model": round(100 * trainable / base, 4),
        "pct_of_total": round(100 * trainable / total, 4),
    }


def lora_state_dict(model: nn.Module) -> dict:
    """Only the adapter weights: all that has to be saved per LoRA run."""
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if _is_adapter(n)}


def load_lora_model(path: str, device, r: int, alpha: float):
    """Pretrained checkpoint + LoRA wrappers + a saved adapter state."""
    model = load_model(PRETRAINED_CKPT, device)
    apply_lora(model, r, alpha)
    state = torch.load(path, map_location=device)
    missing = model.load_state_dict(state, strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys
    # The token-row delta is ONE tensor reachable under three module paths
    # (token_delta / token_embedding.delta / lm_head.delta); loading any one
    # alias fills all three, so the other two may show up as "missing".
    assert all(not _is_adapter(k) or "tok_delta" in k for k in missing.missing_keys)
    assert any("tok_delta" in k for k in state) == hasattr(model, "token_delta")
    return model.eval()


@torch.no_grad()
def check_step0(r: int, alpha: float, device, token_ids=(4, 6)) -> dict:
    """
    Logits of the LoRA-wrapped model at step 0 vs the untouched pretrained
    model, on the same random token batch, in fp32, in eval mode (so
    dropout is off and both passes are deterministic).
    """
    torch.manual_seed(0)
    ref = load_model(PRETRAINED_CKPT, device)
    lora = load_model(PRETRAINED_CKPT, device)
    apply_lora(lora, r, alpha, token_ids)
    ref.eval(); lora.eval()

    x = torch.randint(0, ref.cfg.vocab_size, (4, 128), device=device)
    x[:, 10], x[:, 50] = 4, 6        # make sure <sep>/<ans> are in the input
    a, _ = ref(x)
    b, _ = lora(x)
    return {
        "rank": r,
        "max_abs_diff": float((a - b).abs().max()),
        "bitwise_equal": bool(torch.equal(a, b)),
        "all_B_zero": all(float(m.lora_B.abs().max()) == 0.0
                          for m in lora.modules() if isinstance(m, LoRALinear)),
    }


def main():
    device = get_device()
    alpha = 16
    rows = {}
    for r in (1, 4, 16):
        for label, tok in (("ffn+token_rows", (4, 6)), ("ffn_only", ())):
            m = load_model(PRETRAINED_CKPT, device)
            wrapped = apply_lora(m, r, alpha, tok)
            key = f"r{r}_{label}"
            rows[key] = {**count_params(m), **check_step0(r, alpha, device, tok),
                         "wrapped": len(wrapped)}
            print(f"r={r:>2} {label:<15}: trainable={rows[key]['trainable']:,} "
                  f"(LoRA A/B {rows[key]['lora_AB']:,} + token rows {rows[key]['token_rows']}) "
                  f"= {rows[key]['pct_of_base_model']}% of base | step-0 max|diff|="
                  f"{rows[key]['max_abs_diff']} bitwise_equal={rows[key]['bitwise_equal']}")
    print("wrapped:", wrapped[:2], "...", wrapped[-1], f"({len(wrapped)} layers)")
    save_json(rows, os.path.join(OUT_DIR, "a1_lora_params_and_step0.json"))


if __name__ == "__main__":
    main()
