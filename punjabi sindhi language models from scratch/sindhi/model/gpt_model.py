"""
Sindhi (Model L) — model definition.
=============================================================================
The actual `GPTConfig`/`GPTLanguageModel` class definitions live in
common/model/ (shared, language-agnostic code — see that package's
docstring for why: both languages happen to use the same 32k vocabulary
and architecture hyperparameters, so sharing the *class definitions* avoids
duplicating and separately debugging the same ~25M-parameter Transformer
implementation twice). This module just re-exports them under the
Sindhi-specific path so `sindhi/model/` is a real, self-contained location
for this language's model code, as the project's repo-layout guideline
expects.

Sindhi's own model INSTANCE — its weights, optimizer state, and training
run — is fully independent of Punjabi's, built from
sindhi/configs/phase2_config.yaml via sindhi/train/train.py. No weights,
data, or vocabulary are shared between the two languages.
"""

from common.model.config import GPTConfig
from common.model.gpt import GPTLanguageModel

__all__ = ["GPTConfig", "GPTLanguageModel"]
