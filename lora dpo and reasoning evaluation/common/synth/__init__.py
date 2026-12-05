"""
common.synth — Phase 3 synthetic reasoning-dataset generation engine.
============================================================================
Language-agnostic machinery (sampling, balancing, leakage control, split
assignment, serialization) lives here; every language-specific string —
names, attribute vocabulary, adjective inflections, surface templates —
lives in that language's `{language}/reasoning/language_spec.yaml`, so the
two languages' datasets share zero text while sharing all of the logic.

This mirrors how `common/model/` is shared across Punjabi and Sindhi in
Phase 2: shared *code*, fully independent *data*.
"""
