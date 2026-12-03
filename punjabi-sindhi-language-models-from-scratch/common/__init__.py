"""
common — shared Phase 2 library for Punjabi (Model H) and Sindhi (Model L)
============================================================================
Both languages train a ~25M-parameter decoder-only Transformer from scratch
using the *same* class definitions in this package, but with fully
independent weights, optimizer state, data, and (per-language) configs. See
punjabi/train/train.py and sindhi/train/train.py for the thin per-language
entry points that instantiate this shared code.
"""
