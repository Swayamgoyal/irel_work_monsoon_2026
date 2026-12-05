"""
Part B — every number in the written answers, computed step by step.
Variant 2: LSH b=50, r=2 | C = 6e20 FLOPs | LoRA 3072 x 8192, r=16 |
           1B model | alpha = 0.7

Run:  python partB/calculations.py
"""

import math

print("=" * 70, "\nB1  LSH near-duplicate detection, b = 50 bands, r = 2 rows")
b, r = 50, 2
for s in (0.8, 0.3):
    sr = s ** r
    miss_one_band = 1 - sr
    miss_all = miss_one_band ** b
    print(f"  s={s}: s^r = {sr:.4f};  1 - s^r = {miss_one_band:.4f};  "
          f"(1 - s^r)^b = {miss_all:.6e};  P(candidate) = {1 - miss_all:.6f}")
t = (1 / b) ** (1 / r)
print(f"  threshold ~ (1/b)^(1/r) = (1/50)^(1/2) = {t:.4f}")
print(f"  hash functions needed = b*r = {b*r}")
for s in (0.1, 0.14, 0.2, 0.5):
    print(f"    s={s}: P = {1 - (1 - s**r)**b:.4f}")
for bb, rr in ((20, 5), (14, 7), (10, 10)):
    print(f"  alternative b={bb}, r={rr} (also {bb*rr} hashes): threshold "
          f"{(1/bb)**(1/rr):.3f}, P(0.8)={1-(1-0.8**rr)**bb:.4f}, P(0.3)={1-(1-0.3**rr)**bb:.6f}")

print("=" * 70, "\nB2  Mixing two languages, alpha = 0.7")
n_H = 375_594_024   # Punjabi (Model H) Phase 1 train split tokens (bin_metadata.json)
n_L = 532_508_949   # Sindhi  (Model L) Phase 1 train split tokens
tot = n_H + n_L
print(f"  n_H = {n_H:,}  n_L = {n_L:,}  total = {tot:,}")
pH, pL = n_H / tot, n_L / tot
print(f"  by size:   p_H = {pH:.4f}  p_L = {pL:.4f}")
wH, wL = n_H ** 0.7, n_L ** 0.7
print(f"  n_H^0.7 = {wH:.4e}   n_L^0.7 = {wL:.4e}")
qH, qL = wH / (wH + wL), wL / (wH + wL)
print(f"  alpha=0.7: q_H = {qH:.4f}  q_L = {qL:.4f}   (ratio L/H: size {n_L/n_H:.4f} -> "
      f"{(n_L/n_H)**0.7:.4f})")
budget = 500e6
for name, q in (("alpha=0.7", qL), ("by size", pL)):
    tok = q * budget
    print(f"  {name}: Sindhi tokens = {q:.4f} x 500M = {tok/1e6:.1f}M -> "
          f"epochs over Model L corpus = {tok/1e6:.1f}M / {n_L/1e6:.1f}M = {tok/n_L:.3f}")
    tokH = (1 - q) * budget
    print(f"             Punjabi tokens = {tokH/1e6:.1f}M -> epochs over Model H = {tokH/n_H:.3f}")
print(f"  separate models (project): 500M tokens each -> Sindhi epochs = {500e6/n_L:.3f}, "
      f"Punjabi epochs = {500e6/n_H:.3f}")

print("=" * 70, "\nB3  Compute-optimal allocation, C = 6e20")
C = 6e20
N = math.sqrt(C / (6 * 20))
D = 20 * N
print(f"  C = 6 N D and D = 20 N  =>  C = 120 N^2  =>  N = sqrt(C/120) = sqrt({C/120:.3e})")
print(f"  N = {N:.4e} params (~{N/1e9:.2f}B),  D = 20 N = {D:.4e} tokens (~{D/1e9:.1f}B)")
print(f"  check 6ND = {6*N*D:.3e}")
N4 = 4 * N
D4 = C / (6 * N4)
print(f"  colleague: N' = 4N = {N4:.4e}, D' = C/(6N') = D/4 = {D4:.4e} "
      f"({D4/N4:.2f} tokens/param)")
# Chinchilla (Hoffmann et al. 2022, approach 3) fitted constants
E, A, B, al, be = 1.69, 406.4, 410.7, 0.34, 0.28
def L(n, d):
    return E + A / n ** al + B / d ** be
print(f"  Chinchilla fit: E={E}, A={A}, B={B}, alpha={al}, beta={be}")
print(f"  compute-optimal: A/N^a = {A/N**al:.4f}, B/D^b = {B/D**be:.4f}, L = {L(N, D):.4f}")
print(f"  colleague 4x:    A/N^a = {A/N4**al:.4f}, B/D^b = {B/D4**be:.4f}, L = {L(N4, D4):.4f}")
print(f"  model term x{4**-al:.3f} (4^-alpha), data term x{4**be:.3f} (4^beta)")

print("=" * 70, "\nB4  LoRA and memory")
d, k, rk = 3072, 8192, 16
lora = rk * (d + k)
full = d * k
print(f"  LoRA params = r(d + k) = {rk} x ({d} + {k}) = {rk} x {d+k} = {lora:,}")
print(f"  full update = d x k = {full:,};  share = {lora}/{full} = {100*lora/full:.3f}%")
P = 1e9
print(f"  1B model, fp32 inference: 1e9 x 4 B = {P*4/1e9:.0f} GB = {P*4/2**30:.2f} GiB")
print(f"  full FT with Adam (fp32): weights 4 + grads 4 + Adam m 4 + Adam v 4 = 16 B/param")
print(f"     -> 1e9 x 16 B = {P*16/1e9:.0f} GB = {P*16/2**30:.2f} GiB before activations")
