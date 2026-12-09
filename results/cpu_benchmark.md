# CPU benchmark: brute force vs table lookup (NumPy)

20,000 noisy symbols per row, best of 3 runs, noise variance 0.02. Single-threaded NumPy on a laptop CPU; this compares two algorithms, not GPU speed.

| bits/symbol | constellation points | brute force | table lookup | speedup | max LLR difference |
|---|---|---|---|---|---|
| 2 | 4 | 3.2 ms | 2.7 ms | 1.2x | 1.3e-13 |
| 4 | 16 | 32.7 ms | 7.5 ms | 4.4x | 9.9e-14 |
| 6 | 64 | 201.4 ms | 16.8 ms | 12.0x | 9.9e-14 |
| 8 | 256 | 1154.0 ms | 13.7 ms | 84.0x | 1.1e-13 |
