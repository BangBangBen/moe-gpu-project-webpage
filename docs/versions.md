# Implementation and benchmark summary

We optimize the post-routing expert computation `Y_e = X_e W_e` for packed,
top-1 inputs in FP32. Routing, packing, activation, and restoring token order
are outside the measured computation.

## Versions

- **[v0](v0/design.md) — PyTorch:** Slice the packed input by expert and call `torch.mm` once
  per active expert. This is the baseline; latency increases with the number
  of experts.
- **[v1](v1/design.md) — cuBLAS:** Move the same loop to C++ and issue one SGEMM per active
  expert. Removing Python overhead helps, but each expert still needs a
  separate call.
- **[v2](v2/design.md) — batched cuBLAS:** Group experts with equal token counts and issue one
  `cublasSgemmBatched` per group. This reduces launches for equal-sized experts,
  but many distinct sizes still require many calls.
- **[v3](v3/design.md) — CUTLASS grouped GEMM:** Process differently sized expert GEMMs in one
  kernel using precomputed 64×64 output tiles. This improves irregular cases,
  but small experts waste tile rows and one block per SM limits occupancy.
- **[v4](v4/design.md) — dynamic tiles:** Increase persistent blocks according to occupancy,
  choose 16×64, 32×64, or 64×64 tiles with a cost model, and dispatch tiles
  through an atomic work queue. Smaller tiles reduce wasted work.
- **[v5](v5/design.md) — split-K:** For cases with too few output tiles, split the K dimension
  into two or four slices. The last block to finish a tile combines partial
  results; a cost model chooses the tile and split count, including the v4
  kernel when splitting is unnecessary.

## Benchmark

Results are synchronized host latency per round in microseconds (lower is
better), on an NVIDIA RTX 2080 with CUDA 11.7. Inputs are resident on the GPU;
per-routing pointer tables and tile schedules are prepared before timing.
The default workload has 256 tokens, 64 experts, and `K=N=256`. Active cases
split tokens evenly; skew cases use eight active experts with uneven counts.
Each number is the median of eight process medians. v0/v1 and v2–v5 come from
separate benchmark runs; speedups in the report are computed from paired runs.

| Workload | v0 | v1 | v2 | v3 | v4 | v5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 active experts | 65.4 | 34.4 | 28.8 | 20.2 | 19.3 | 16.1 |
| 8 active experts | 119.6 | 68.1 | 28.9 | 22.3 | 19.3 | 16.1 |
| 16 active experts | 249.0 | 132.1 | 24.3 | 41.2 | 28.2 | 20.5 |
| 32 active experts | 490.9 | 210.0 | 31.5 | 61.3 | 31.1 | 31.1 |
| 64 active experts | 950.5 | 411.9 | 49.2 | 117.6 | 49.1 | 49.1 |
| Light skew | 119.4 | 67.8 | 38.5 | 22.1 | 20.0 | 17.1 |
| Medium skew | 120.6 | 66.6 | 38.8 | 22.0 | 20.0 | 18.7 |
| High skew | 132.0 | 67.6 | 38.8 | 22.0 | 19.3 | 16.4 |
| Eight distinct sizes | — | — | 89.0 | 21.8 | 20.0 | 18.8 |
| Eight distinct sizes, `N=1024` | — | — | 96.4 | 82.3 | 43.6 | 43.6 |

The final version is 4.1–19.4× faster than v0 on their shared workloads.
The v2 pointer-table update experiment adds about 2–4 µs per round compared
with reusing prepared tables; v3–v5 schedule preparation was not measured in
the main timings. All timed outputs were checked against a CPU FP64 reference
with `atol=rtol=1e-4`.

See the [final report](report.pdf) and [poster](poster.pdf) for methodology,
profiling, and detailed analysis. The [v0 report](v0/report.md) documents an
earlier experiment on a different GPU (RTX 2080 SUPER).

## Performance comparison

![Benchmark latency for v0–v5 across all workloads](benchmark_comparison.svg)

Lower is better. Bars use a logarithmic scale; v0 and v1 were not measured
for the two many-shapes workloads. The table above gives exact values.
