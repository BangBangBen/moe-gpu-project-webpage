# v2: Batched cuBLAS

## Algorithm

Group active experts by their token count. Each group has the same GEMM shape
and runs in one `cublasSgemmBatched` call using device pointer tables for inputs,
weights, and outputs. Distinct token counts still require separate calls. The
pointer tables must be refreshed when routing or buffer addresses change.

## Algorithm diagram

![v2 algorithm flow](algorithm.svg)

## Pseudocode

```text
for each active expert e:
    M = offsets[e + 1] - offsets[e]
    append pointers to X_e, W_e, Y_e to group[M]
upload each group's pointer tables to the GPU
for each distinct M:
    submit cublasSgemmBatched(group[M])
```

Groups and pointer tables can be reused while routing and buffer addresses
stay unchanged; their preparation is outside the main benchmark timing.

## Benchmark

On the RTX 2080, prepared tables give 28.9 µs for 8 evenly loaded experts and
49.2 µs for 64. Eight distinct expert sizes take 89.0 µs because they require
separate calls. Updating allocated pointer tables each round adds about 2–4 µs
compared with reuse. See the [benchmark comparison](../versions.md#benchmark)
for conditions and all results.
