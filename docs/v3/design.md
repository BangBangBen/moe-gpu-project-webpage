# v3: CUTLASS grouped GEMM

## Algorithm

Run differently shaped expert GEMMs together in one CUTLASS grouped kernel.
The host precomputes a schedule of 64×64 output tiles for persistent blocks;
expert-major and interleaved tile orders have similar performance. Small
experts waste rows within a tile, and launching at most one block per SM limits
occupancy.

## Algorithm diagram

![v3 algorithm flow](algorithm.svg)

## Pseudocode

```text
for each active expert e:
    divide Y_e into 64×64 tiles
schedule = assign tiles to persistent blocks on the host
upload schedule
launch one grouped kernel:
    for each block in parallel:
        for each tile assigned to this block:
            compute the tile using CUTLASS and write it to Y
```

## Benchmark

On the RTX 2080, eight distinct expert sizes take 21.8 µs, down from 89.0 µs
in v2. At 64 evenly loaded experts, v3 takes 117.6 µs versus v2's 49.2 µs.
See the [benchmark comparison](../versions.md#benchmark) for conditions and
all results.
