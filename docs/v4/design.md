# v4: Occupancy-aware dynamic tile scheduling

## Algorithm

Reuse the CUTLASS GEMM computation while increasing the number of persistent
blocks according to GPU occupancy. A calibrated cost model selects 16×64,
32×64, or 64×64 tiles for each routing. Blocks claim tiles from an atomic work
queue; a host-advanced counter avoids resetting the queue between rounds.
Smaller tiles reduce wasted work for experts with few tokens.

## Algorithm diagram

![v4 algorithm flow](algorithm.svg)

## Pseudocode

```text
shape = cost_model_select(16×64, 32×64, 64×64)
tiles = build_tile_list(routing, shape)
blocks = min(number of tiles, occupancy-based GPU capacity)
launch one kernel with blocks persistent blocks:
    each block repeatedly:
        tile = atomic_add(counter, 1) - base
        if tile >= number of tiles: exit
        compute tiles[tile] using CUTLASS and write it to Y
base += number of tiles + blocks
```

Each block makes one final claim before exiting, so advancing `base` by tiles
plus blocks lets the next round reuse the counter without a reset.

## Benchmark

On the RTX 2080, v4 reduces the 64-active-expert case from v3's 117.6 µs to
49.1 µs, and the eight-distinct-sizes case from 21.8 µs to 20.0 µs. See the
[benchmark comparison](../versions.md#benchmark) for conditions and all results.
