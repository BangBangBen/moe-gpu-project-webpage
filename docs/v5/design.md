# v5: Split-K scheduling

## Algorithm

Extend v4 by splitting the K dimension into two or four slices when there are
too few output tiles to occupy the GPU. Blocks write partial sums to a
workspace; the last block to finish each tile combines them and writes the
result. A calibrated model selects the tile shape and split count, using the v4
kernel when splitting is unnecessary.

## Algorithm diagram

![v5 algorithm flow](algorithm.svg)

## Pseudocode

```text
shape, splits = cost_model_select(tile shapes, 1, 2, or 4 slices)
if splits == 1:
    run v4 dynamic kernel
else:
    build work items (output tile, K slice)
    launch one persistent kernel:
        each block repeatedly claims one work item:
            partial = multiply the tile's X and W over its K slice
            write partial to workspace; make writes visible
            arrival = atomic_add(tile_arrivals[tile], 1)
            if arrival is last:
                sum all slices and write the output tile
                reset tile_arrivals[tile]
    advance the queue base by work items + blocks
```

Non-final blocks move on without waiting; the last block performs the
reduction and output epilogue once.

## Benchmark

On the RTX 2080, v5 reduces the 4-active-expert case from v4's 19.3 µs to
16.1 µs and the 16-active-expert case from 28.2 µs to 20.5 µs. It matches v4
at 64 active experts (49.1 µs). See the
[benchmark comparison](../versions.md#benchmark) for conditions and all results.
