# Progressive Optimization of Mixture-of-Experts Inference on GPUs

**CMU 15-418/15-618 Final Project**

**Team:** Bruce Cheng and Ben Chai

## Overview

Mixture-of-Experts inference routes tokens to independent expert matrices.
When experts receive different numbers of tokens, the resulting matrix
multiplies are small and uneven, making GPU scheduling challenging. We study
the FP32 post-routing computation `Y_e = X_e W_e` with top-1 routing and
inputs already packed by expert.

Our six implementations progress from per-expert PyTorch and cuBLAS loops to
batched cuBLAS and a single CUTLASS grouped kernel. We then improve occupancy
with smaller tiles and a dynamic work queue, and use split-K to expose more
parallelism when only a few experts are active.

On an NVIDIA RTX 2080, the final version achieves **4.1–19.4× speedup over
v0** on the shared workloads. For 256 tokens and 64 active experts, latency
falls from 950.5 µs to 49.1 µs per round. These measurements use prepacked
inputs and exclude per-routing metadata preparation. On a workload with eight
distinct expert sizes, latency falls from 89.0 µs with batched cuBLAS to
18.8 µs in the final version. Routing and restoring the original token order
are outside the measured computation.

## Project documents

- [Version and benchmark summary](./docs/versions.md)
- Design documents: [v0](./docs/v0/design.md), [v1](./docs/v1/design.md),
  [v2](./docs/v2/design.md), [v3](./docs/v3/design.md),
  [v4](./docs/v4/design.md), [v5](./docs/v5/design.md)
- [Final report](./docs/report.pdf)
- [Poster](./docs/poster.pdf)
- [Milestone report](./docs/project_milestone.md)
- [Project proposal](./docs/project_proposal/moe_proposal.pdf)
- [Earlier v0 experiment report](./docs/v0/report.md)
