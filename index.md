# Progressive Optimization of Mixture-of-Experts Inference on GPUs

**CMU 15-418/15-618 Final Project**

**Team:** Bruce Cheng and Ben Chai

## Overview

We optimize the post-routing expert matrix multiplies in Mixture-of-Experts
inference. Starting with a PyTorch loop, we progressively reduce launch
and scheduling overhead using batched cuBLAS, CUTLASS grouped GEMM, dynamic
tile scheduling, and split-K.

On an NVIDIA RTX 2080, the final version achieves **4.1–19.4× speedup over
v0** on the shared workloads. For 256 tokens and 64 active experts, latency
falls from 950.5 µs to 49.1 µs per round. These measurements use prepacked
inputs and exclude per-routing metadata preparation.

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
