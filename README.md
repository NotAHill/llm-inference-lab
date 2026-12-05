# Inference Portfolio

Twelve hands-on projects in LLM inference infrastructure, built from scratch while learning.
The aim is to understand *why* inference systems are built the way they are (memory bandwidth,
KV caches, batching, kernels) by building small versions of each piece and measuring them.

Every project ends with code, reproducible benchmarks, and a short write-up.

## Start here

- [How LLM inference works: a beginner's primer](docs/00-inference-primer.md)
- [Choosing a cheap cloud GPU](docs/gpu-providers.md)

## Planned order

The first batch is chosen to need the least hardware while teaching the most core ideas.

1. **Foundation**: this repo, a GPU account, and the [primer](docs/00-inference-primer.md).
2. **Project 4, Grammar-Constrained Decoding Engine.** Runs on a small model, even on a CPU. Teaches the sampling loop that most other projects build on.
3. **Project 7, Speculative Decoding Harness.** Small draft/target model pairs on one rented GPU. Shows why decoding is memory-bound and how to exploit it.
4. **Project 1, Custom Triton Kernel Optimizer.** First GPU kernel, profiled against the roofline.
5. **Write-ups.** One public post per project with benchmarks.
6. **Next batch**: Project 6 (quantization) and Project 12 (benchmark teardown) are the natural follow-ons, then the rest.

## Projects

| # | Project | What it is | Shows | Status |
|---|---------|------------|-------|--------|
| 1 | [Custom Triton Kernel Optimizer](projects/01-triton-kernel/) | Fused attention or RMSNorm kernel in Triton, profiled with Nsight Compute, benchmarked against PyTorch | Hardware and roofline understanding | Planned (batch 1, 3rd) |
| 2 | [Disaggregated Prefill/Decode Cluster](projects/02-disaggregated-prefill-decode/) | Route prefills and decodes to different GPU pools across nodes | The two different physics of inference | Later |
| 3 | [Hierarchical KV-Cache Offloader](projects/03-kv-cache-offloader/) | Spill inactive KV blocks GPU → CPU → NVMe without stalling decode | Long-context memory management | Later |
| 4 | [Grammar-Constrained Decoding Engine](projects/04-constrained-decoding/) | Custom sampling loop that forces 100% valid JSON via a grammar at the token level | Structured outputs for agents | **Next up** |
| 5 | [MoE Expert-Parallel Router](projects/05-moe-expert-parallel/) | Shard experts across GPUs, optimize all-to-all, balance load | Serving sparse models | Later |
| 6 | [FP4 Quantization & Calibration Pipeline](projects/06-quantization/) | Quantize a model to FP4/INT4, measure perplexity loss and speed/VRAM gains | Proving quality trade-offs | Batch 2 |
| 7 | [Speculative Decoding Harness](projects/07-speculative-decoding/) | Small draft model proposes tokens, large target verifies in one pass | Exploiting memory-bound decoding | Planned (batch 1, 2nd) |
| 8 | [Queue-Based GPU Autoscaler](projects/08-gpu-autoscaler/) | Scale spot GPUs on token-queue depth, drain gracefully | Inference unit economics | Later |
| 9 | [Semantic AI Gateway & Cache](projects/09-semantic-cache/) | Return cached answers for near-duplicate prompts | The cheapest token is one you never generate | Later |
| 10 | [Multi-Model Complexity Router](projects/10-complexity-router/) | Route easy prompts to a small model, hard ones to a large one | Cost-aware serving | Later |
| 11 | [WebGPU / MLX Edge Fallback](projects/11-edge-fallback/) | Run a small model in the browser or on Apple Silicon when the cloud fails | Resilience at the edge | Later |
| 12 | [Public Inference Benchmark Teardown](projects/12-benchmark-teardown/) | Pareto curves of cost vs TTFT vs throughput for vLLM, SGLang, TensorRT-LLM | Rigor and communication | Batch 2 |

## Repository layout

```
docs/                     primers and guides shared across projects
projects/NN-name/
  README.md               goal, approach, results, how to reproduce
  src/                    the implementation
  benchmarks/             scripts + raw results (CSV/JSON) behind every chart
  notes.md                learning log: what I tried, what broke, what I learned
```

Each project folder starts with just a `README.md`. The other pieces get added as the work begins.

## Conventions

- Every number in a write-up comes from a script in `benchmarks/` and names the exact hardware, model, and library versions.
- Baselines first: each project compares against the obvious existing approach (plain PyTorch, Hugging Face `generate`, etc.).
- Small models first (0.5B–8B parameters), so experiments are cheap and fast to repeat.
