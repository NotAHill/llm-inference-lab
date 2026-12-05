# Project 1: Custom Triton Kernel Optimizer

**Status:** Planned (batch 1, 3rd)

## Goal

Write a fused attention or RMSNorm kernel in Triton, profile memory bandwidth with Nsight Compute, and benchmark it against native PyTorch.

**Shows:** You understand the hardware and roofline analysis, not just black-box APIs.

## Hardware

Any NVIDIA GPU with Triton support. A rented RTX 4090 or A100 is plenty.

## Plan

1. Start with RMSNorm: it is short, memory-bound, and easy to verify against PyTorch.
2. Write a naive PyTorch version, a `torch.compile` version, and a Triton version.
3. Measure achieved memory bandwidth (GB/s) for each across tensor sizes and plot it against the GPU's peak.
4. Profile with Nsight Compute (`ncu`) to explain the gap. Check first that the rented GPU allows performance counters (see [GPU guide](../../docs/gpu-providers.md)).
5. Stretch goal: a fused attention kernel (FlashAttention-style tiling).

## Results

Not started yet.

## Reproduce

Instructions will go here, with exact hardware and library versions.
