# Project 7: Speculative Decoding Harness

**Status:** Planned (batch 1, 2nd)

## Goal

Run a small draft model that proposes several tokens, and a larger target model that verifies them all in a single forward pass.

**Shows:** You can get roughly 2x decode speedups at zero quality cost by exploiting memory-bound decoding.

## Hardware

One 24 GB GPU (RTX 3090/4090) for small pairs; larger targets need an 80 GB card.

## Plan

1. Pick a draft/target pair that shares a tokenizer, e.g. a ~0.5B and a ~7B model from the same family.
2. Implement the basic algorithm: draft k tokens, verify with one target forward pass, accept/reject with the rejection-sampling rule so output quality is unchanged.
3. Measure acceptance rate and speedup as k varies, across prompt types (code, chat, math).
4. Explain the results with the roofline: why verifying k tokens costs about the same as generating one.
5. Stretch: scale toward a larger target (e.g. 70B, quantized) on a bigger rented GPU.

## Results

Not started yet.

## Reproduce

Instructions will go here, with exact hardware and library versions.
