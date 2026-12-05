# Project 4: Grammar-Constrained Decoding Engine

**Status:** Next up

## Goal

Implement a custom sampling loop that uses a context-free grammar (CFG) to force 100% valid JSON / Pydantic-schema outputs at the token level.

**Shows:** You can guarantee structured outputs for agents without fragile prompt hacks.

## Hardware

None needed. A 0.5B–1.5B model runs on a laptop CPU or a free Colab/Kaggle GPU.

## Plan

1. Write a plain sampling loop by hand (no `generate()`): greedy, temperature, top-k, top-p. See section 6 of the [primer](../../docs/00-inference-primer.md).
2. Build a tiny JSON grammar / state machine that, given the text so far, says which characters may come next.
3. Map that to tokens: before each sampling step, mask the logits of every token whose text would break the grammar.
4. Make it fast: precompute token-to-string tables and cache mask computations; measure overhead per token.
5. Extend from "any valid JSON" to "JSON matching a Pydantic schema".
6. Benchmark validity rate and tokens/s against unconstrained sampling, and compare with an existing library (Outlines, XGrammar, or llguidance).

## Results

Not started yet.

## Reproduce

Instructions will go here, with exact hardware and library versions.
