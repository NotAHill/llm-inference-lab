# How LLM inference works: a beginner's primer

This primer covers the handful of ideas that every project in this repo builds on. It assumes
you know a little Python and roughly what a neural network is, and nothing else.

By the end you should be able to explain:

1. What a model actually does when it "generates text".
2. Why generation has two phases, **prefill** and **decode**, that behave very differently.
3. What the **KV cache** is and why it eats GPU memory.
4. Why decoding is limited by **memory bandwidth**, not compute (the **roofline** model).
5. How **sampling** turns the model's output into a token, which leads straight into Project 4.

---

## 1. The basic loop

A language model does one thing: given a sequence of tokens, it outputs a score (a **logit**)
for every token in its vocabulary, saying how likely each is to come next.

- A **token** is a chunk of text, often a word piece: `"inference"` might be `["in", "ference"]`.
  A tokenizer maps text to integer IDs and back. Vocabularies are typically 32k–260k tokens.
- **Generating** text is a loop: run the model, pick one token from the scores, append it,
  and run again.

```python
tokens = tokenizer.encode("The capital of France is")
for _ in range(20):
    logits = model(tokens)[-1]       # scores for the next token only
    next_token = pick(logits)        # sampling, see section 5
    tokens.append(next_token)
    if next_token == EOS:            # end-of-sequence token
        break
print(tokenizer.decode(tokens))
```

That's it. Everything else in inference engineering is about making this loop fast and cheap
for many users at once.

## 2. Inside one forward pass (just enough)

A transformer is a stack of identical **layers** (32 in an 8B model). Each layer has two parts:

- **Attention**: each token looks at all earlier tokens and gathers information from them.
  To do this, every token produces three vectors: a **query** (Q, "what am I looking for?"),
  a **key** (K, "what do I contain?"), and a **value** (V, "what do I pass on?").
  A token's query is compared with every earlier token's key; the scores decide how much of each
  earlier value to mix in.
- **MLP** (feed-forward): a couple of big matrix multiplications applied to each token on its own.

Almost all the work is **matrix multiplication** against the model's **weights** (its parameters).
A model with *P* parameters does about **2 × P floating-point operations (FLOPs) per token**:
one multiply and one add per weight.

## 3. Prefill vs decode

Look at the loop again. The first call sees the whole prompt; every later call adds one token.
Those are the two phases:

| | **Prefill** | **Decode** |
|---|---|---|
| When | Once, on the whole prompt | Once per generated token |
| Tokens processed | Hundreds to thousands, all at once (in parallel) | One per sequence |
| Bottleneck | **Compute** (lots of math per weight loaded) | **Memory bandwidth** (reloading all weights for one token) |
| User-facing metric | **TTFT**: time to first token | **TPOT / ITL**: time per output token, inter-token latency |

Why so different? In prefill, the GPU loads each weight once and uses it for every prompt token,
so it does lots of math per byte moved. In decode, it loads *every weight in the model* just to
produce *one* token. The math is trivial; moving the weights is the cost.

Other metrics you'll see: **throughput** (total tokens/s across all users) and **goodput**
(throughput that still meets your latency targets).

## 4. The KV cache

Attention needs the keys and values of *every earlier token*. Recomputing them on every decode
step would redo all of prefill each time. Instead we compute each token's K and V once and store
them: the **KV cache**. Each decode step only computes Q, K, V for the new token, appends its
K and V to the cache, and attends over the cache.

The catch is size. Per token, the cache holds:

```
bytes per token = 2 (K and V) × layers × kv_heads × head_dim × bytes_per_value
```

Worked example, Llama 3.1 8B in 16-bit (32 layers, 8 KV heads, head dim 128, 2 bytes):

```
2 × 32 × 8 × 128 × 2 = 131,072 bytes = 128 KiB per token
8,192-token context  → 1 GiB per sequence
32 users × 8k tokens → 32 GiB, twice the size of the model's own weights (16 GB)
```

So the KV cache, not the weights, is often what limits how many users fit on a GPU. This is
why so much inference work is about the KV cache:

- **PagedAttention** (vLLM): store the cache in fixed-size blocks like OS memory pages, so it
  doesn't fragment.
- **Grouped-query attention (GQA)**: share K/V across several query heads (that's why the 8B
  model above has only 8 KV heads instead of 32).
- **Offloading** to CPU RAM or SSD: Project 3.
- **Quantizing** the cache to 8 or 4 bits: related to Project 6.

## 5. Memory bandwidth and the roofline

A GPU has two key numbers:

- **Peak compute**, in FLOPs per second. An H100 SXM does roughly 990 TFLOP/s of dense BF16.
- **Memory bandwidth**, in bytes per second between its memory (HBM) and its compute units.
  An H100 SXM moves about 3.35 TB/s.

Divide one by the other: the H100 can do about **300 FLOPs in the time it takes to load one byte**.
That ratio is the **ridge point**.

Now take any piece of work and compute its **arithmetic intensity**: FLOPs done per byte moved.

- Below the ridge point, the work is **memory-bound**: the compute units sit idle waiting for data.
  Speed = bandwidth × intensity.
- Above it, the work is **compute-bound**: speed = peak FLOPs.

Plotting attainable speed against intensity gives a shape like a roof, hence **roofline**:

```
 attainable
 FLOP/s
   │            ___________________  ← compute roof (peak FLOP/s)
   │          /
   │        /   ← memory roof (slope = bandwidth)
   │      /
   │    /
   │  /
   └─────────┬──────────────────────  arithmetic intensity (FLOPs/byte)
          ridge (~300 on H100)
   decode ≈ 1 ●              ● prefill ≈ hundreds+
```

**Decode at batch size 1:** each 2-byte weight is used for 2 FLOPs, so intensity ≈ **1 FLOP/byte**.
That's about 300× below the ridge, so the GPU is ~99% idle on compute. The speed limit is simply:

```
max tokens/s ≈ memory bandwidth ÷ model size in bytes

Llama 3.1 8B (16 GB) on H100:     3,350 GB/s ÷ 16 GB ≈ 210 tokens/s
Llama 3.1 8B (16 GB) on RTX 4090: 1,008 GB/s ÷ 16 GB ≈  63 tokens/s
```

This one formula explains most of the field:

- **Batching**: decode 32 users at once and each weight load serves 32 tokens. Intensity rises
  ~32×, for almost no extra time. That's why servers use **continuous batching**, adding and
  removing requests from the batch every step.
- **Quantization** (Project 6): 4-bit weights are 4× smaller than 16-bit, so up to 4× more tokens/s.
- **Speculative decoding** (Project 7): checking 5 guessed tokens costs about the same as
  generating 1, because the cost is loading the weights, not the math.
- **Kernel fusion** (Project 1): fuse several operations into one GPU kernel so intermediate
  results don't make round trips to memory.
- **Disaggregation** (Project 2): prefill and decode want different hardware, so split them.

## 6. Sampling: from logits to a token

The model gives a logit per vocabulary token. A **sampler** turns those into one choice:

1. **Temperature**: divide logits by *T*. *T* < 1 makes the distribution sharper (more predictable),
   *T* > 1 flatter (more random).
2. **Softmax**: turn logits into probabilities that sum to 1.
3. **Truncation** (optional): keep only plausible tokens.
   - **Top-k**: keep the *k* most likely tokens.
   - **Top-p (nucleus)**: keep the smallest set whose probabilities add up to *p* (e.g. 0.9).
4. **Sample** one token from what's left. **Greedy** decoding skips this and always takes the
   highest-scoring token (equivalent to *T* → 0).

```python
import torch

def sample(logits, temperature=1.0, top_k=0, top_p=1.0):
    if temperature == 0:
        return int(torch.argmax(logits))
    logits = logits / temperature
    if top_k > 0:
        kth = torch.topk(logits, top_k).values[-1]
        logits[logits < kth] = float("-inf")
    probs = torch.softmax(logits, dim=-1)
    if top_p < 1.0:
        sorted_p, idx = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_p, dim=-1)
        drop = cum - sorted_p > top_p        # tokens past the nucleus
        sorted_p[drop] = 0
        probs = torch.zeros_like(probs).scatter(0, idx, sorted_p)
        probs = probs / probs.sum()
    return int(torch.multinomial(probs, 1))
```

### The bridge to Project 4: constrained decoding

Notice the step where we set some logits to `-inf`. That removes those tokens from consideration
entirely. **Constrained decoding** uses exactly this trick with a different rule: before sampling,
mask out every token that would make the output invalid.

If you want JSON and the output so far is `{"name": `, then a token like `"` is allowed but
`}` or `hello` is not. Set the disallowed logits to `-inf` and the model *cannot* produce
invalid JSON, no matter how small or confused it is.

The hard parts, which make Project 4 interesting:

- **Grammars**: JSON nests (objects inside arrays inside objects), so a simple regex isn't enough.
  You need a **context-free grammar** and a parser that tracks where you are.
- **Tokens aren't characters**: one token might be `{"`, or `": "`, or half a word. For every
  step you must decide which of ~100k+ tokens are consistent with the grammar.
- **Speed**: that check runs every token, so it must take microseconds, not milliseconds.
  Real libraries (Outlines, XGrammar, llguidance) precompute heavily to manage this.

## 7. Try it yourself (no GPU needed)

These run on a laptop CPU with a small model such as `Qwen/Qwen2.5-0.5B-Instruct`
(`pip install torch transformers`).

1. **Write the loop by hand.** Load the model with Hugging Face `transformers`, and generate 50
   tokens with your own loop and the `sample` function above, without calling `generate()`.
2. **Add the KV cache.** Pass `past_key_values` and `use_cache=True` so each step feeds only the
   new token. Time both versions for 200 tokens. How much faster is the cached one?
3. **Measure prefill vs decode.** Time the first forward pass on a 500-token prompt, then the
   average decode step. Compute tokens/s for each.
4. **Do the bandwidth math.** Look up your machine's memory bandwidth, divide by the model's size
   in bytes, and compare with your measured decode speed.
5. **Your first constraint.** Mask the logits so the model can only output digits and stop
   at a newline. Ask it "What year did the Apollo 11 landing happen?" This is a tiny version
   of Project 4.

## Further reading

- *Transformer Inference Arithmetic*, Kipply's blog: the math of this primer in more depth.
- *Making Deep Learning Go Brrrr From First Principles*, Horace He: compute vs memory vs overhead.
- *Efficient Memory Management for LLM Serving with PagedAttention* (the vLLM paper).
- *Fast Inference from Transformers via Speculative Decoding* (Leviathan et al.) for Project 7.
- *Efficient Guided Generation for Large Language Models* (the Outlines paper) for Project 4.
