# Choosing a cheap cloud GPU

*Prices checked December 2026. GPU prices change weekly, so check the provider's page before renting.*

## Short version

- **Project 4 (constrained decoding): you don't need to pay anything.** A 0.5B–1.5B model runs on a
  laptop CPU. For a GPU, use the free tiers of Kaggle or Google Colab.
- **Projects 7 and 1: rent one 24 GB consumer GPU (RTX 3090 or 4090) by the hour.** Expect about
  **$0.20–$0.60 per hour**. Ten to twenty hours of focused work per project is a realistic budget,
  so roughly $5–$15 each (a rough estimate, not a quote).
- **Start with Runpod** for the simplest experience, use **Vast.ai** when you want the lowest price,
  and use **Lambda** when you need a full virtual machine or a big datacenter GPU.

## Free options (good for Project 4 and the primer exercises)

| Option | GPU | Limits |
|---|---|---|
| Kaggle Notebooks | T4 or P100 | Weekly GPU quota shown in your settings (users report ~30 h/week); 12 h sessions |
| Google Colab free | Usually a T4 (not guaranteed) | Up to 12 h sessions, no published quota, idle timeouts |
| Modal Starter | Various, serverless | $30/month free compute credit, code-first |
| Lightning AI free | Varies | One free Studio, 4 h restarts |

## Pay-as-you-go prices (per GPU-hour, on-demand, early December 2026)

| GPU | VRAM | Vast.ai (cheapest / typical) | Runpod Community | Runpod Secure | Lambda |
|---|---|---|---|---|---|
| RTX 3090 | 24 GB | $0.10 / $0.20 | $0.22 | $0.50 | not offered |
| RTX 4090 | 24 GB | $0.24 / $0.53 | $0.34 | $0.89 | not offered |
| A100 | 80 GB | from $0.52 / $1.16 | $1.19–$1.39 | $2.09–$2.19 | $1.99 (40 GB) |
| H100 SXM | 80 GB | $1.73 / $1.92 | $2.69 | $4.39 | $4.89 |

Other providers worth knowing for A100/H100 time: Thunder Compute (A100 80 GB from ~$1.09/h) and
Hyperstack (A100 ~$1.40/h, H100 ~$2.70/h). The big clouds (AWS, Google Cloud) charge 2–4× more
and are not worth it for learning.

## How the three main options differ

**Runpod** (recommended first account)
- Simple web UI with ready-made PyTorch templates; you get a Jupyter notebook or SSH in a minute.
- Billed per second. "Community Cloud" machines are cheaper and hosted by third parties; "Secure
  Cloud" is in vetted datacenters.
- Storage: $0.10/GB/month while running, $0.20/GB/month when the pod is stopped. No data transfer fees.
- Pods are containers, not full VMs, which matters for profiling (see below).

**Vast.ai** (cheapest)
- A marketplace: individual hosts set their own prices, so quality and reliability vary. Check the
  host's reliability score and internet speed before renting.
- Billed per second; $5 minimum deposit.
- Storage keeps billing even when the instance is stopped, at a rate the host sets.

**Lambda** (full VMs, datacenter GPUs)
- Full virtual machines with root access, billed per minute, no egress fees.
- No consumer GPUs, so the cheapest option is more expensive. Useful later for H100/B200 work
  and for Nsight Compute profiling.

## Gotcha for Project 1: profiling permissions

Nsight Compute (`ncu`) needs access to the GPU's hardware performance counters. On many
container-based rentals (including typical Runpod and Vast.ai machines) this access is blocked,
and `ncu` fails with an `ERR_NVGPUCTRPERM` permission error. Before paying for a long session:

1. Rent the cheapest GPU on the provider for 10 minutes.
2. Run `ncu --version` and then profile a tiny script (e.g. a single `torch.matmul`).
3. If you get the permission error, try a full-VM provider such as Lambda instead.

Triton itself, PyTorch's profiler, and simple bandwidth benchmarks work everywhere; only the
detailed counters need this.

## Avoiding surprise bills

- **Stop or terminate the instance as soon as you're done.** An RTX 4090 left on for a weekend
  is ~$15–$40. Set a phone reminder when you start a session.
- **Stopped is not free.** Storage still bills; terminate instances you won't reuse, and keep code
  in GitHub and model weights re-downloadable rather than stored on the instance.
- **Load only small credits at first** ($10–$20) rather than linking a card with auto top-up.
- **Develop locally or on a free tier, rent only to run.** Write and debug code on your laptop
  with a tiny model, then rent a GPU just for the benchmark runs.
- **Use spot / interruptible instances** for benchmarks you can restart; they're often 30–50% cheaper.

## What you need to do

1. Make a Kaggle account and verify your phone number (needed to enable GPUs). Free.
2. Sign up for Runpod and add $10 of credit. Don't rent anything until Project 7.
3. Optional: sign up for Vast.ai ($5 minimum) to compare prices when the time comes.

## Sources

- [Vast.ai vs Runpod vs Lambda, cheapest GPU cloud (Dec 2026), Aliteq](https://aliteq.com/runpod-vs-vast-vs-lambda-cheapest-gpu-cloud)
- [Cheapest Cloud GPUs (December 2026), Thunder Compute](https://www.thundercompute.com/blog/cheapest-cloud-gpu-providers)
- [Free Cloud GPUs in 2026: What Works and What Closed, GPUPerHour](https://gpuperhour.com/blog/free-cloud-gpus-and-credits)
