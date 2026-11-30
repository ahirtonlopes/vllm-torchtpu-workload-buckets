---
title: "Choosing compile buckets for vLLM-TorchTPU: a hands-on guide with a free Colab TPU"
published: false
description: "Why TPUs pad your requests, how to measure what that costs, and how to pick better buckets with 30 lines of Python. Includes the mistake that made my first attempt twice as slow."
tags: tpu, vllm, llm, python
---

When you serve a language model on a TPU, every request is quietly **rounded up** to a fixed size before it runs. A 70-token prompt becomes a 128-token step. Those fixed sizes are called *compile buckets*, and vLLM-TorchTPU picks them for you: 16, 32, 64, and so on up to 2048. Nobody asked what *your* traffic looks like.

In this guide you will measure what those buckets cost on a real TPU, pick better ones with a short optimizer, and see where that goes wrong. Everything runs on a **free Colab TPU v5e-1**, no cloud credits needed.

**What you will learn**

- why a TPU needs buckets at all, and what "padding" costs
- how to time each bucket yourself
- how to choose buckets with dynamic programming
- the mistake that made my first attempt **84% slower**, and the fix
- when custom buckets are worth it, and when they are not

**What you need:** a Google account (for Colab) and basic Python. No TPU experience.

## The plan

![Four steps: measure the step time of each bucket, sample workload step sizes, choose buckets with dynamic programming, serve and compare](https://raw.githubusercontent.com/ahirtonlopes/vllm-torchtpu-workload-buckets/main/docs/img/p2_process.png)

## 1. Why buckets exist

A TPU runs programs compiled by XLA for a *specific tensor shape*. A new shape means a new compilation, which takes seconds to minutes. A server cannot afford that in the middle of a request, so vLLM-TorchTPU compiles a small set of shapes at startup and rounds every scheduler step up to the nearest one.

![A 70-token prompt rounded up to a 128-token bucket, with 58 slots wasted](https://raw.githubusercontent.com/ahirtonlopes/vllm-torchtpu-workload-buckets/main/docs/img/p2_padding_diagram.png)

The trade-off:

| more buckets | fewer buckets |
|---|---|
| less padding per step | more padding per step |
| longer startup, more compile memory | faster startup, less memory |

The default set doubles from 16 to `max_num_batched_tokens`. It does not depend on your workload.

> **Two words you will see a lot.** *Prefill* is the step that reads your whole prompt. *Decode* is each later step that produces one more token. A request is one prefill followed by many decodes.

## 2. Setup

The notebook `notebooks/01_buckets_colab_v5e1.ipynb` does everything below. Open it in Colab, set the runtime to **TPU v5e-1**, and run it in order. It installs `vllm-torchtpu==0.33.0` in a Python 3.12 virtualenv (the server log of my runs showed vLLM engine 0.33.0) and prints the installed versions. I used `Qwen/Qwen3-0.6B`, a small model that starts quickly, with:

```bash
vllm serve Qwen/Qwen3-0.6B --max-model-len 4096 --max-num-batched-tokens 2048 --no-enable-prefix-caching
```

Prompts are random token ids, unique per request, so caching can never help, and each request generates 8 tokens (1 prefill step and 7 decode steps).

Each configuration restarts the server, runs a discarded warm-up, then three repetitions; every number below is the median of the three. Time to first token (TTFT) is measured one request at a time, throughput with 8 requests in flight.

I tested three kinds of traffic, with 60 held-out requests each (the optimizer trains on a different sample):

| workload | prompt length (tokens) |
|---|---|
| chat | short, median about 80 |
| RAG | around 1,400 |
| document extraction | around 1,700 (synthetic, see Limits) |

## 3. Step 1: measure what each bucket costs

Send one prompt that exactly fills each bucket, one at a time, and take the median time to the first token.

![Step time for each default bucket: 6.6 ms at 16 tokens, 8.4 ms at 256, 27.6 ms at 2048](https://raw.githubusercontent.com/ahirtonlopes/vllm-torchtpu-workload-buckets/main/docs/img/p2_bucket_time.png)

This is the key observation. From 16 to 256 tokens the step time moves by under 2 ms. From 256 to 2048 it triples. Counting padded *tokens* overstates the cost of padding in the small range, and that is exactly where short prompts and decode steps live. (The 32 reading sits above the 64 one; I treat it as noise.)

**Checkpoint:** the notebook prints one line per bucket, `bucket 16: 6.6 ms`, ... You should see a flat start and a steep end.

## 4. Step 2: choose buckets with dynamic programming

The idea in plain words: given the cost of each candidate size and a sample of real step sizes, choose K buckets so that the total expected cost is lowest. It is the classic "split a sorted list into K groups" problem.

<details>
<summary>The optimizer (about 25 lines of Python)</summary>

```python
def optimize(lengths, k, cost, step=16, maxb=2048):
    cand = list(range(step, maxb + 1, step)); n = len(cand)
    pref = [0] * (maxb + 1)                     # how many steps are <= each size
    for L in lengths: pref[min(L, maxb)] += 1
    for i in range(1, maxb + 1): pref[i] += pref[i - 1]
    c = [cost(b) for b in cand]
    dp = [[float("inf")] * n for _ in range(k + 1)]
    par = [[-1] * n for _ in range(k + 1)]
    for j in range(n): dp[1][j] = c[j] * pref[cand[j]]
    for kk in range(2, k + 1):
        for j in range(n):
            for i in range(j):
                v = dp[kk - 1][i] + c[j] * (pref[cand[j]] - pref[cand[i]])
                if v < dp[kk][j]: dp[kk][j], par[kk][j] = v, i
    out, j = [], n - 1
    for kk in range(k, 0, -1): out.append(cand[j]); j = par[kk][j]
    return sorted(out)
```

</details>

`cost(b)` is the measured time of Step 1, interpolated between the measured buckets. Pass the result to the server:

```bash
vllm serve Qwen/Qwen3-0.6B ... --compilation-config '{"compile_sizes": [16, 1024, 1232, ...]}'
```

## 5. Step 3: the mistake

My first optimizer only saw **prompt lengths**. For the RAG workload it chose `[928, 1104, 1280, 1424, 1568, 1712, 1856, 2048]`: no small buckets, because no prompt is small. Time to first token improved. Then I looked at total latency.

![Where the time of one RAG request goes: the prompt-only optimizer makes the seven decode steps much slower](https://raw.githubusercontent.com/ahirtonlopes/vllm-torchtpu-workload-buckets/main/docs/img/p2_prefill_decode.png)

![With a prompt-only optimizer, RAG time to first token drops from 25 to 22 ms but total latency rises from 44 to 80 ms](https://raw.githubusercontent.com/ahirtonlopes/vllm-torchtpu-workload-buckets/main/docs/img/p2_decode_trap.png)

Why: after the prompt, every generated token is a decode step with just a few tokens in it, and it is rounded up to the **smallest** bucket. With 928 as the smallest, each decode step cost about 15 ms instead of 7.

**The fix:** train the optimizer on what the server actually schedules. For each request I added 7 decode steps of batch size 4 to the sample. The RAG result now keeps a 16-token bucket:

```
rag  [16, 1024, 1232, 1392, 1536, 1696, 1856, 2048]
doc  [16, 1440, 1536, 1648, 1744, 1840, 1936, 2048]
chat [16, 64, 128, 208, 320, 512, 944, 2048]
```

![The default buckets, the prompt-only buckets and the decode-aware buckets over a sampled RAG workload](https://raw.githubusercontent.com/ahirtonlopes/vllm-torchtpu-workload-buckets/main/docs/img/p2_bucket_sets.png)

The lesson applies beyond TPUs: **optimize the whole request, not just the part you were thinking about.**

## 6. Results

Compared on the RAG workload, against the two built-in options. `TPU_TOKEN_BUCKET_EXTRA=384,768,1536` adds three buckets; `TPU_TOKEN_BUCKET_LINEAR=1` adds four (more on that below).

![RAG results: chosen 8 buckets reach 20.8 ms to first token against 25.3 ms for the default, matching LINEAR with 12 buckets](https://raw.githubusercontent.com/ahirtonlopes/vllm-torchtpu-workload-buckets/main/docs/img/p2_rag_options.png)

| config (buckets) | TTFT ms | latency ms | req/s (8 in flight) | startup s | compile s |
|---|---|---|---|---|---|
| default (8) | 25.3 | 43.5 | 57.3 | 310 | 202 |
| EXTRA (11) | 21.7 | 40.7 | 58.2 | 315 | 261 |
| LINEAR (12) | 21.2 | 39.2 | 59.3 | 340 | 286 |
| **chosen (8)** | **20.8** | 39.8 | 58.6 | 215 | 175 |

- **RAG:** 18% faster to first token and 8.5% lower latency than the default, within noise of LINEAR, with 8 buckets instead of 12. Time-to-first-token ranges across repetitions do not overlap (0.0204 to 0.0211 s against 0.0252 to 0.0254 s).
- **Document extraction:** about 6.6% faster to first token; throughput within noise.
- **Chat:** no difference I can tell apart from run-to-run noise (the default's own throughput varies from 123 to 154 req/s).

### The price of tuning for one workload

![Short chat prompts: 8.7 ms with the default buckets, 14.2 ms with RAG-tuned buckets, 17.8 ms with document-tuned buckets](https://raw.githubusercontent.com/ahirtonlopes/vllm-torchtpu-workload-buckets/main/docs/img/p2_chat_tradeoff.png)

Buckets tuned for long prompts make short prompts land in the smallest large bucket. Throughput on chat fell 17% with the RAG buckets and 29% with the document buckets. If your traffic is mixed, "better for one workload" is a regression for another.

## 7. Should you do this?

- **Your traffic is dominated by one prompt-length range** (a RAG system, a document pipeline): worth trying, and it costs one 45-minute notebook run.
- **Your traffic is mixed, or mostly short:** keep the defaults, or add a few buckets with `TPU_TOKEN_BUCKET_EXTRA` and measure.
- **Always** include decode steps when you optimize, and always re-measure on your own model: my model is tiny and the gains are milliseconds.

## 8. Where the docs and the code disagree

- `TPU_TOKEN_BUCKET_LINEAR=1` is documented as using linear buckets *instead of* the exponential ones. The server log shows `[16, 32, 64, 128, 256, 512, 768, 1024, 1280, 1536, 1792, 2048]`: it **adds** 768, 1280, 1536 and 1792 to the default eight.
- With a user-set `compile_sizes`, the server does not print the `Using token paddings` line it prints otherwise, so you cannot confirm from the log which buckets are active. My padding and latency numbers match the buckets I asked for, but that is indirect evidence.
- I have not filed these upstream; the reproduction steps are the commands above.

## 9. Limits

- **The document distribution is synthetic** (mean 1,700 tokens). Real first pages of Brazilian scientific articles in my companion project have a median near 1,250, so the document-tuned buckets target a different distribution than the real one.
- Step-size distributions are **sampled assumptions**, not traces from a running scheduler, and the decode term (7 steps, batch 4) is also an assumption.
- One small model on one small chip. The compile **memory** cost was not measured, and I have no explanation for why the optimized configurations started faster (185 to 225 s) than the others (310 to 340 s); a compile cache is my guess.
- No XProf profile for this project. The step times come from direct timing.

## 10. Reproduce it

Code, notebook and raw results: https://github.com/ahirtonlopes/vllm-torchtpu-workload-buckets. Open `notebooks/01_buckets_colab_v5e1.ipynb` in Colab with a **TPU v5e-1** runtime and run it top to bottom (about 45 minutes; each configuration restarts the server). Raw results are in `results/`, and `tools/make_figures.py` rebuilds every chart in this article.

## Glossary

- **Compile bucket:** a fixed number of tokens the server is compiled for. Each step is rounded up to the nearest bucket.
- **Padding:** the unused slots in a rounded-up step.
- **Prefill / decode:** reading the prompt / producing each next token.
- **TTFT:** time to first token, how long a user waits before anything appears.
- **XLA:** the compiler that turns the model into a TPU program for one specific shape.

*#TorchTPUSprint*
