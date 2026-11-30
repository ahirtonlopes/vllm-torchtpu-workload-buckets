"""Workload-aware compile buckets for vLLM-TorchTPU: measure, optimize, replay.

Standard library only. Pipeline: sample prompt lengths of three workloads (chat, RAG,
document extraction), measure the step time of each default bucket, pick K buckets by
dynamic programming that minimize the expected step time of a workload, then serve each
bucket set and replay held-out requests (TTFT, latency, throughput, padding waste).
Prompts are random token ids, unique per request, so prefix caching never hits.
"""
from __future__ import annotations

import bisect
import glob
import json
import math
import random
import re
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

MAX_TOK = 2048  # max_num_batched_tokens used in every run


def doc_base_lengths(pages_dir: str | None) -> list[int]:
    """Token estimate of the real first-page prompts from the extraction project (chars/3.2 + prompt)."""
    out = []
    for f in glob.glob(f"{pages_dir}/*.txt") if pages_dir else []:
        out.append(int(len(open(f, encoding="utf-8").read()) / 3.2) + 250)
    return out


def sample_lengths(kind: str, n: int, seed: int, doc_base: list[int] | None = None) -> list[int]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        if kind == "chat":
            x = rng.lognormvariate(math.log(80), 0.9)
        elif kind == "rag":
            x = rng.gauss(1400, 350)
        elif kind == "doc":
            x = (rng.choice(doc_base) * rng.uniform(0.95, 1.05)) if doc_base else rng.gauss(1700, 200)
        else:
            raise ValueError(kind)
        out.append(int(min(max(x, 8), MAX_TOK - 8)))
    return out


def bucket_of(length: int, buckets: list[int]) -> int:
    i = bisect.bisect_left(buckets, length)
    return buckets[min(i, len(buckets) - 1)]


def padding_frac(lengths: list[int], buckets: list[int]) -> float:
    return statistics.mean((bucket_of(L, buckets) - L) / bucket_of(L, buckets) for L in lengths)


def make_cost(measured: dict[int, float]):
    xs = sorted(measured)

    def cost(x: float) -> float:
        if x <= xs[0]:
            return measured[xs[0]]
        if x >= xs[-1]:
            a, b = xs[-2], xs[-1]
            return measured[b] + (x - b) * (measured[b] - measured[a]) / (b - a)
        j = bisect.bisect_left(xs, x)
        a, b = xs[j - 1], xs[j]
        return measured[a] + (x - a) * (measured[b] - measured[a]) / (b - a)

    return cost


def expected_cost(lengths: list[int], buckets: list[int], cost) -> float:
    return statistics.mean(cost(bucket_of(L, buckets)) for L in lengths)


def optimize(lengths: list[int], k: int, cost, step: int = 16, maxb: int = MAX_TOK) -> list[int]:
    """Choose k buckets (multiples of `step`, last = maxb) minimizing expected step time. O(k * n^2)."""
    cand = list(range(step, maxb + 1, step))
    n = len(cand)
    pref = [0] * (maxb + 1)
    for L in lengths:
        pref[min(L, maxb)] += 1
    for i in range(1, maxb + 1):
        pref[i] += pref[i - 1]
    c = [cost(b) for b in cand]
    inf = float("inf")
    dp = [[inf] * n for _ in range(k + 1)]
    par = [[-1] * n for _ in range(k + 1)]
    for j in range(n):
        dp[1][j] = c[j] * pref[cand[j]]
    for kk in range(2, k + 1):
        for j in range(n):
            best, bi = inf, -1
            for i in range(j):
                v = dp[kk - 1][i] + c[j] * (pref[cand[j]] - pref[cand[i]])
                if v < best:
                    best, bi = v, i
            dp[kk][j], par[kk][j] = best, bi
    out, j = [], n - 1
    for kk in range(k, 0, -1):
        out.append(cand[j])
        j = par[kk][j]
    return sorted(out)


# ---- talking to the server --------------------------------------------------------------
def one_request(base: str, model: str, n_tokens: int, rng: random.Random, max_tokens: int = 8) -> dict:
    body = {"model": model, "prompt": [rng.randint(1000, 30000) for _ in range(n_tokens)],
            "max_tokens": max_tokens, "temperature": 0, "ignore_eos": True, "stream": True}
    req = urllib.request.Request(f"{base}/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0, ttft = time.time(), None
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if line.startswith("data:") and line[5:].strip() not in ("", "[DONE]"):
                    evt = json.loads(line[5:])
                    if ttft is None and evt.get("choices") and evt["choices"][0].get("text"):
                        ttft = time.time() - t0
    except Exception as exc:
        return {"error": str(exc)[:200]}
    lat = time.time() - t0
    return {"ttft": ttft if ttft is not None else lat, "latency": lat}


def measure_bucket_times(base: str, model: str, buckets: list[int], reps: int = 7, seed: int = 0) -> dict[int, float]:
    """Median time to first token of a prompt that exactly fills each bucket, one request at a time."""
    rng = random.Random(seed)
    out = {}
    for b in buckets:
        for _ in range(2):  # warmup
            one_request(base, model, b, rng, max_tokens=1)
        vals = [one_request(base, model, b, rng, max_tokens=1).get("ttft") for _ in range(reps)]
        vals = [v for v in vals if v is not None]
        out[b] = statistics.median(vals)
    return out


def _pct(v, q):
    v = sorted(v)
    return round(v[min(len(v) - 1, int(q * len(v)))], 4) if v else None


def replay(base: str, model: str, lengths: list[int], concurrency: int, seed: int = 5) -> dict:
    rng = random.Random(seed)
    jobs = [(L, random.Random(rng.random())) for L in lengths]
    t0 = time.time()
    with ThreadPoolExecutor(concurrency) as ex:
        res = list(ex.map(lambda j: one_request(base, model, j[0], j[1]), jobs))
    wall = time.time() - t0
    ok = [r for r in res if "error" not in r]
    return {"n": len(lengths), "errors": len(res) - len(ok), "concurrency": concurrency,
            "ttft_p50_s": _pct([r["ttft"] for r in ok], 0.5), "ttft_p95_s": _pct([r["ttft"] for r in ok], 0.95),
            "lat_p50_s": _pct([r["latency"] for r in ok], 0.5), "lat_p95_s": _pct([r["latency"] for r in ok], 0.95),
            "req_per_s": round(len(ok) / wall, 3), "wall_s": round(wall, 1)}


def parse_log(path: str) -> dict:
    txt = open(path, errors="replace").read()
    m = re.findall(r"Using token paddings: \[([0-9, ]+)\]", txt)
    paddings = [int(x) for x in m[-1].split(",")] if m else []
    comp = [float(x) for x in re.findall(r"Compilation finished in ([0-9.]+) \[secs\]", txt)]
    return {"paddings": paddings, "n_num_tokens_lines": len(re.findall(r"-- num_tokens: \d+", txt)),
            "compile_s_sum": round(sum(comp), 1), "compile_passes": len(comp)}
