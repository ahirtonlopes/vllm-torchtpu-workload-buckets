#!/usr/bin/env python3
"""Generate notebooks/01_buckets_colab_v5e1.ipynb from src/buckets.py."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent.parent
cells = []
md = lambda t: cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})
code = lambda t: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                               "source": t.strip("\n").splitlines(True)})

md("""
# Workload-aware compile buckets para vLLM-TorchTPU (Colab TPU v5e-1)

Mede o tempo de passo de cada bucket padrão (16, 32, ..., 2048), escolhe buckets por programação dinâmica para
três cargas (chat, RAG, extração de documentos) e compara com o padrão e com as opções `TPU_TOKEN_BUCKET_EXTRA`
e `TPU_TOKEN_BUCKET_LINEAR`: TTFT, latência, vazão, tempo de partida, tempo de compilação e padding desperdiçado.

**Runtime:** TPU v5e-1. Só um servidor por vez usa o TPU; **não rode junto com outro notebook que use o TPU** (termine um, depois
o outro). Modelo: `Qwen/Qwen3-0.6B` (pequeno, sobe com folga no v5e-1; o efeito dos buckets não depende do modelo).
Cada configuração reinicia o servidor (~5 min); seis configurações levam cerca de uma hora.
""")
md("## 1. Ambiente (pula se o venv do notebook 02 já existe)")
code("""
import os, subprocess
if not os.path.exists("/content/venv/bin/vllm"):
    !pip -q install uv
    !uv venv --python 3.12 /content/venv
    !UV_TORCH_BACKEND=cpu uv pip install --python /content/venv/bin/python vllm-torchtpu==0.33.0 2>&1 | tail -3
os.makedirs("/content/logs", exist_ok=True); os.makedirs("/content/src", exist_ok=True)
print(os.path.exists("/content/venv/bin/vllm"))
!uv pip list --python /content/venv/bin/python 2>/dev/null | grep -iE "^(vllm|torch|xgrammar|libtpu|jax)"
""")
md("## 2. Código")
code("%%writefile /content/src/buckets.py\n" + (root / "src/buckets.py").read_text())
code("""
import os, sys, time, json, subprocess, urllib.request
sys.path.insert(0, "/content/src")
import buckets as B
BASE, MODEL = "http://localhost:8000", "Qwen/Qwen3-0.6B"
BASE_ARGS = ["--max-model-len", "4096", "--max-num-batched-tokens", str(B.MAX_TOK), "--no-enable-prefix-caching"]
_proc = None

def start(extra=(), env_extra=None, log="server.log"):
    global _proc
    stop()
    cmd = ["/content/venv/bin/vllm", "serve", MODEL, "--tensor-parallel-size", "1", "--port", "8000", *BASE_ARGS, *extra]
    env = dict(os.environ, PATH="/content/venv/bin:" + os.environ["PATH"], **(env_extra or {}))
    _proc = subprocess.Popen(cmd, stdout=open(f"/content/logs/{log}", "w"), stderr=subprocess.STDOUT, env=env)

def wait(timeout=1800):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if _proc.poll() is not None:
            return "terminou", _proc.returncode, round(time.time() - t0)
        try:
            urllib.request.urlopen(BASE + "/health", timeout=3); return "pronto", 0, round(time.time() - t0)
        except Exception:
            time.sleep(5)
    return "timeout", -1, round(time.time() - t0)

def stop():
    global _proc
    if _proc is not None and _proc.poll() is None:
        _proc.terminate()
        try: _proc.wait(60)
        except Exception: _proc.kill()
    _proc = None; time.sleep(5)

def tail(log, n=40):
    print(subprocess.run(["tail", "-n", str(n), f"/content/logs/{log}"], capture_output=True, text=True).stdout)
""")

md("""
## 3. As três cargas
Comprimentos de prompt em tokens. Chat: lognormal curta (mediana ~80). RAG: ~1400 ± 350 (contexto recuperado).
Extração de documentos: tamanhos reais das primeiras páginas do projeto 1 se `/content/data/pages` existir, senão
~1700 ± 200. O otimizador vê uma amostra de **treino** (semente 1); a avaliação usa uma amostra **separada** (semente 2).
""")
code("""
import statistics
doc_base = B.doc_base_lengths("/content/data/pages")
print("comprimentos reais de documento:", len(doc_base))
KINDS = ["chat", "rag", "doc"]
train = {k: B.sample_lengths(k, 3000, 1, doc_base) for k in KINDS}
test  = {k: B.sample_lengths(k, 60, 2, doc_base) for k in KINDS}   # 60 requisicoes por carga
for k in KINDS:
    q = statistics.quantiles(train[k], n=10)
    print(k, "mediana", int(statistics.median(train[k])), "p10", int(q[0]), "p90", int(q[-1]))
""")

md("""
## 4. Tempo de passo de cada bucket padrão (medição)
Sobe o servidor com os buckets padrão e mede o tempo até o primeiro token de um prompt que enche exatamente cada
bucket, uma requisição por vez (mediana de 7, após 2 de aquecimento). Também guarda o tempo de partida e o log de
compilação (`Using token paddings`, `-- num_tokens`).
""")
code("""
DEFAULT = [16, 32, 64, 128, 256, 512, 1024, 2048]
start(log="default.log"); status = wait(); print(status)
rows, startup = [], {"default": status[2]}
log_info = {"default": B.parse_log("/content/logs/default.log")}
print(log_info["default"])
measured = B.measure_bucket_times(BASE, MODEL, DEFAULT)
for b, t in measured.items(): print(f"bucket {b:5d}: {t*1000:8.1f} ms")
json.dump({str(k): v for k, v in measured.items()}, open("/content/bucket_times.json", "w"))
cost = B.make_cost(measured)
""")
md("""
## 5. Buckets escolhidos por programação dinâmica (K = 8, mesmo número que o padrão)
Candidatos: múltiplos de 16 até 2048; o último é sempre 2048. O custo de um bucket fora da lista medida é
interpolado linearmente entre os medidos; a rodada seguinte mostra se isso se sustenta no TPU.
""")
code("""
dp = {k: B.optimize(train[k], 8, cost) for k in KINDS}
for k in KINDS:
    print(k, dp[k])
    print("   previsto (ms/passo):", round(B.expected_cost(test[k], DEFAULT, cost)*1000, 1), "->", round(B.expected_cost(test[k], dp[k], cost)*1000, 1),
          "| padding:", round(B.padding_frac(test[k], DEFAULT), 3), "->", round(B.padding_frac(test[k], dp[k]), 3))
""")
md("""
### 5b. Versão que enxerga o decode (`dpd`)
O DP acima só vê o **prefill** (o comprimento do prompt). Mas cada requisição também gera tokens, e cada passo de
decode ocupa o **menor bucket** disponível: se o menor bucket é 928 ou 1440, todo passo de decode custa 15 a 20 ms em
vez de ~7 ms. Na rodada anterior isso apareceu como latência total 2x pior e vazão 25 a 40% menor, mesmo com TTFT
melhor. A versão `dpd` inclui no treino os passos de decode (7 por requisição, lote típico de 4 sob 8 requisições
simultâneas), então o otimizador mantém buckets pequenos quando eles valem a pena.
""")
code("""
DECODE_STEPS, DECODE_BATCH = 7, 4   # max_tokens=8 = 1 prefill + 7 decode; lote tipico de decode sob 8 requisicoes simultaneas
train_d = {k: train[k] + [DECODE_BATCH] * (DECODE_STEPS * len(train[k])) for k in KINDS}
test_d  = {k: test[k]  + [DECODE_BATCH] * (DECODE_STEPS * len(test[k]))  for k in KINDS}
dpd = {k: B.optimize(train_d[k], 8, cost) for k in KINDS}
for k in KINDS:
    print(k, dpd[k])
    print("   passo medio por passo (prefill + decode), ms:", round(B.expected_cost(test_d[k], DEFAULT, cost)*1000, 2),
          "default ->", round(B.expected_cost(test_d[k], dp[k], cost)*1000, 2), "dp (so prefill) ->",
          round(B.expected_cost(test_d[k], dpd[k], cost)*1000, 2), "dpd")
""")

md("""
## 6. Replay em cada configuração
Configurações: `default` (já no ar), `extra` (`TPU_TOKEN_BUCKET_EXTRA=384,768,1536`), `linear`
(`TPU_TOKEN_BUCKET_LINEAR=1`) `dp_rag_prefill` (DP só de prefill, para confirmar o efeito no decode) e uma `dpd_*` por carga (DP com decode, `compile_sizes`). Para cada uma o notebook
confere no log se os buckets são os pedidos. **A sintaxe de linha de comando de `compile_sizes` não está documentada**:
o notebook usa `--compilation-config '{"compile_sizes": [...]}'`; se o servidor recusar, o log mostra o erro e isso
vira um issue de documentação. Cada configuração faz um warm-up descartado e depois 3 repetições de cada replay (mediana), com 1 requisição por vez (TTFT limpo) e com 8 simultâneas (vazão).
""")
code("""
def run_config(name, extra=(), env_extra=None, expect=None, first=False):
    if not first:
        start(extra, env_extra, f"{name}.log"); status = wait(); startup[name] = status[2]
        print(name, status)
        if status[0] != "pronto":
            tail(f"{name}.log", 40); return
    info = B.parse_log(f"/content/logs/{name}.log"); log_info[name] = info
    print(name, "buckets no log:", info["paddings"], "| compilacao:", info["compile_s_sum"], "s em", info["compile_passes"], "passes")
    if expect and info["paddings"] != expect:
        print("ATENCAO: buckets no log diferem do pedido:", expect)
    for ln in open(f"/content/logs/{name}.log", errors="replace"):
        if any(t in ln.lower() for t in ("compile_sizes", "token paddings", "num_tokens_paddings")):
            print("   log:", ln.strip()[:200])
    if expect and info["paddings"] != expect:
        print("ATENCAO: buckets no log diferem do pedido:", expect)
    buckets = info["paddings"] or expect or DEFAULT
    # warm-up identico a medicao, descartado: todas as configs sao medidas aquecidas
    # (o servidor "default" ja vem aquecido da secao 4; os outros nao, e isso distorce p95 e vazao)
    for kind in KINDS:
        B.replay(BASE, MODEL, test[kind], 1); B.replay(BASE, MODEL, test[kind], 8)
    REPS = 3
    med = lambda key, xs: round(statistics.median(x[key] for x in xs), 4)
    for kind in KINDS:
        seqs = [B.replay(BASE, MODEL, test[kind], 1, seed=5 + r) for r in range(REPS)]
        cons = [B.replay(BASE, MODEL, test[kind], 8, seed=5 + r) for r in range(REPS)]
        rows.append({"config": name, "workload": kind, "n_buckets": len(buckets), "startup_s": startup[name],
                     "compile_s": info["compile_s_sum"], "padding_frac": round(B.padding_frac(test[kind], buckets), 3),
                     "ttft_p50_s": med("ttft_p50_s", seqs), "ttft_p95_s": med("ttft_p95_s", seqs),
                     "ttft_p50_reps": [x["ttft_p50_s"] for x in seqs], "lat_p50_s": med("lat_p50_s", seqs),
                     "req_per_s_c8": med("req_per_s", cons), "req_per_s_reps": [x["req_per_s"] for x in cons],
                     "errors": sum(x["errors"] for x in seqs + cons)})
        print("  ", rows[-1])

run_config("default", first=True)   # servidor da secao 4 ainda no ar
""")
code("""
cc = lambda sizes: ["--compilation-config", json.dumps({"compile_sizes": sizes})]
run_config("extra",  env_extra={"TPU_TOKEN_BUCKET_EXTRA": "384,768,1536"})
run_config("linear", env_extra={"TPU_TOKEN_BUCKET_LINEAR": "1"})
""")
code("""
run_config("dp_rag_prefill", extra=cc(dp["rag"]), expect=dp["rag"])   # so prefill: confirma o efeito no decode
for kind in KINDS:
    run_config(f"dpd_{kind}", extra=cc(dpd[kind]), expect=dpd[kind])
stop()
""")

md("## 7. Resultados")
code("""
import pandas as pd
df = pd.DataFrame(rows)
df.to_csv("/content/buckets_results.csv", index=False)
pd.DataFrame([{"bucket": b, "step_ms": round(t * 1000, 1)} for b, t in measured.items()]).to_csv("/content/bucket_times.csv", index=False)
df
""")
code("""
from google.colab import files
files.download("/content/buckets_results.csv"); files.download("/content/bucket_times.csv")
""")
md("""
## O que registrar
Tempo por bucket (tabela da seção 4), buckets escolhidos, a tabela de resultados, e **tudo que não bateu**: bucket
pedido x bucket no log, sintaxe de `compile_sizes` que o servidor recusou, e o comportamento de
`TPU_TOKEN_BUCKET_LINEAR` (a documentação diz "em vez de", o código adiciona). Memória de compilação não é medida aqui.
""")

nb = {"cells": cells, "metadata": {"accelerator": "TPU", "colab": {"provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
out = root / "notebooks" / "01_buckets_colab_v5e1.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print("wrote", out, len(cells), "cells")
