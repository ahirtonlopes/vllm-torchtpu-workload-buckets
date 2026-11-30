# Workload-aware compile buckets for vLLM-TorchTPU

TorchTPU Sprint 26H4. vLLM-TorchTPU pads every scheduler step up to a fixed set of compile buckets (16, 32, ..., 2048 by default). This project measures the real step time of each bucket on a free **Colab TPU v5e-1**, picks buckets with a small dynamic-programming optimizer, and compares them with the default and with `TPU_TOKEN_BUCKET_EXTRA` and `TPU_TOKEN_BUCKET_LINEAR`.

Articles (EN and PT): [`docs/devto_p2_en.md`](docs/devto_p2_en.md) (English), [`docs/devto_p2_pt.md`](docs/devto_p2_pt.md) (Portuguese). Dev.to (English): https://dev.to/ahirtonlopes/choosing-compile-buckets-for-vllm-torchtpu-a-hands-on-guide-with-a-free-colab-tpu-25jk. Portuguese version: coming.

**Open in Colab:** [The whole experiment](https://colab.research.google.com/github/ahirtonlopes/vllm-torchtpu-workload-buckets/blob/main/notebooks/01_buckets_colab_v5e1.ipynb)

## Findings (Qwen3-0.6B, v5e-1, median of 3 warm repetitions)

- Bucket step times: 16 tokens 6.6 ms, 256 tokens 8.4 ms, 2048 tokens 27.6 ms. Padding is cheap below about 256 tokens.
- An optimizer that sees only prompt lengths drops the small buckets, and every decode step is then rounded up to a large bucket: total latency about **84% worse** on a RAG-like workload.
- With decode steps in the training sample (`dpd`), 8 chosen buckets matched `TPU_TOKEN_BUCKET_LINEAR` (12 buckets) on RAG: time to first token about 18% lower, latency about 8% lower.
- Buckets tuned for one workload hurt others (RAG-tuned buckets: short chat prompts 63% slower to first token).
- `TPU_TOKEN_BUCKET_LINEAR=1` adds buckets to the defaults; the docs describe it as replacing them. With a user-set `compile_sizes` the server does not log the active buckets.

Caveats: small model on a small chip (differences are milliseconds); step-size distributions are sampled assumptions, not logged traces; the document-extraction distribution is synthetic (mean 1700) while real first pages of the companion project are nearer 1,250 tokens; compile memory was not measured; XProf was not run for this project.

## Layout

| path | what |
|---|---|
| `notebooks/01_buckets_colab_v5e1.ipynb` | the whole experiment on Colab (about 45 minutes) |
| `src/buckets.py` | length sampling, cost model, the O(K n^2) optimizer, replay harness, log parser |
| `src/make_notebook03.py` | generates the notebook |
| `results/buckets_results_v5e1.csv` | per configuration and workload: TTFT, latency, throughput, padding, startup and compile time |
| `results/bucket_times_v5e1.csv` | measured step time per default bucket |
| `docs/` | the two articles (`devto_p2_en.md`, `devto_p2_pt.md`) and their images in `docs/img/` |
| `tools/make_figures.py` | rebuilds the charts in `docs/img/` from `results/` (needs matplotlib and pandas) |
| `tools/make_diagrams.py` | rebuilds the process diagrams in `docs/img/` (needs matplotlib and pandas) |

## Reproduce

Open the notebook on Colab with the runtime set to **TPU v5e-1** and run it in order. Only one server can use the TPU at a time, and each configuration restarts the server (about 3 to 6 minutes each). The notebook installs `vllm-torchtpu==0.33.0` and prints the installed versions. If `/content/data/pages` exists (first-page texts from the [companion extraction project](https://github.com/ahirtonlopes/gemma4-article-metadata-torchtpu)), the document workload uses their real lengths; otherwise it falls back to a synthetic distribution.

## Disclaimer

This is an independent project. It is not affiliated with or endorsed by Google, the vLLM project or SciELO. The optional document workload can use first-page texts from the companion extraction project, which are built from article metadata of SciELO's public ArticleMeta API (CC-BY articles); the SciELO name appears only to say where that data comes from.

## License

Apache-2.0 (see `LICENSE`).

## Citation

Ahirton Lopes, "Workload-Aware Compile Buckets for vLLM-TorchTPU", TorchTPU Sprint 26H4, 2026. #TorchTPUSprint
