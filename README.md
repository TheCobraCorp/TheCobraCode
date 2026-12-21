# 🐍 COBRA: Cost-aware Online Balancing through Routing Adjustments

**Maël Cadrot & Henri Jouneau** — EPFL CS-471 (Advanced Multiprocessor Architecture)

## Repository Structure

```text
.
├── cobra.py                  # Readable Python reference implementation of COBRA
├── cobra_triton.py           # 3 fused CUDA-Graph-safe Triton kernels (COBRA v3 + OEA Triton)
├── cobra_vllm_runtime.py     # vLLM 0.17.1 FusedMoE runtime integration
└── sitecustomize.py          # Zero-code-change auto-patch hook via PYTHONPATH
```

## Quickstart with vLLM (`v0.17.1`)

COBRA attaches automatically to vLLM's `FusedMoE` layers via `sitecustomize.py` when this directory is on `PYTHONPATH` (no vLLM source modifications required):

```bash
PYTHONPATH="$(pwd)" \
COBRA_AUTOPATCH=1 \
COBRA_MODE=v3 \
COBRA_NUM_GPUS=4 COBRA_NUM_EXPERTS=256 COBRA_TOP_K=8 COBRA_NUM_LAYERS=40 \
COBRA_K_PROT=2 COBRA_TAU=0.05 COBRA_Q_CONV=0.30 COBRA_USE_CQ=1 \
COBRA_SUB_P9TH=3 \
vllm serve Qwen/Qwen3.5-35B-A3B \
  --dtype bfloat16 \
  --tensor-parallel-size 1 \
  --data-parallel-size 4 \
  --data-parallel-backend mp \
  --enable-expert-parallel \
  --all2all-backend allgather_reducescatter \
  --expert-placement-strategy linear \
  --no-enable-eplb \
  --no-enable-prefix-caching
```

Set `COBRA_AUTOPATCH=0` for the unmodified top-K baseline, or `COBRA_MODE=oea COBRA_OEA_K=3` for our fused Triton EP implementation of OEA.
