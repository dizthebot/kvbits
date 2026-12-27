<p align="center">
  <img src="assets/hero.gif" alt="KVBits: The 2KB Token" width="100%" />
</p>

<h1 align="center">KVBits: The 2KB Token</h1>

<p align="center">
  <strong>Up to 128× smaller LLM KV caches (256× with SnapKV). Faster than <code>bf16</code> and 98.8–101.0% lossless.</strong><br />
  Up to 169 simultaneous 32k contexts on a 24 GB L4 — and 1,064 (34.05M tokens) on a 96 GiB Blackwell GPU.
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.40502"><img src="https://img.shields.io/badge/arXiv-2612.40502-ff2d55.svg" alt="arXiv:2612.40502" /></a>
  <a href="https://huggingface.co/papers/2612.40502"><img src="https://img.shields.io/badge/HF%20Paper-2612.40502-ffd21e.svg" alt="HF Paper" /></a>
  <a href="https://huggingface.co/models?other=kvbits"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Codecs-Hugging%20Face-0a84ff.svg" alt="Hugging Face Codecs" /></a>
  <a href="paper/main.pdf"><img src="https://img.shields.io/badge/Paper-PDF-111110.svg" alt="Paper PDF" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0-66655f.svg" alt="License: MITNC-1.0" /></a>
</p>

---

Long-context LLM inference is bottlenecked by the KV cache. Storing one token's keys and values in `bf16` takes **147 KB** on Qwen3-4B (36 layers) and **262 KB** on Qwen3-32B (64 layers), so a 24 GB GPU runs out of memory at just four concurrent 32k-token sequences on Qwen3-4B (two on Llama-3.1-8B), and even a 96 GiB GPU runs out of memory at five on Qwen3-32B.

**KVBits** compresses all layers' keys and values of a token **64–128×** into a single shared **2 KB `int4` code** ($r = 4{,}096$ values). A fused CUDA online-softmax kernel attends to it *directly*, never unpacking keys or values back to `bf16` and never materializing an attention score matrix. Each layer reads only a 1,536-coordinate cyclic slice (`g=256` global + `b=1,280` local ring-buffer sector, 768 B), reducing logical cache reads **2.67× below `bf16`** with zero approximation.

---

## Headline Results

### Long-Context Accuracy (Official 8-Task LongBench, 400 prompts/arm & 32k RULER)

| Model | Method | Cache / tok | Qasp | MFQA | Hotp | 2Wiki | Triv† | PassR | GovR | LCC† | LongBench Avg | 32k RULER |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-4B** (36L) | Exact `bf16` | 147.5 KB (1×) | 44.09 | 58.68 | 56.89 | 41.73 | 86.60 | 100.0 | 15.73 | 54.75 | 57.31 (100%) | 87.5% |
| | StreamingLLM (4+444) | 2.06 KB (71×) | 22.19 | 33.24 | 41.40 | 33.88 | 81.78 | 42.0 | 12.81 | 54.23 | 40.19 (70.1%) | — |
| | SnapKV (448 tok) | 2.06 KB (71×) | 35.04 | 53.90 | 55.94 | 41.01 | 86.60 | 100.0 | 13.65 | 52.83 | 54.87 (95.7%) | — |
| | KIVI-2 (`g=32, W=128`) | 27.6 KB (5.3×) | 41.92 | 54.99 | 58.07 | 41.66 | 86.60 | 98.0 | 16.14 | 55.55 | 56.62 (98.8%) | — |
| | **KVBits (2 KB/tok)** | **2.05 KB (72×)** | **42.60** | **53.88** | **56.77** | **43.35** | **85.27** | **100.0** | **16.02** | **57.36** | **56.91 (99.30%)** | **85.0% (100% NIAH)** |
| | **KVBits + SnapKV (50%)** | **1.02 KB (144×)** | **42.95** | **54.51** | **56.77** | **43.06** | **85.93** | **100.0** | **15.64** | **56.77** | **56.95 (99.37%)** | — |
| **Llama-3.1-8B** (32L) | Exact `bf16` | 131.1 KB (1×) | 46.74 | 58.93 | 59.75 | 45.72 | 89.75 | 100.0 | 18.50 | 53.25 | 59.08 (100%) | 82.5% |
| | SnapKV (500 tok) | 2.05 KB (64×) | 40.83 | 58.08 | 58.82 | 43.82 | 89.79 | 100.0 | 14.81 | 51.74 | 57.24 (96.89%) | — |
| | **KVBits (2 KB/tok)** | **2.05 KB (64×)** | **43.57** | **56.61** | **59.75** | **43.26** | **89.84** | **100.0** | **17.62** | **56.46** | **58.39 (98.83%)** | **85.0% (100% NIAH)** |
| | **KVBits + SnapKV (50%)** | **1.02 KB (128×)** | **45.00** | **56.69** | **59.75** | **43.26** | **89.77** | **100.0** | **16.83** | **56.44** | **58.47 (98.97%)** | — |
| **Qwen3-32B** (64L) | Exact `bf16` | 262.1 KB (1×) | 44.33 | 50.31 | 63.40 | 52.04 | 53.75 | 100.0 | 15.77 | 15.03 | 49.33 (100%) | 100.0% |
| | SnapKV (250 tok) | 2.05 KB (128×) | 37.48 | 51.13 | 61.83 | 48.88 | 54.42 | 100.0 | 13.19 | 14.05 | 47.62 (96.53%) | — |
| | **KVBits (2 KB/tok)** | **2.05 KB (128×)** | **44.06** | **53.25** | **63.72** | **49.59** | **56.83** | **100.0** | **15.75** | **13.79** | **49.62 (100.59%)** | **100.0% (100% all 4)** |
| | **KVBits + SnapKV (50%)** | **1.02 KB (256×)** | **44.07** | **53.45** | **63.66** | **50.75** | **56.83** | **100.0** | **15.55** | **14.17** | **49.81 (100.97%)** | — |

*†Following official LongBench, `TriviaQA` and `LCC` run in untemplated completion mode (`use_chat=False`), omitting Qwen3's `<think></think>` non-thinking prefix; on RL-post-trained Qwen3-32B this often elicits `<think>` or code fences on line 1 in both `bf16` and `KVBits` equally (across the 6 chat-templated tasks, Qwen3-32B rises from `52.85` on 4B to `54.31` `bf16` / **`54.40` `KVBits`**).*

### 32k Batched Serving Throughput (CUDA Graph, Incl. Encode)

| GPU | Model | Exact `bf16` FlashDecoding | **KVBits (2 KB/tok)** | Speedup / Capacity |
| :--- | :--- | :--- | :--- | :--- |
| **24 GB L4** (`300 GB/s`) | **Qwen3-4B** | `B=1`: 18.6 tok/s · `B=3`: 33.0 tok/s · `B=4` OOM | `B=1`: 20.8 tok/s · Peak **97.9 tok/s** at `B=96` · **`B=169`**: 95.9 tok/s (23.02 GB) | **2.96×** peak · **56.3×** batch (5.41M tokens) |
| | **Llama-3.1-8B** | `B=1`: 13.0 tok/s · `B=2` OOM | `B=1`: 13.8 tok/s · Peak **102.0 tok/s** at `B=75` · **`B=79`**: 100.8 tok/s (23.14 GB) | **7.84×** peak · **79×** batch (2.53M tokens) |
| **96 GiB Blackwell** (`1.8 TB/s`) | **Qwen3-4B** | `B=1`: 81.0 tok/s · `B=19`: 277.6 tok/s · `B=20` OOM | `B=19`: **399.5 tok/s** (10.25 GB) · Peak **583.0 tok/s** at `B=1024` · **`B=1064`**: 559.2 tok/s (99.39 GB) | **2.10×** peak · **56.0×** batch (**34.05M tokens**) |
| | **Qwen3-32B** | `B=1`: 18.4 tok/s · `B=4`: 55.9 tok/s · `B=5` OOM | `B=5`: 56.9 tok/s (66.95 GB) · Peak **160.3 tok/s** at `B=320` · **`B=336`**: 149.9 tok/s (100.26 GB) | **2.87×** peak · **84×** batch (**10.75M tokens**) |

We timed CUDA Graph replay on populated caches at position 32,000 and included amortized 16-token block encoding for KVBits. Memory is the live PyTorch allocation before capture. Eliminating the $[B, H_q, S]$ score matrix with fused online softmax shrinks decoder buffers 22.7× at `B=160` (from 730.0 MB to 32.2 MB), lifting steady-state decode capacity to **169** requests on Qwen3-4B and **79** on Llama-3.1-8B on a 24 GB L4, and to **1,064** requests on Qwen3-4B (OOM at 1,065) and **336** on 64-layer Qwen3-32B on a 96 GiB RTX PRO 6000 Blackwell. Simultaneous prefill can require more memory. [Capacity runs and reproduction instructions](results/capacity/README.md).

Attending directly in code space is **7.9–9.0× faster** than reconstructing `K`/`V` per layer at the exact same 2 KB/token footprint.

---

## Installation

```bash
pip install -e .
# Optional (for LongBench / RULER / dataset loading):
pip install -e ".[eval]"
```

Requires Python ≥ 3.10, PyTorch ≥ 2.5, Triton ≥ 3.0, and Transformers ≥ 4.48.

---

## Pretrained Codecs ([Hugging Face](https://huggingface.co/models?other=kvbits) · [Release v0.1.0](https://github.com/hashgrid-labs/kvbits/releases/tag/v0.1.0))

Self-contained folded runtime codecs (`r=4096`, `r_layer=1536`, `g=256`, cyclic sector, 3,600-step KL healing, frozen base model weights):

| Base Model | Compression | Codec Size | LongBench (% `bf16`) | Hugging Face Hub | GitHub Release |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `Qwen/Qwen3-32B` | **128× raw (2 KB/tok)** | 806.8 MB (1.2%) | **49.62 (100.59%)** | [`lucianbicsi/kvbits-qwen3-32b`](https://huggingface.co/lucianbicsi/kvbits-qwen3-32b) | [`kvbits_qwen3-32b_sector1536_r4096_folded.pt`](https://github.com/hashgrid-labs/kvbits/releases/download/v0.1.0/kvbits_qwen3-32b_sector1536_r4096_folded.pt) |
| `Qwen/Qwen3-4B` | 72× raw (2 KB/tok) | 453.8 MB (5.6%) | 56.91 (99.30%) | [`lucianbicsi/kvbits-qwen3-4b`](https://huggingface.co/lucianbicsi/kvbits-qwen3-4b) | [`kvbits_qwen3-4b_sector1536_r4096_folded.pt`](https://github.com/hashgrid-labs/kvbits/releases/download/v0.1.0/kvbits_qwen3-4b_sector1536_r4096_folded.pt) |
| `meta-llama/Llama-3.1-8B-Instruct` | 64× raw (2 KB/tok) | 403.4 MB (2.5%) | 58.39 (98.83%) | [`lucianbicsi/kvbits-llama-3.1-8b-instruct`](https://huggingface.co/lucianbicsi/kvbits-llama-3.1-8b-instruct) | [`kvbits_llama-3.1-8b-instruct_sector1536_r4096_folded.pt`](https://github.com/hashgrid-labs/kvbits/releases/download/v0.1.0/kvbits_llama-3.1-8b-instruct_sector1536_r4096_folded.pt) |

---

## Drop-In Hugging Face Usage

`kvbits.KVBitsCache` plugs directly into `transformers` `model.generate()` with zero model patching:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import kvbits

kvbits.register_attention()
codec = kvbits.Codec.from_pretrained("lucianbicsi/kvbits-qwen3-4b", device="cuda")

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-4B", dtype=torch.bfloat16, attn_implementation="kvbits"
).cuda().eval()

ids = tok("Explain rotary positional embeddings in three sentences.", return_tensors="pt").input_ids.cuda()
cache = kvbits.KVBitsCache(codec, max_len=32768)
out = model.generate(ids, max_new_tokens=128, do_sample=False, past_key_values=cache)
print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
```

---

## Training, Folding & Reproducing Paper Results

All LLM weights remain **100% frozen**. Training the lightweight linear encoder and decoder offline by self-distilled KL healing takes **3.9–6.4 hours on a single 24 GB L4** (4B–8B) and **2.3 hours on a single 96 GiB Blackwell** (32B).

```bash
# 1. Train cyclic-sector 2KB codec (3,600 steps: 1,200 @ lr=2e-3 + 2,400 @ lr=5e-4)
KVBITS_MODEL=Qwen/Qwen3-4B kvbits train \
  --name sector1536 --steps 1200 --lr 2e-3 --seq-len 4096 --repeat 1024 \
  --r 4096 --r-layer 1536 --global-vars 256 --cyclic --pos-jump --s-pos 36864

KVBITS_MODEL=Qwen/Qwen3-4B kvbits train \
  --name sector1536_long --resume sector1536 --steps 2400 --lr 5e-4 --seq-len 4096 \
  --repeat 1024 --r 4096 --r-layer 1536 --global-vars 256 --cyclic --pos-jump --s-pos 36864

# 2. Fold whitening matrices + scales into a single runtime codec file
kvbits fold --model Qwen/Qwen3-4B --pair sector1536_long

# 3. Generate from CLI (accepts a Hugging Face repo ID or local .pt path)
kvbits generate --model Qwen/Qwen3-4B --codec lucianbicsi/kvbits-qwen3-4b \
  --prompt "Summarize this document."

# 4. Evaluate LongBench (exact bf16, KVBits, SnapKV, or composed KVBits+SnapKV)
KVBITS_MODEL=Qwen/Qwen3-4B kvbits eval-longbench --arm kvbits --pair sector1536_long --n 50
KVBITS_MODEL=Qwen/Qwen3-4B kvbits eval-longbench --arm kvbits_snapkv --pair sector1536_long --keep-ratio 0.5 --n 50

# 5. Evaluate 32k RULER & 32k batched serving throughput
KVBITS_MODEL=Qwen/Qwen3-4B kvbits eval-ruler --pair sector1536_long --ctx 32000 --trials 10
KVBITS_MODEL=Qwen/Qwen3-4B kvbits bench-batch --pair sector1536_long --ctx 32000 --batches 1,2,3,4,8,16,32,64
```

For `meta-llama/Llama-3.1-8B-Instruct` and `Qwen/Qwen3-32B`, use `--seq-len 2048 --repeat 512` (and `--max-prompt 24000` on Llama-3.1-8B LongBench to keep `bf16` prefill activations within 24 GB).

### Tests

```bash
python3 tests/test_cache.py           # Folded codec parity, batched B=2 cache, KVBits+SnapKV parity
python3 tests/test_decode_kernel.py   # Triton kernel vs fp32 reference across open + cyclic wrapping layers
```

---

## Repository Structure

| Path | Purpose |
| :--- | :--- |
| `kvbits/` | Installable Python package (`cache.py`, `decode_kernel.py`, `cli.py`, `heal.py`, `codes.py`, `calib.py`, `shared.py`, `common.py`) |
| `scripts/` | Paper evaluation and serving benchmarks (`eval_longbench.py`, `eval_suite.py`, `bench_batch.py`, `bench_decode.py`, `genrun.py`) |
| `tests/` | Unit tests for folded codec, batched Hugging Face cache, and Triton decode kernels |
| `assets/` | Hero animation (`hero.gif`) |
| `paper/` | LaTeX source (`main.tex`, `refs.bib`), compiled paper (`main.pdf`), and arXiv bundle (`arxiv_2kb_token.tar.gz`) |
| `results/` | Raw JSON evaluation and benchmark outputs for every table and figure in the paper |

---

## Citation

```bibtex
@article{bicsi2026kvbits,
  title         = {The 2KB Token: Attending Directly to a Shared Cross-Layer KV Cache},
  author        = {Lucian Bicsi},
  journal       = {arXiv preprint arXiv:2612.40502},
  year          = {2026},
  eprint        = {2612.40502},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.40502}
}
```

## License

Licensed under the **MIT + NO CLAUDE License (MITNC-1.0)**. See [LICENSE](LICENSE).
