<p align="center">
  <img src="assets/hero.gif" alt="KVBits: The 2KB Token" width="100%" />
</p>

<h1 align="center">KVBits: The 2KB Token</h1>

<p align="center">
  <strong>64–128× smaller LLM KV caches.</strong><br />
  Faster than <code>bf16</code> decoding, matching its accuracy across LongBench and 32k RULER.
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.40502"><img src="https://img.shields.io/badge/arXiv-2612.40502-ff2d55.svg" alt="arXiv:2612.40502" /></a>
  <a href="https://huggingface.co/papers/2612.40502"><img src="https://img.shields.io/badge/HF%20Paper-2612.40502-ffd21e.svg" alt="HF Paper" /></a>
  <a href="https://huggingface.co/models?other=kvbits"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Codecs-Hugging%20Face-0a84ff.svg" alt="Hugging Face Codecs" /></a>
  <a href="paper/main.pdf"><img src="https://img.shields.io/badge/Paper-PDF-111110.svg" alt="Paper PDF" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0-66655f.svg" alt="License: MITNC-1.0" /></a>
</p>

Long-context serving is bound by KV-cache memory. In `bf16`, one cached token takes 147 KB on Qwen3-4B and 262 KB on Qwen3-32B, so a 24 GB GPU runs out of memory at four concurrent 32k sequences on Qwen3-4B (two on Llama-3.1-8B) and a 96 GiB GPU at five on Qwen3-32B.

**KVBits** compresses all layers' keys and values for a token into a single shared **2 KB `int4` code** (keeping 4 sink tokens and the 128 most recent tokens exact). A fused CUDA online-softmax kernel attends directly to those codes without unpacking `K`/`V` back to `bf16` or materializing an attention score matrix. Each layer reads only a 768 B cyclic slice of the 2 KB code, keeping memory traffic below `bf16` so decoding runs faster than FlashDecoding. All base model weights stay frozen.

## Results

### Long-Context Accuracy

Evaluated on 8 official LongBench tasks (400 prompts/arm) and 32k free-running RULER (40 prompts/arm):

| Model | Method | Cache / tok | LongBench Avg | 32k RULER |
| :--- | :--- | :---: | :---: | :---: |
| **Qwen3-4B** (36L) | Exact `bf16` | 147.5 KB (1×) | 57.31 (100%) | 87.5% |
| | StreamingLLM (4+444) | 2.06 KB (71×) | 40.19 (70.1%) | — |
| | SnapKV (448 tok) | 2.06 KB (71×) | 54.87 (95.7%) | — |
| | KIVI-2 (`g=32, W=128`) | 27.6 KB (5.3×) | 56.62 (98.8%) | — |
| | **KVBits** | **2.05 KB (72×)** | **56.91 (99.3%)** | **85.0%** (100% NIAH) |
| | **KVBits + SnapKV (50%)** | **1.02 KB (144×)** | **56.95 (99.4%)** | — |
| **Llama-3.1-8B** (32L) | Exact `bf16` | 131.1 KB (1×) | 59.08 (100%) | 82.5% |
| | SnapKV (500 tok) | 2.05 KB (64×) | 57.24 (96.9%) | — |
| | **KVBits** | **2.05 KB (64×)** | **58.39 (98.8%)** | **85.0%** (100% NIAH) |
| | **KVBits + SnapKV (50%)** | **1.02 KB (128×)** | **58.47 (99.0%)** | — |
| **Qwen3-32B** (64L) | Exact `bf16` | 262.1 KB (1×) | 49.33† (100%) | 100.0% |
| | SnapKV (250 tok) | 2.05 KB (128×) | 47.62 (96.5%) | — |
| | **KVBits** | **2.05 KB (128×)** | **49.62† (100.6%)** | **100.0%** (all 4 tasks) |
| | **KVBits + SnapKV (50%)** | **1.02 KB (256×)** | **49.81† (101.0%)** | — |

†Qwen3-32B's lower raw LongBench average affects `bf16` and KVBits equally: official LongBench runs `TriviaQA` and `LCC` untemplated (`use_chat=False`), omitting Qwen3's non-thinking prefix. On the 6 chat-templated tasks, Qwen3-32B averages 54.31 (`bf16`) vs 54.40 (`KVBits`), up from 52.85 on Qwen3-4B.

<details>
<summary>Per-task LongBench breakdown (8 tasks)</summary>

| Model | Method | Qasper | MFQA | HotpotQA | 2Wiki | TriviaQA† | PassR | GovReport | LCC† | Avg |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-4B** | Exact `bf16` | 44.09 | 58.68 | 56.89 | 41.73 | 86.60 | 100.0 | 15.73 | 54.75 | 57.31 |
| | StreamingLLM | 22.19 | 33.24 | 41.40 | 33.88 | 81.78 | 42.0 | 12.81 | 54.23 | 40.19 |
| | SnapKV | 35.04 | 53.90 | 55.94 | 41.01 | 86.60 | 100.0 | 13.65 | 52.83 | 54.87 |
| | KIVI-2 | 41.92 | 54.99 | 58.07 | 41.66 | 86.60 | 98.0 | 16.14 | 55.55 | 56.62 |
| | **KVBits** | 42.60 | 53.88 | 56.77 | 43.35 | 85.27 | 100.0 | 16.02 | 57.36 | **56.91** |
| | **KVBits + SnapKV** | 42.95 | 54.51 | 56.77 | 43.06 | 85.93 | 100.0 | 15.64 | 56.77 | **56.95** |
| **Llama-3.1-8B** | Exact `bf16` | 46.74 | 58.93 | 59.75 | 45.72 | 89.75 | 100.0 | 18.50 | 53.25 | 59.08 |
| | SnapKV | 40.83 | 58.08 | 58.82 | 43.82 | 89.79 | 100.0 | 14.81 | 51.74 | 57.24 |
| | **KVBits** | 43.57 | 56.61 | 59.75 | 43.26 | 89.84 | 100.0 | 17.62 | 56.46 | **58.39** |
| | **KVBits + SnapKV** | 45.00 | 56.69 | 59.75 | 43.26 | 89.77 | 100.0 | 16.83 | 56.44 | **58.47** |
| **Qwen3-32B** | Exact `bf16` | 44.33 | 50.31 | 63.40 | 52.04 | 53.75 | 100.0 | 15.77 | 15.03 | 49.33 |
| | SnapKV | 37.48 | 51.13 | 61.83 | 48.88 | 54.42 | 100.0 | 13.19 | 14.05 | 47.62 |
| | **KVBits** | 44.06 | 53.25 | 63.72 | 49.59 | 56.83 | 100.0 | 15.75 | 13.79 | **49.62** |
| | **KVBits + SnapKV** | 44.07 | 53.45 | 63.66 | 50.75 | 56.83 | 100.0 | 15.55 | 14.17 | **49.81** |

</details>

### 32k Serving Throughput & Capacity

CUDA Graph decode on populated 32k caches, including amortized 16-token block encoding:

| GPU | Model | `bf16` Peak (Max `B`) | KVBits Peak | KVBits Max `B` (Tokens) | Speedup | Batch Gain |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **24 GB L4** | Qwen3-4B | 33.0 tok/s (`B=3`) | **97.9 tok/s** (`B=96`) | **169** (5.41M) | **2.96×** | **56.3×** |
| | Llama-3.1-8B | 13.0 tok/s (`B=1`) | **102.0 tok/s** (`B=75`) | **79** (2.53M) | **7.84×** | **79×** |
| **96 GiB Blackwell** | Qwen3-4B | 277.6 tok/s (`B=19`) | **583.0 tok/s** (`B=1024`) | **1,064** (34.05M) | **2.10×** | **56.0×** |
| | Qwen3-32B | 55.9 tok/s (`B=4`) | **160.3 tok/s** (`B=320`) | **336** (10.75M) | **2.87×** | **84×** |

At matched batch sizes, KVBits is faster than FlashDecoding `bf16` (e.g., `B=1` on L4: 20.8 vs 18.6 tok/s on Qwen3-4B; `B=19` on Blackwell: 399.5 vs 277.6 tok/s in 10.3 GB) and **7.9–9.0× faster** than reconstructing `K`/`V` per layer at the same 2 KB/token footprint. Capacity figures measure steady-state decode; simultaneous prefill can require more memory. See [capacity runs and reproduction instructions](results/capacity/README.md).

## Quick Start

Requires Python ≥ 3.10, PyTorch ≥ 2.5, Triton ≥ 3.0, and Transformers ≥ 4.48.

```bash
pip install -e .
pip install -e ".[eval]"  # optional: LongBench / RULER evaluation
```

`kvbits.KVBitsCache` plugs directly into Hugging Face `model.generate()` with no model patching:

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

Or run from the CLI (accepts a Hugging Face repo ID or local `.pt` file):

```bash
kvbits generate --model Qwen/Qwen3-4B --codec lucianbicsi/kvbits-qwen3-4b --prompt "Summarize this document."
```

## Pretrained Codecs

Folded 2 KB/token codecs hosted on [Hugging Face](https://huggingface.co/models?other=kvbits) and [Release v0.1.0](https://github.com/hashgrid-labs/kvbits/releases/tag/v0.1.0):

| Base Model | Compression | Codec Size | Hugging Face | Direct Download |
| :--- | :---: | :---: | :--- | :---: |
| `Qwen/Qwen3-32B` | 128× | 806.8 MB (1.2%) | [`lucianbicsi/kvbits-qwen3-32b`](https://huggingface.co/lucianbicsi/kvbits-qwen3-32b) | [`.pt`](https://github.com/hashgrid-labs/kvbits/releases/download/v0.1.0/kvbits_qwen3-32b_sector1536_r4096_folded.pt) |
| `Qwen/Qwen3-4B` | 72× | 453.8 MB (5.6%) | [`lucianbicsi/kvbits-qwen3-4b`](https://huggingface.co/lucianbicsi/kvbits-qwen3-4b) | [`.pt`](https://github.com/hashgrid-labs/kvbits/releases/download/v0.1.0/kvbits_qwen3-4b_sector1536_r4096_folded.pt) |
| `meta-llama/Llama-3.1-8B-Instruct` | 64× | 403.4 MB (2.5%) | [`lucianbicsi/kvbits-llama-3.1-8b-instruct`](https://huggingface.co/lucianbicsi/kvbits-llama-3.1-8b-instruct) | [`.pt`](https://github.com/hashgrid-labs/kvbits/releases/download/v0.1.0/kvbits_llama-3.1-8b-instruct_sector1536_r4096_folded.pt) |

## Training & Evaluation

Training the linear encoder and decoder via self-distilled KL healing keeps all LLM weights frozen and takes 3.9–6.4 hours on a single 24 GB L4 (4B–8B) or 2.3 hours on a 96 GiB Blackwell (32B).

### Train and Fold a Codec

```bash
# Stage 1 (1,200 steps @ lr=2e-3) + Stage 2 (2,400 steps @ lr=5e-4)
KVBITS_MODEL=Qwen/Qwen3-4B kvbits train \
  --name sector1536 --steps 1200 --lr 2e-3 --seq-len 4096 --repeat 1024 \
  --r 4096 --r-layer 1536 --global-vars 256 --cyclic --pos-jump --s-pos 36864

KVBITS_MODEL=Qwen/Qwen3-4B kvbits train \
  --name sector1536_long --resume sector1536 --steps 2400 --lr 5e-4 --seq-len 4096 \
  --repeat 1024 --r 4096 --r-layer 1536 --global-vars 256 --cyclic --pos-jump --s-pos 36864

# Fold whitening matrices and scales into a single runtime .pt file
kvbits fold --model Qwen/Qwen3-4B --pair sector1536_long
```

For `meta-llama/Llama-3.1-8B-Instruct` and `Qwen/Qwen3-32B`, use `--seq-len 2048 --repeat 512` (and `--max-prompt 24000` on Llama-3.1-8B LongBench to keep `bf16` prefill within 24 GB).

### Benchmarks & Tests

```bash
# LongBench (--arm bf16 | kvbits | snapkv | kvbits_snapkv)
KVBITS_MODEL=Qwen/Qwen3-4B kvbits eval-longbench --arm kvbits --pair sector1536_long --n 50
KVBITS_MODEL=Qwen/Qwen3-4B kvbits eval-longbench --arm kvbits_snapkv --pair sector1536_long --keep-ratio 0.5 --n 50

# 32k RULER & batched serving throughput
KVBITS_MODEL=Qwen/Qwen3-4B kvbits eval-ruler --pair sector1536_long --ctx 32000 --trials 10
KVBITS_MODEL=Qwen/Qwen3-4B kvbits bench-batch --pair sector1536_long --ctx 32000 --batches 1,2,3,4,8,16,32,64

# Unit tests
python3 tests/test_cache.py           # folded codec, batched cache, KVBits+SnapKV parity
python3 tests/test_decode_kernel.py   # Triton decode kernel vs fp32 reference
python3 tests/test_online.py          # fused CUDA online-softmax decoder verification
```

## Repository Layout

- [`kvbits/`](kvbits/) — Python package: drop-in `KVBitsCache`, codec training/folding, Triton decoder, fused CUDA online-softmax kernel (`_online_cuda.cu`), and CLI.
- [`scripts/`](scripts/) — LongBench, RULER, throughput, and decode-capacity benchmark scripts.
- [`tests/`](tests/) — Unit tests for cache parity, Triton decode kernels, and the fused CUDA online-softmax decoder.
- [`docs/`](docs/) — Technical notes on the fused CUDA online-softmax kernel.
- [`results/`](results/) — Raw JSON evaluation and benchmark logs for the paper.
- [`paper/`](paper/) — LaTeX source (`main.tex`) and compiled PDF (`main.pdf`).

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
