# Fused CUDA decode capacity on a 24 GB NVIDIA L4

Each request starts with 32,000 cached tokens. Both models use bf16 weights,
the sector1536_long codec and the fused CUDA decoder. Each probe builds a
synthetic cache, warms up the model, captures and replays one decode step
and encodes an evicted block. Prefilling an entire batch may need more memory.

| Model | Sweep | Isolated success | Isolated OOM | Before capture (GB) | Peak allocated (GB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-4B | 163–170 | 169 | 170 | 23.02 | 23.266 |
| Llama-3.1-8B-Instruct | 76–80 | 79 | 80 | 23.14 | 23.256 |

The sweep increments the batch by one. Separate processes repeat the last
success and the first failure. A third process times the successful endpoint
with the same 20-replay protocol as the main sweep, including amortized encode.
Both failures occurred during graph capture or replay.

Memory is measured in decimal GB. The pre-capture reading includes the benchmark's
96 MiB L2 flush buffer. Peak allocation includes graph capture, decode and
encoding. Both exclude allocations outside PyTorch's allocator.

Run with local models and folded codecs, using a fresh directory per run.

```sh
KVBITS_MODEL=Qwen3-4B PYTHONPATH=. python scripts/bench_capacity.py --online --start 163 --stop 174 --output-dir /tmp/qwen-capacity
KVBITS_MODEL=Llama-3.1-8B-Instruct PYTHONPATH=. python scripts/bench_capacity.py --online --start 76 --stop 84 --output-dir /tmp/llama-capacity
```

## Fused CUDA decode capacity on a 96 GiB NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 1.8 TB/s)

Using the same 32,000-token CUDA-graphed decode + amortized 16-token encode protocol on a single 96 GiB (`102.04` decimal GB) RTX PRO 6000 Blackwell Server Edition (`g7e.2xlarge`):

| Model | Sweep / Endpoint | Isolated success | Isolated OOM | Before capture (GB) | Peak allocated (GB) | Throughput at limit |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-4B (`Qwen3-4B-blackwell96/`) | 1035–1076 | **1064** (34.05M tok) | 1065 | 99.39 | 100.934 | 559.2 tok/s (583.0 peak @ `B=1024`) |
| Qwen3-32B (`../Qwen3-32B/bench_batch_sector1536_long_S32000.json`) | stepped to 352 | **336** (10.75M tok) | 352 | 100.26 | 100.869 | 149.9 tok/s (160.3 peak @ `B=320`) |

Exact `bf16` FlashDecoding runs out of memory at `B=20` on Qwen3-4B (max `B=19`: 277.6 tok/s, 97.84 GB) and at `B=5` on Qwen3-32B (max `B=4`: 55.9 tok/s, 99.20 GB).

[Previous two-pass measurements](../two-pass/capacity/README.md) · [Throughput runs](../online/README.md)
