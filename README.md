# Speculative Decoding Concurrency Crossover Dataset

Empirical benchmark dataset measuring the exact concurrency crossover points where speculative decoding stops paying under real serving load.

Synthesized from:
1. **Zuhal Karadavut (`zuhalsicim/spec-decode-under-load`):** 82 closed-loop `vLLM 0.33.0` runs on NVIDIA A100-SXM4-40GB serving `Qwen3-8B` (BF16 & FP8, loads 1 to 128, MT-Bench & Spider).
2. **0xBakeer (`0xBakeer/Qwen3.8-27B-FP8-on-a-single-DGX-Spark`):** Measured serving runs of `Qwen3.8-27B-FP8` on NVIDIA DGX Spark (GB10 / SM121 Grace Blackwell) comparing MTP, DSpark (`k=7` vs `k=14`), and DFlash2 under concurrency.
3. **Devesh Valluru (`DeveshValluru/vllm-optimization-progression`):** 8-level progressive benchmark on consumer hardware (RTX 4060 Laptop, 8GB VRAM) isolating continuous batching (+1270%), AWQ INT4 (+62%), CUDA graphs (-10% regression on 1.5B), and speculative decoding (-39% to -64% regression due to KV cache memory contention).

---

## Key Empirical Findings

### 1. Acceptance Length Alone Does Not Predict Speedup
- **Standalone `Qwen3-0.6B` (`k = 3`)** achieved the highest token acceptance length in the study (**3.22 tokens/step** on Spider, 0.738 acceptance rate).
- **Yet it slowed down serving across 100% of runs** (0.39x to 0.94x of baseline), ballooning median TTFT at `c1` from 30ms to 130ms. Running 3 forward passes of 28 layers per step costs more compute than 3 accepted tokens save.

### 2. Concurrency Crossover Points
- **EAGLE-3 (`k = 3`)** doubles single-stream throughput on A100 BF16 MT-Bench (**2.03x** at `c1`, 154 tok/s vs 76 tok/s).
- However, as concurrency scales to `c128`, the GPU becomes compute-bound. Every rejected token wastes cycles that other requests need:
  - `k = 5` regresses to **0.75x** at `c128`.
  - `k = 3` regresses to **0.94x** at `c128` (crossover at **~112 requests in flight** on BF16, **~50** under FP8).
  - Short draft `k = 1` continues to beat baseline at saturation (**1.06x** at `c128`, 5,011 vs 4,722 tok/s).

### 3. Grace Blackwell DGX Spark Trade-offs (SM121)
- On Qwen3.8-27B-FP8:
  - `k = 14` wins single-stream interactive latency (**58.5 tok/s**, 7.42x speedup).
  - But `k = 14` gives up **43% of aggregate throughput at c8 concurrency** (119.7 tok/s vs 208.7 tok/s for `k = 7`).
  - **Rule:** Tune `k=14` for interactive agents, `k=7` for fleet throughput.

### 4. Losslessness & Batch Invariance
- Setting `VLLM_BATCH_INVARIANT=1` eliminates 100% of speculative token splits: **1,034 / 1,034** exact token matches on Spider at both `c8` (1.56x speedup) and `c128` (1.03x speedup).

---

## Files in this Dataset

- `spec_decode_crossover.json`: Full structured schema with metadata, hardware specifications, and per-concurrency throughput/latency objects.
- `spec_decode_crossover.csv`: Flat tabular representation for spreadsheet analysis and plotting.

## Verification & Usage

```python
import json

with open("spec_decode_crossover.json") as f:
    data = json.load(f)

for row in data["benchmarks"]:
    print(f"{row['hardware']} | {row['drafter']} (k={row['k']}) | crossover: {row['crossover_concurrency']}")
```
