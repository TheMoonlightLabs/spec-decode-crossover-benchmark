# Speculative Decoding Concurrency Crossover Dataset

Empirical benchmark dataset measuring the exact concurrency crossover points where speculative decoding stops paying under real serving load.

Synthesized from:
1. **Zuhal Karadavut (`zuhalsicim/spec-decode-under-load`):** 82 closed-loop `vLLM 0.33.0` runs on NVIDIA A100-SXM4-40GB serving `Qwen3-8B` (BF16 & FP8, loads 1 to 128, MT-Bench & Spider).
2. **0xBakeer (`0xBakeer/Qwen3.8-27B-FP8-on-a-single-DGX-Spark`):** Measured serving runs of `Qwen3.8-27B-FP8` on NVIDIA DGX Spark (GB10 / SM121 Grace Blackwell) comparing MTP, DSpark (`k=7` vs `k=14`), and DFlash2 under concurrency.
3. **Devesh Valluru (`DeveshValluru/vllm-optimization-progression`):** 8-level progressive benchmark on consumer hardware (RTX 4060 Laptop, 8GB VRAM) isolating continuous batching (+1270%), AWQ INT4 (+62%), CUDA graphs (-10% regression on 1.5B), and speculative decoding (-39% to -64% regression due to KV cache memory contention).
4. **tsarihan (`tsarihan/qwen3.8-27b-rtx5090-playbook`):** Pinned hardware findings on consumer Blackwell (RTX 5090, SM120, 32GB GDDR7) serving Qwen3.8-27B in NVFP4 & Q4_K_M GGUF, proving: (a) vLLM 0.26 MTP chunked prefill collapse (>20x slowdown, TTFT 3.1s -> 70.5s for prompts >8K tokens, cutting SWE-bench Pro success from 83% to 42%), and (b) FP4 tensor cores yield 0% single-stream decode speedup due to memory-bandwidth bounds.
5. **tfriedel (`tfriedel/qwen3.6-rtx3090-lab`):** 32 workstation benchmarks across 4x NVIDIA RTX 3090 (24GB GDDR6X, SM86 Ampere) serving Gemma-4-26B-A4B, DiffusionGemma-26B-A4B text diffusion, and Qwen3.8-27B, discovering domain crossover inversion, context acceptance cliffs at 17K tokens, and MTP draft depth scaling limits.
6. **SSHdotCodes (`SSHdotCodes/qwen-3.8-flash-next-pro6000`):** SGLang 0.5.21 kern2 benchmarks on NVIDIA RTX PRO 6000 Blackwell (SM120, 96GB) serving Qwen3.8-Flash-Next-NVFP4 with persistent W4A16 MoE and paired GDN replay, measuring 303.8 tok/s single-stream and 410.0 tok/s at c2 concurrency under a 786K FP8 KV pool.
7. **Varad More (`varad-more/inference-engine-benchmark-system`):** Systematic benchmark on AWS g5.2xlarge (NVIDIA A10G 24GB GDDR6) measuring vLLM and SGLang baseline serving against N-gram and Eagle3 speculative decoding across concurrency ramp levels (`c=1` to `64`), Goodput@SLO, and single-request latency on Llama 3.1 8B, Qwen3 8B, and Gemma 4 E4B.
8. **Knihalani (`Knihalani/quantumInfer`):** Rigorous target-measured benchmark on an 8x NVIDIA B300 SXM6 AC Modal cluster serving `zai-org/GLM-5.3` (FP8 MoE, TP=8), comparing vLLM 0.34.0 native MTP linear chain verification against custom CUDA-graph speculative tree verification (D=3/C=32 suffix chains and D=4/C=8/W=3 truncated vocab trees).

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

### 4. Consumer Blackwell Chunked Prefill Knee (RTX 5090 SM120)
- On Qwen3.8-27B-NVFP4 with vLLM 0.26 MTP:
  - Single-chunk prompts (`<= 8192` tokens) gain **+59% decode speedup** (`k=4`, 95.4 vs 60.0 tok/s).
  - Prompts exceeding 8K tokens (`16,471` context) trigger a **>20x TTFT prefill collapse** (TTFT jumps from 3.1s to 70.5s, prefill speed drops from 5,356 to 240 tok/s).
  - On agentic benchmarks (SWE-bench Pro), this drops instance resolution from **83% (llama.cpp fast4)** to **42% (vLLM NVFP4)** due to catastrophic TTFT timeouts on long repo contexts.
  - FP4 tensor cores yield 0% decode throughput gain (66.4 vs 63.3 tok/s) because single-stream token generation is memory-bandwidth-bound.

### 5. Workstation Ampere (RTX 3090 SM86) & Block Diffusion Crossover Inversion
- **Domain Inversion:** On Gemma-4-26B-A4B, DFlash speculative drafting yields **+39% speedup on code** (179 vs 129 tok/s) but collapses to a **-27% slowdown on narrative text** (95 vs 131 tok/s). In contrast, DiffusionGemma non-autoregressive block text diffusion executes narrative **faster than code** (212 vs 174 tok/s) because the entropy-bound sampler commits 14-19 tokens/step on freeform text but becomes conservative on syntax.
- **Context Acceptance Cliff:** DFlash draft acceptance plunges to 18.5% at 17K tokens, reducing throughput to 55 tok/s. llama.cpp GGUF with `ngram-mod` provides predictable linear throughput across 262K context (130 -> 120 -> 104 tok/s).
- **MTP Depth & Temperature Sensitivity:** On Qwen3.8-27B TP=2, expanding MTP draft steps from `k=3` to `k=4` yields 0% throughput increase (flat at 146 tok/s) because position-4 draft acceptance drops to 16-31%. Sampling at temperature 1.0 reduces draft acceptance length by 18% (2.85 -> 2.34 tokens/step).

### 6. Workstation Blackwell (RTX PRO 6000 96GB) & SGLang W4A16 MoE
- **Fused Kernel Decode Acceleration:** SGLang 0.5.21 kern2 persistent W4A16 MoE with paired GDN replay elevates Qwen3.8-Flash-Next-NVFP4 single-stream decode from **259.4 to 303.8 tok/s** (+17.1%) and step verification from **111.1 to 125.2 verify steps/s** (+12.7%) under a 262K context window.
- **Multi-Stream Scalability:** At `c2` concurrency, aggregate throughput scales to **410.0 tok/s** (209.7 tok/s mean per stream) with zero degradation to the 786K FP8 KV pool.
- **KLD Precision Guarantee:** Routed experts executed with BF16 activations (W4A16) preserve high numerical fidelity, achieving full-vocabulary KLD of **0.0111** against unquantized BF16.

### 7. Cloud Commodity GPU Penalty & Goodput Divergence (AWS A10G 24GB)
- **Negative Speedups Across All Concurrencies:** On commodity cloud instances (AWS g5.2xlarge, A10G 24GB), speculative decoding fails to provide positive throughput gains even at `c1`. On Llama 3.1 8B:
  - Baseline vLLM delivers **101.7 tok/s** peak system throughput across a `c1..64` concurrency ramp.
  - vLLM N-gram (`k=4`) delivers **95.5 tok/s** (0.94x baseline), regressing to 0.86x at `c64` (1,357 vs 1,585 tok/s).
  - vLLM Eagle3 delivers **82.4 tok/s** (0.81x baseline), collapsing to **0.47x at c64** (743 vs 1,585 tok/s) due to Eagle draft head compute and KV cache pool exhaustion.
  - SGLang N-gram delivers **73.1 tok/s** (0.72x of 102.1 tok/s baseline), collapsing to **0.16x at c64** (256 vs 1,564 tok/s).
- **Goodput@SLO Divergence:** Under strict production latency compliance (TTFT <= 100ms, TPOT <= 35ms), SGLang baseline achieves **0.2084 req/s (35.5% pass rate)** vs vLLM baseline **0.0660 req/s (14.5% pass rate)**—a 3.16x advantage for SGLang's RadixAttention scheduler under memory-constrained serving.

### 8. Blackwell Cluster Verification Tax & Kernel Efficiency (8x B300 SXM6 AC)
- **Acceptance is Solved, Verification Latency Dominates:** On `zai-org/GLM-5.3` (FP8 MoE, TP=8) hosted on 8x NVIDIA B300 SXM6 AC:
  - Direct unspeculative target baseline generates **53.9 tok/s** on code (pass latency 18.55ms) and **53.7 tok/s** on chat.
  - Custom speculative tree verification (`quantumInfer` D=3 MTP + C=32 whole-context suffix) achieves higher token acceptance than vLLM (**5.20 vs 5.10 tokens/pass** on code, and **3.70 vs 3.47 tokens/pass** on chat for D=4/C=8/W=3).
  - However, custom tree verification incurs a 3.2x–3.6x pass latency penalty (**31.7ms–35.1ms vs 9.71ms** in vLLM 0.34 native MTP). Consequently, vLLM linear MTP delivers **525.5 tok/s** on code (9.75x speedup over unspeculative baseline) compared to **148.3 tok/s** for custom tree verification (0.28x of vLLM).
  - **Rule:** At frontier GPU cluster scale, token acceptance rate is no longer the bottleneck. Optimized fused kernels, collective communication latency, and linear verification pipeline efficiency dominate aggregate decode throughput.

### 9. Losslessness & Batch Invariance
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
