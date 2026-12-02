# q4u32 / q4u32w: fitted-step Q4_0 KV cache and sliding hot window

Status: Stage 1 implemented, Stage 2 design draft.

This document describes the two stages of the port from Strata into a clean
baseline of ggml-org/llama.cpp:

- Stage 1 `q4u32`: a Q4_0 KV writer that keeps the 18-byte `block_q4_0`
  layout and refits the block scale with one least-squares pass.
- Stage 2 `q4u32w`: keep a configurable recent window at higher precision and
  write older 32-token blocks with the Stage 1 writer.

Stage 1 does not change the KV cache architecture. Stage 2 does, so the two
are separate commits.

## Stage 1: fitted-step Q4_0 writer

### Layout

The block is the unmodified `block_q4_0`:

```
struct block_q4_0 {
    ggml_half d;      // scale, 2 bytes
    uint8_t   qs[16]; // 32 nibbles, 2 values per byte
};                    // 18 bytes, 4.5 bits per weight
```

`sizeof(block_q4_0)` stays 18. No extra tensor, no new ggml type, no new
attention kernel. The reader is the stock q4_0 reader, so every existing
flash-attention path (HIP WMMA gfx1200/gfx1201, Vulkan, CUDA, CPU) keeps
working.

Code order matches the stock reader: `qs[j]` low nibble is element `j`,
high nibble is element `j + 16`.

### Encoder

Per block of 32 floats `x`:

1. Find the signed value with the largest magnitude. Ties go to the larger
   value.

   ```
   mval = argmax_{over ties, larger value} |x[j]|
   d    = mval / -8
   ```

   The negative sign puts `mval` at nibble 0 (`code 0` reads back as
   `-8*d == mval`), so the largest magnitude always fits the grid.

2. Quantize with `d` and collect the signed levels `l = code - 8`:

   ```
   q = trunc(x[j]/d + 8.5)          // 0 .. 15 after clamping
   l = q - 8                        // -8 .. 7
   ```

   `+ 8.5` with truncation is round-to-nearest with ties away from zero for
   the shift into unsigned codes.

3. One least-squares pass over the assigned levels:

   ```
   d_ls = sum(l[j] * x[j]) / sum(l[j] * l[j])
   ```

   Accept it only if `d_ls != 0`, `d_ls` is not NaN, and `sign(d_ls) ==
   sign(d)`. Otherwise stop.

4. Repeat step 2 and 3 on the codes produced by `d_ls` until the fp16 scale
   stops moving, at most 4 candidates in total. Stop earlier when the fit is
   invalid or the same fp16 scale comes back.

5. Score every candidate by the squared error of the values the reader will
   see, including the clipping at `-8d` and `7d`, and keep the smallest. The
   max-value scale is always one of the candidates, so a block never ends up
   worse than stock q4_0.

Constant summary:

| symbol | value | note |
| --- | --- | --- |
| block size | 32 | `QK4_0` |
| levels | `-8 .. 7` | `code - 8` |
| grid step | `d = mval / -8` | largest magnitude on the grid |
| rounding | `trunc(x/d + 8.5)` | nearest, ties up |
| refit | `sum(l*x) / sum(l*l)` | repeated on its own codes |
| candidates | at most 4 | max-value scale plus refits |
| selection | smallest fp16 SSE | never worse than stock |
| scale store | `fp16` | same as stock q4_0 |

Because the error includes the clipping term, the fit may pick a step that
truncates the largest magnitude value when that lowers the error for the whole
block. That is the same trade-off as MSE-optimal clipping in weight PTQ, and
it is why the selection matters: a refit without the clip term can look good on
paper and be worse in practice.

`GGML_Q4_0_LS_STOCK=0` drops the max-value candidate, for A/B runs of the
selection only. The default keeps it.

### Why it helps

For a fixed code assignment, `sum(l*x)/sum(l*l)` is the scale that minimizes
`sum (x - d*l)^2`. The max-magnitude scale is chosen so the peak fits, which
inflates the step for blocks with one outlier. The refit pulls the step back
to the least-squares optimum and keeps the codes, so the block layout and the
decoder stay untouched.

One pass leaves a gap: the refitted step changes which codes are assigned, so
the true error at the fitted step is not the error that was minimized. Two to
four passes close that gap, and scoring the candidates by the error the reader
actually sees (including clipping) closes the rest. Measured on synthetic
KV-like blocks the block SSE drops 3.8 % versus stock q4_0, and the per-block
selection guarantees that no block regresses.

### Selection and fallback

- New `llama_context_params.kv_q4_ls` (and `--kv-q4-ls` / `LLAMA_ARG_KV_Q4_LS`).
- `llama_kv_cache::set_q4_ls()` sets a flag on the graph nodes that write the
  cache: `set_rows` for `cpy_k`/`cpy_v` and `cpy` for the K shift.
- The node carries `GGML_TENSOR_FLAG_Q4_0_LS` (`ggml.h`). The CPU and CUDA/HIP
  writers check it. Any other backend ignores it and writes stock q4_0, which
  is still valid because the layout is identical.
- The flag is only ever set on cache write nodes, never on the cache tensors.

When `kv_q4_ls` is false, no flag is set, no code path changes, and the output
is bit-identical to unmodified master.

### Prior art

The least-squares scale refit itself is not new. `ik_llama.cpp` merged the same
idea for the Q4_0 KV cache in March 2026:

- [PR #1547, "Even better Q4_0 KV cache"](https://github.com/ikawrakow/ik_llama.cpp/pull/1547)
  computes `d = sum(q*x)/sum(q*q)` during quantization: a single least-squares
  pass, the same starting point used here. Reported 8K-context PPL deltas:
  LLaMA-3.1-70B 2.26 % -> 1.10 %, GLM-4.5-AIR 0.86 % -> -0.29 %.
- [PR #1556](https://github.com/ikawrakow/ik_llama.cpp/pull/1556) is the CPU
  version. The same method was already in use for Q6_0 and was later added for
  Q5_0.

This version goes further in two ways: it repeats the fit on its own codes
until it settles and scores the candidates by the error the reader sees,
including clipping, so a block never regresses; and it reports the effect as
KLD with an expected-shortfall tail, not only as PPL.

Upstream ggml-org/llama.cpp has no equivalent at the time of writing, so Stage
1 is a port of a known technique into upstream with the extra properties this
document describes (per-node flag, stock layout, exact opt-out). It should be
presented as such, not as a new algorithm.

TurboQuant (ICLR 2026) works on a different axis (random rotation plus
per-coordinate Lloyd-Max) and does not touch the scale fit. The vLLM study of
May 2026 found no accuracy advantage over FP8 KV and throughput regressions,
so it is not a useful baseline here.

### Why the tail matters (expected shortfall)

A quantile says where the tail starts, not how bad it is. Two quantizations can
have the same p99.9 and very different damage if one of them has a heavier tail.
The expected shortfall (ES, conditional VaR) averages the tail:

```
ES_alpha(L) = 1/(1-alpha) * integral_alpha^1 F^-1(u) du
```

Empirically, the mean of the worst `ceil((1-alpha)*n)` values. ES is coherent
and convex (Rockafellar and Uryasev 2000; Acerbi and Tasche 2002), which is why
it can be used as an objective, not only as a report. `llama-perplexity
--kl-divergence` now prints `ES 99.0%` and `ES 99.9%` next to the percentiles.

No published work uses ES to steer LLM quantization. Current practice is:

| work | signal | use |
| --- | --- | --- |
| llama.cpp / ik_llama.cpp KLD tool | mean, median, percentiles, max | report |
| [KLQ](https://github.com/BalSob107/KLQ) | measured mean KL per direction | bit allocation |
| [TAQ-KL](https://arxiv.org/html/2511.06516v2) | expected KL per layer | 8-bit for top-K layers |
| [ARQ](https://arxiv.org/html/2410.24214v3) | KL divergence | clipping threshold |
| [MixQuant](https://arxiv.org/html/2607.23047v1) | distortion + tail penalty | budget spread across modules |
| [Statistically-Lossless](https://arxiv.org/html/2605.02404v2) | KL and expected acceptance rate | lossless bitwidth search |
| [Accuracy is Not Enough](https://arxiv.org/html/2609.07664) | KL, JSD, TVD, flip rate | evaluation |
| [Asymmetric Harms](https://arxiv.org/html/2608.19670) | subgroup/tail accuracy | evaluation |

Every allocation signal above is a mean or a per-layer expectation. Tail risk
appears in LLM *alignment* (quantile alignment, NeurIPS 2025) and in robust
quantization bounds, but not as a quantization objective. That leaves the gap
this project can fill: ES99/ES99.9 as a comparison metric for KV quantization,
and later as the cost function for per-layer or per-head bit allocation.

Two caveats for the measurements. ES99.9 uses only 0.1 % of the positions, so
at 128K with 65535 positions it averages 66 values and needs a bootstrap
interval before it is used to rank close variants. And ES is not elicitable on
its own, only jointly with VaR (Fissler and Ziegel 2016); that matters for
fitting an allocator, not for reporting.

### Interaction with the Hadamard rotation

Upstream rotates K and V with `prism.hadamard` when the cache type is
quantized and `head_dim % 64 == 0`. The rotation happens before the cache
write, so the writer sees rotated rows. Nothing in Stage 1 depends on that;
the writer works on any 32-value block.

### Known gaps

- The pooled indexer keys of the k-pool models (glm5-next, qwen4exp) are
  written by `kpool_access::scatter_pooled` without the flag, so those rows
  keep stock q4_0 while the per-token rows use the fitted writer. Fixing it
  needs the flag carried through `llama_memory_hybrid_idx_context`; there is
  no test model for it in this setup, so it is deferred and documented.
- `llama-bench` has its own argument parser and cannot enable the option, so
  throughput A/B needs a patched build or `llama-perplexity`. The perf numbers
  in this document were taken with a local one-line patch to
  `llama-bench` that sets `cparams.kv_q4_ls` from an environment variable; the
  patch is not part of the branch.

## Stage 2: sliding hot window (`q4u32w`)

Design draft. Configurable with `--kv-window W`, `W` a multiple of 32, `0`
disables it (default). Small windows are expected to pay off more than large
ones, so the benchmark matrix includes 256/512/1024/2048/4096.

Semantics:

- Tokens newer than `W` live in the hot pool at a higher precision
  (f16 or q8_0, selectable independently).
- When a 32-token aligned block leaves the hot window, its rows are written to
  the cold pool with the Stage 1 writer. The block boundary must be 32-token
  aligned so a cold block never mixes in hot rows.
- Attention reads both pools; a cold block is read as q4_0, a hot block at the
  hot precision. Either one attention call with two descriptor ranges or two
  calls merged by log-sum-exp, depending on what the kernel supports.

Constraints to resolve before implementation:

- Upstream has no two-pool attention. The LSE merge is the main cost, and the
  first implementation should restrict to the backends that support it.
- Cache state save/load and context shift need to handle the two pools.
- `llama_state_seq` snapshots cannot represent a partially compressed cache, so
  windowed state must either refuse snapshots (as Strata does) or rebuild the
  hot pool.

Strata's reference numbers for 128K context with 256 recent + 64 sink f16
cells: mean KLD 0.078700 (`q4u32`) versus 0.069493 (`q4u32w`). The task window
`W` is much larger, so expect a smaller gain.

## Measurement protocol

Hardware: AMD Radeon RX 9060 XT (gfx1200, 16 GB), ROCm 7.2, Windows 11.

Test model: `Qwen3.5-4B.Q4_0.gguf` (4.21 B params, Q4_0 weights).
`qwen35` is a hybrid architecture: 32 layers, a full-attention layer every
4th layer (8 KV layers), 24 SSM layers, 16 Q heads, 4 KV heads, head dim 256.
The KV cache therefore only covers 8 layers:

```
per token: 8 layers * 2 (K,V) * 4 heads * 256 = 16384 elements
f16   : 32768 B/token -> 4.0 GiB at 128K
q8_0  : ~17408 B/token -> 2.1 GiB at 128K
q4_0  :  9216 B/token -> 1.1 GiB at 128K
```

q4u32 has exactly the q4_0 footprint, so its payoff is quality (KLD at the
same size), not VRAM.

Quality data: wikitext-2-raw-v1 test split (`wiki.test.raw`).

Speed and memory with `llama-bench` at 4096/32768/131072 context, decoding and
prefill, peak VRAM sampled during the run (`Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory`).

| config | K cache | V cache |
| --- | --- | --- |
| f16 | f16 | f16 |
| q8_0 | q8_0 | q8_0 |
| q4_0 stock | q4_0 | q4_0 |
| q4u32 | q4_0 + `--kv-q4-ls` | q4_0 + `--kv-q4-ls` |
| q4u32w W=256..4096 | hot f16 + cold q4u32 | same |

Quality with `llama-perplexity --kl-divergence` at 16K/32K/128K: PPL, mean
KLD, median KLD, the 99.9 % quantile and the expected shortfall of the KLD
tail. Analysis with `scripts/kld-report.py`.

A quantile only gives the threshold of the tail, not how bad the values above
it are. The expected shortfall (ES, also conditional VaR) averages the tail:

```
ES_alpha(L) = 1/(1-alpha) * integral_alpha^1 F^-1(u) du
```

Empirically it is the mean of the worst `ceil((1-alpha)*n)` positions, so
`ES 99 %` is the mean KL of the worst 1 % of token positions and `ES 99.9 %`
of the worst 0.1 %. ES is coherent (monotone, subadditive, positively
homogeneous, translation invariant), so it reacts to the severity of extreme
errors even when their frequency and the quantile do not move. This matters
here because mean KLD can stay flat while the shape of the tail changes
(Rockafellar and Uryasev 2000, Acerbi and Tasche 2002).
`llama-perplexity --kl-divergence` prints both values next to the percentiles.

## Results (Stage 1)

Hardware and model as above. `llama-bench -fa 1 -r 3`, one process per
configuration and context size, `pp` and `tg` measured in separate runs.
Numbers are `t/s`.

Tool change for the long-context runs: `llama-perplexity --kl-divergence` used
to keep the logits of a whole chunk in memory and, when a chunk needs more than
one batch, reserve `n_ctx * n_vocab` floats for them. At 128K with a 248320
vocabulary that is 121 GiB reserved plus 61 GiB of actual logits plus 30 GiB of
base log-probs, which only runs while swapping. The tool now compares each
batch right after decoding it and reads only that batch of base log-probs, so
the run stays within a few GB. The reference run that writes the log-probs file
uses the same per-batch path, which matters for vocabularies above 250k: at
128K it used to reserve 137 GiB and then need another 68 GiB for the uint16
copy, and now it stays at about 1 GB. The numbers are unchanged: a q4_0 run at
16K gives bit-identical KLD with both versions, and a generated logits file is
byte-identical (SHA256).

Throughput:

| config | pp4096 | pp32768 | pp131072 | tg128 @ 4096 | tg128 @ 32768 | tg128 @ 131072 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| f16 / f16 | 4278.4 | 3299.2 | 1791.2 | 87.5 | 68.2 | 39.9 |
| q8_0 / q8_0 | 4227.9 | 3197.6 | 1737.1 | 88.9 | 75.2 | 42.8 |
| q4_0 / q4_0 | 4225.3 | 3205.2 | 1748.1 | 87.8 | 76.3 | 43.3 |
| q4_1 / q4_1 | 4224.8 | 3175.4 | 1726.8 | 89.0 | 76.2 | 47.4 |
| q4u32 / q4u32 | 4206.4 | 3199.6 | 1745.2 | 85.6 | 76.2 | 43.6 |

Peak VRAM during the run (MiB, maximum of the pp and tg runs):

| config | 4096 | 32768 | 131072 |
| --- | ---: | ---: | ---: |
| f16 / f16 | 3346.8 | 4272.8 | 7447.9 |
| q8_0 / q8_0 | 3283.0 | 3788.1 | 5588.1 |
| q4_0 / q4_0 | 3249.0 | 3529.6 | 4559.6 |
| q4_1 / q4_1 | 3253.3 | 3561.8 | 4688.3 |
| q4u32 / q4u32 | 3249.0 | 3529.6 | 4559.6 |

q4u32 matches q4_0 to the MiB, which is the expected outcome of keeping the
18-byte layout. At 128K f16 saves 2888 MiB over q4_0 and q8_0 saves 1860 MiB.

Writer cost, measured three ways:

- `test-backend-ops perf -o SET_ROWS` (f32 to q4_0, 4 MiB of rows, RX 9060 XT):
  25.2 microseconds with the stock writer, 45.1 with the fitted one.
- End-to-end prefill on the GPU: three alternating A/B rounds at 4096 give
  4211 t/s for q4_0 and 4203 t/s for q4u32 (-0.2 %), while the rounds drift by
  0.7 %, so the writer is below the noise.
- CPU prefill, two rounds: 813 vs 799 t/s at 512 and 828 vs 814 t/s at 4096,
  a consistent -1.7 %.

Token generation is about 1 % lower at 4K (85.6 vs 86.5 t/s, mean of two
5-repetition runs) and indistinguishable at 32K and 128K, where the per-step
write is a smaller share of the step.

q4_1 needs 20-byte blocks and therefore 11 % more KV: 128 MiB more at 128K on
this model. Its prefill is about 1 % slower than q4_0 and its decode is
comparable. One gotcha: `q4_1-q4_1` is not in the default
`GGML_CUDA_FA_QUANTS` set, so without adding it the attention kernel converts
K/V to f16 on every call and decode drops by about half at long context
(22.6 instead of 47.4 t/s at 128K on this GPU). All q4_1 numbers here are with
the kernel compiled.

Quality on wikitext-2 (1 chunk, `-c` = context, `--kl-divergence` against an
f16/f16 base):

| ctx | config | PPL | mean KLD | median KLD | 99.9 % KLD | ES 99 % | ES 99.9 % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16384 | q8_0 | 4.895 | 0.000581 | 0.000249 | 0.0157 | 0.0163 | 0.0957 |
| 16384 | q4_0 | 4.895 | 0.003896 | 0.001563 | 0.1507 | 0.0951 | 0.4395 |
| 16384 | q4u32 | 4.895 | 0.003013 | 0.001421 | 0.0764 | 0.0477 | 0.1367 |
| 32768 | q8_0 | 8.036 | 0.000563 | 0.000375 | 0.0093 | 0.0072 | 0.0258 |
| 32768 | q4_0 | 8.036 | 0.003556 | 0.002139 | 0.0663 | 0.0430 | 0.1135 |
| 32768 | q4u32 | 8.036 | 0.003182 | 0.001979 | 0.0520 | 0.0367 | 0.0912 |
| 131072 | q8_0 | 6.790 | 0.000998 | 0.000564 | 0.0260 | 0.0166 | 0.0571 |
| 131072 | q4_0 | 6.790 | 0.004024 | 0.002171 | 0.0925 | 0.0593 | 0.1732 |
| 131072 | q4u32 | 6.790 | 0.003639 | 0.002023 | 0.0825 | 0.0515 | 0.1447 |

Relative to stock q4_0:

| ctx | mean | median | 99.9 % | ES 99 % | ES 99.9 % |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16384 | -22.7 % | -9.1 % | -49.3 % | -49.8 % | -68.9 % |
| 32768 | -10.5 % | -7.5 % | -21.6 % | -14.6 % | -19.6 % |
| 131072 | -9.6 % | -6.8 % | -10.8 % | -13.1 % | -16.4 % |

The tail gain is largest at 16K and shrinks with context. This is expected: at
long context the per-position KLD is dominated by how many cached rows take
part in attention, so one badly quantized block matters less. ES99.9 is the
most sensitive metric at 16K and the least stable one at long context (66
values at 128K), so the ranking at 32K/128K should be read with the mean and
ES99.

Keeping the max-value candidate as a competitor costs no extra pass: its codes
are the seed for the first fit, so the pass happens either way and the
candidate only adds the comparison. It does not change the result much on real
KV data. At 16K, dropping it gives mean KLD 0.002973 instead of 0.003013 and
ES99.9 0.1006 instead of 0.1367; at 32K it gives 0.003141 instead of 0.003182
and ES99.9 0.0972 instead of 0.0912. The differences are in both directions and
of the same order as the noise of the tail estimator. On 24576 synthetic
KV-like blocks the max-value candidate is never better. The switch exists for
these A/B runs (`GGML_Q4_0_LS_STOCK=0`), the default keeps it: it is free and
protects against blocks where the fit clips too much.

### Against q4_1

q4_1 is the closest built-in competitor: a zero point and a scale per block,
20 bytes instead of 18 (5.0 instead of 4.5 bits per weight), so it represents
asymmetric blocks and costs 11 % more KV memory.

| ctx | config | mean KLD | 99.9 % KLD | ES 99 % | ES 99.9 % |
| --- | --- | ---: | ---: | ---: | ---: |
| 16384 | q4_1 | 0.003060 | 0.1041 | 0.0619 | 0.2683 |
| 16384 | q4u32 | 0.003013 | 0.0764 | 0.0477 | 0.1367 |
| 32768 | q4_1 | 0.002981 | 0.0623 | 0.0360 | 0.1035 |
| 32768 | q4u32 | 0.003182 | 0.0520 | 0.0367 | 0.0912 |
| 131072 | q4_1 | 0.003455 | 0.0806 | 0.0512 | 0.1576 |
| 131072 | q4u32 | 0.003639 | 0.0825 | 0.0515 | 0.1447 |

q4_1 has a slightly better mean at 32K/128K, which is what the extra bit buys,
but q4u32 keeps a lighter tail everywhere, at 16K by a factor of two, and it
does so with 11 % less cache. The natural next step is the same fit for q4_1,
solving for the scale and the offset together; that would give q4_1-class
representation at q4_1 size with the tail of a fitted block.

### Second model: Ministral 3 8B

`mistral3`, 34 layers, 8 KV heads, head dim 128, dense attention, Q4_K_M
weights, same corpus and hardware. Every layer has a KV cache, so the cache is
136 KiB per token in f16 and the quantized cache saves much more memory than on
the hybrid 4B.

Quality (KLD against f16 KV):

| ctx | config | mean KLD | median | 99.9 % | ES 99 % | ES 99.9 % |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 16K, 4 chunks | q8_0 | 0.000360 | 0.000173 | 0.0104 | 0.0074 | 0.0324 |
| 16K, 4 chunks | q4_1 | 0.004049 | 0.002037 | 0.1001 | 0.0741 | 0.3168 |
| 16K, 4 chunks | q4_0 | 0.004705 | 0.002443 | 0.1250 | 0.0805 | 0.3050 |
| 16K, 4 chunks | q4u32 | 0.004447 | 0.002291 | 0.1097 | 0.0792 | 0.3184 |
| 32K | q8_0 | 0.000569 | 0.000295 | 0.0154 | 0.0111 | 0.0506 |
| 32K | q4_1 | 0.004183 | 0.002336 | 0.0916 | 0.0636 | 0.2044 |
| 32K | q4_0 | 0.005151 | 0.002769 | 0.1549 | 0.0918 | 0.3669 |
| 32K | q4u32 | 0.004548 | 0.002556 | 0.1082 | 0.0674 | 0.2481 |
| 64K | q8_0 | 0.001652 | 0.000774 | 0.0520 | 0.0412 | 0.2291 |
| 64K | q4_1 | 0.005447 | 0.002985 | 0.1428 | 0.0970 | 0.4505 |
| 64K | q4_0 | 0.005874 | 0.003345 | 0.1359 | 0.0898 | 0.3142 |
| 64K | q4u32 | 0.005278 | 0.003071 | 0.1125 | 0.0730 | 0.2259 |

q4u32 is better than q4_0 on the mean at every context (-5.5 %, -11.7 %,
-10.1 %) and on the 99.9 % quantile at all three (-12 %, -30 %, -17 %). ES99.9
moves -32 % and -28 % at 32K/64K and +4.4 % at 16K, which is within the noise
of 33 tail values. A single 16K chunk had shown +17 % on ES99.9 with only nine
values; that is why the four-chunk run is used here.

q4_1 is the interesting comparison on this model. With its zero point it beats
q4u32 at 16K and 32K (mean 0.00418 vs 0.00455 and ES99.9 0.204 vs 0.248 at
32K), for 11 % more cache. At 64K the order flips: q4_1 mean 0.00545, 99.9 %
0.1428 and ES99.9 0.4505, while q4u32 stays at 0.00528, 0.1125 and 0.2259.
The q4_1 tail degrades sharply with context on this model, which is exactly the
kind of effect the expected shortfall is there to catch.

Speed and peak VRAM at 64K: f16 13402 MiB, q8_0 9915 MiB, q4_0 and q4u32
7727 MiB. Prefill 899 vs 901 t/s and decode 21.3 vs 21.1 t/s (q4_0 vs q4u32);
at 32K prefill is 1316 vs 1314 t/s and decode 31.3 vs 31.0 t/s. Token
generation is 1.0-1.5 % lower than stock q4_0, prefill is within noise.

The max-value candidate A/B repeats the Qwen result: dropping it changes the
mean by -2.2 %, +3.1 % and -0.2 % at 16K/32K/64K and the tail in both
directions, all within noise, so the default keeps it.

### Limits of the criterion

The candidates are compared by the squared error of the 32 values in the block.
That is not what attention sees: a fitted step can clip a large key component,
lower the element error and still change the q.k dot product. Models with
attention sinks, QK-normalized keys or soft-capped logits react more strongly
to such a change. The max-value candidate bounds the element error, not the
attention error, so a lower SSE does not prove a lower KLD. ES99.9 is the
metric that detects it, and it needs enough positions to be stable: a single
16K chunk showed the tail moving the other way while the four-chunk run of the
same context did not.

The second model was first attempted with Gemma 4 12B. Both local GGUFs give
PPL 253 and 785 on wikitext with f16 KV, with no q4_0 involved, and the base
PPL does not match the PPL recomputed from the saved log-probs, which points at
inf/NaN logits. Those files cannot serve as a reference, so no conclusion
about the writer can be drawn from them.

### Mean centering

q4_0 has no field for a block mean, so centering the values would need a
q4_1-style offset (2 more bytes per 32 values). To see whether that is worth
it, the CPU writer was instrumented for one 32K run on Qwen3.5-4B (16.7 M
blocks, single-threaded):

```
dc_rms / ac_rms        = 0.175
blocks with |mu| > d/2 = 38.8 %
SSE with a free offset = 0.945 x current SSE   (5.5 % gain)
```

So a mean term would add more SSE gain (5.5 %) than the refit itself (3.85 %),
but it cannot be stored in the 18-byte block and costs 11 % more cache if
stored, which is exactly q4_1. The interesting version is the joint fit of
scale and offset for q4_1, not a change to q4_0.

### Fitted q4_1 (q4u1fit)

q4_1 carries an offset, so the same fitted-step writer applies with two
parameters and no format change: the 20-byte block, the reader and every
attention kernel stay as they are. The stock writer sets `m = min` and
`d = (max - min)/15`, so one outlier on each side coarsens the grid for the
other 30 values.

The writer starts from that pair, rounded to fp16 because that is what the
reader uses. It quantizes with the pair, scores the true SSE including the
clipping at 0 and 15, solves `(d, m)` by least squares on the resulting codes,
rounds to fp16 and repeats. It stops when the pair no longer changes and tries
at most 4 candidates. The stock block is one of the candidates, so by SSE a
block never gets worse.

This is the per-block version of the centering the q4_0 writer cannot do. A
global centering of a row only shifts `m` by the same constant, so the codes,
the reconstruction and the SSE stay identical: on q4_1 the offset already is
that centering, only fitted instead of measured once.

Qwen3.5-4B, wikitext-2, one chunk, KLD against f16 KV:

| ctx | cache | mean | 99.9 % | ES 99.9 % |
| --- | --- | ---: | ---: | ---: |
| 16K | q4_0 | 0.00390 | 0.151 | 0.439 |
| 16K | q4u32 | 0.00301 | 0.076 | 0.137 |
| 16K | q4_1 | 0.00306 | 0.104 | 0.268 |
| 16K | q4_1 fit | 0.00259 | 0.088 | 0.204 |
| 32K | q4_0 | 0.00356 | 0.0663 | 0.1135 |
| 32K | q4u32 | 0.00318 | 0.0520 | 0.0912 |
| 32K | q4_1 | 0.00298 | 0.0623 | 0.1035 |
| 32K | q4_1 fit | 0.00252 | 0.0423 | 0.0730 |
| 64K | q4_0 | 0.00364 | 0.0812 | 0.1376 |
| 64K | q4u32 | 0.00334 | 0.0649 | 0.1101 |
| 64K | q4_1 | 0.00315 | 0.0594 | 0.1130 |
| 64K | q4_1 fit | 0.00280 | 0.0557 | 0.1192 |
| 128K | q4_0 | 0.00402 | 0.0925 | 0.1732 |
| 128K | q4u32 | 0.00364 | 0.0825 | 0.1447 |
| 128K | q4_1 | 0.00346 | 0.0806 | 0.1576 |
| 128K | q4_1 fit | 0.00303 | 0.0726 | 0.1439 |

Ministral 3 8B, dense, 34 layers:

| ctx | cache | mean | 99.9 % | ES 99.9 % |
| --- | --- | ---: | ---: | ---: |
| 32K | q4_0 | 0.00515 | 0.1549 | 0.367 |
| 32K | q4u32 | 0.00455 | 0.1082 | 0.248 |
| 32K | q4_1 | 0.00418 | 0.0916 | 0.204 |
| 32K | q4_1 fit | 0.00372 | 0.1076 | 0.160 |
| 64K | q4_0 | 0.00587 | 0.1359 | 0.3142 |
| 64K | q4u32 | 0.00528 | 0.1125 | 0.2259 |
| 64K | q4_1 | 0.00545 | 0.1428 | 0.4505 |
| 64K | q4_1 fit | 0.00452 | 0.0901 | 0.2870 |

At 128K on the hybrid the fit leads on the mean and the 99.9 % quantile, and
is level with q4u32 on ES 99.9 %. q4u32 keeps the lighter extreme tail at 16K
on the hybrid and at 64K on the dense model, at 4.5 bits and with no second
parameter.

#### Iteration cap (negative result)

Raising the cap from 4 to 8 lowers the block SSE further, 35.68 % instead of
32.57 % below stock on the synthetic blocks, and 16 passes add 0.09 points to
that, because the extra candidates only extend the minimum. The KLD does not
follow:

| model | ctx | mean, 4 -> 8 | 99.9 %, 4 -> 8 | ES 99.9 %, 4 -> 8 |
| --- | --- | --- | --- | --- |
| Qwen | 16K | 0.002594 -> 0.002569 | 0.0882 -> 0.1138 | 0.2039 -> 0.2099 |
| Qwen | 32K | 0.002522 -> 0.002540 | 0.0423 -> 0.0414 | 0.0730 -> 0.0944 |
| Qwen | 64K | 0.002804 -> 0.002733 | 0.0557 -> 0.0490 | 0.1192 -> 0.0773 |
| Qwen | 128K | 0.003028 -> 0.002998 | 0.0726 -> 0.0720 | 0.1439 -> 0.1432 |
| Ministral | 32K | 0.003718 -> 0.003557 | 0.1076 -> 0.0952 | 0.1604 -> 0.1582 |
| Ministral | 64K | 0.004524 -> 0.004569 | 0.0901 -> 0.1000 | 0.2870 -> 0.3543 |

The mean moves between -4.3 % and +0.7 %, the 99.9 % quantile between -12 %
and +11 %, and ES 99.9 % between -35 % and +29 %. The writer minimizes a
per-block L2 error, while the output depends on the dot products with the
queries, so a smaller block error is not a guarantee for every attention
position. The extreme tail is also estimated from 16 to 64 positions per run,
which is why it moves the most. The op costs 36.4 us instead of 23.9 us per
4096 x 256 rows. The cap stays at 4.

### Channel centering (investigated, not pursued)

A static per-(head, channel) offset on K is exact and free:
`q.(k - m) = q.k - q.m`, and the second term is constant for a given query, so
the softmax does not see it. No add-back, no format change. V is different:
the attention weights sum to one, so the offset must be added back to the
attention output after the inverse rotation. A single global scalar does not
help, because the per-layer mean of the channel means is close to zero; the
energy is in the channel-specific part.

The FWHT adds no numerical bias, it is orthonormal. It does not remove the mean
either, it only distributes it: Strata measured a median `|mean|/sd` of 0.2673
before and 0.2825 after the rotation, while the excess kurtosis fell from
0.2220 to 0.1295.

Strata implemented this (subtract before the rotation, add `m_V` back on the
output) and measured -1.9 dB block SSE at the anchor and -2.6 dB with their
Lloyd codec, plus +0.00321 nats end to end at 4K (t = 2.04). At 128K with the
window format the mean stayed flat (0.069493 -> 0.069453) and the 99th
percentile got slightly worse (1.983749 -> 2.018592), so the pre-registered gate
(at least 5 % tail gain, no mean regression) failed and centering was left out.

UltraQuant's global constant `c = 0.156` is not a centering offset: it is the
scale constant of the E2M1 grid (MXFP4 with UE8M0 exponents). On the q4 grid
the power-of-two snap costs 1.81 dB in Strata's measurement and the grid's own
value is 0.125, so that mechanism belongs to the scaled-MFMA hardware and does
not transfer.

Conclusion: sound in theory and free on the score path, but the measured
long-context tail gain is negative on the one codec where it was tried, and the
expected end-to-end gain at our 32K level is small compared with the tail noise.
Not pursued for Stage 1. A K-only implementation would need a calibration table
per model, a graph subtraction before the rotation, and a consistent K-shift
path.

## Why the Strata ladder differs

Strata's 128K numbers (131,060 positions, forced-token KL against their fp16
path) sit on a different ladder than ours:

| cache | Strata 128K mean KL | our 128K mean KLD (Qwen) |
| --- | ---: | ---: |
| int8 / q8_0 | 0.06419 | 0.00100 |
| q4u32, plain grid | 0.078700 (+23 %) | 0.00364 (+264 %) |
| q4u32w, exact-cell window | 0.06949 (+8 %) | not available |

Three things explain it. Their int8 is 64 times above ours, so "q4 close to
int8" there means two degraded states are close; here both are below 0.005,
where the difference is hard to notice in generation. Their 128K default is
not plain q4: the exact-cell window keeps the 256 recent and the 64 sink cells
of each QSA layer in fp16 (5.29 bits per cell), which is what moves +23 % to
+8 %. That is our Stage 2, which upstream cannot take yet. And their harness
compares the whole engine path against their fp16 path on their own text set,
ours compares only the cache type with identical kernels on wikitext-2.

Structurally a plain 4-bit grid cannot reach int8 in the mean: after the
rotation one block has 16 levels over the value range against 256, so about
16 times the amplitude error per value. Attention averaging compresses that
to the measured 3x, but not to 1x. Two side notes from our own data: the gap
narrows with the context (4.5x at 16K to 3.0x at 128K on the hybrid), and on
the dense model at 64K q4u32 matches int8 in ES 99.9 % (0.226 against 0.229).

## Further knobs

The writer itself is at its ceiling: for a fixed code assignment the least
squares solve is exact, and extra passes only move the block SSE while the KLD
stays flat (see the iteration cap above). Anything that helps from here needs a
different codebook, a different bit allocation or a different basis.

### q5_1 fit (layout-compatible)

q5_1 is 24 bytes per 32 values (0.75 bytes per element) with a scale and an
offset, so the same two-parameter fit applies with 5-bit codes. Almost
everything already exists: `quantize_row_q5_1_ref`, a block_q5_1 branch in the
CUDA set_rows and cpy writers, and q5_1 in the FA type list. Only the fitted
block writer, one tensor flag and one compile entry are new. It would fill the
gap between q4_1 fit (0.625) and q8_0 (1.0625), and by the q4_1 result the
stock min/max range should be its weakest point too. The cost is one more flag
and one more type pair, which is what upstream is most likely to push back on.

### Asymmetric K and V

Mixed flash attention pairs are a compile-time setting
(`GGML_CUDA_FA_QUANTS=q8_0-q4_1;...`), after that the comparison is a CLI run.
Two runs answer the question: K at q8_0 with V at q4_1 fit (0.84 bytes per
element) and the reverse. That shows whether the bits belong on K, where they
shape the logits, or on V, where they shape the weighted sum. Strata ships
`k8v4` (int8 K plus 4-bit V, 816 B per cell) as a product option, so the
asymmetric allocation is already in production elsewhere.

### Rotation width for K

`src/llama-kv-cache.cpp` rotates K with the largest power of two that divides
the head dimension (256 on the hybrid, 128 on the dense model) and V with 64,
and carries an upstream TODO asking whether the smallest matrix is also better
for K. The fit changes the within-block statistics, so the interaction is worth
one measurement. It is a runtime knob, no kernel work, and a smaller rotation
is also cheaper.

### Non-uniform codebook

After the Hadamard rotation the coordinates are close to Gaussian, so a uniform
16-level grid spends levels on the tails that the bulk never uses. The recent
literature points the same way: SAW-INT4 finds token-wise INT4 plus
block-diagonal Hadamard to be the accuracy/complexity sweet spot, KVarN and
TurboQuant derive the codebook from the post-rotation distribution, and
TurboQuant+ drops QJL as not paying for itself. In this tree iq4_nl already
carries a non-uniform 16-level grid in the same 18-byte block, but the CUDA
flash attention dispatch only lists f16, bf16, f32, q4_0, q4_1, q5_0, q5_1,
q8_0 and f8_e4m3, so using it for KV means new kernels or an extended type
list. New KV types have been proposed and closed before (TurboQuant 2-bit and
3-bit, E8 lattice, FP4 E2M1), and a half-quadratic solver on the q4_1 layout
was closed as not worth it, so this is a large change with a low chance of
landing.

### What not to spend time on

- Weighted least squares, or more fit passes: the rotation already makes the
  error isotropic, so block L2 is close to the right objective, and the cap
  experiment shows no KLD gain.
- Row-wise centering: a no-op for q4_1, and measured negative for q4_0 at long
  context on the one codec where it was tried.
- QJL-style residual correction: TurboQuant+ measured no accuracy benefit.
- Per-channel scales (KIVI, KVarN): they need metadata outside the 18/20-byte
  block, so the reader and every attention kernel change. That is a format
  project, not a writer project.
