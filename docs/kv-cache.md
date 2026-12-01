# KV cache quantization

The KV cache grows linearly with the context and can dominate memory at long
contexts. `-ctk` / `-ctv` (`--cache-type-k` / `--cache-type-v`) choose the type
of the K and V cache independently. Attention still runs in f16/f32: only the
stored rows are quantized, and the attention kernel dequantizes them.

## Types

| type | bytes per element | block | note |
| --- | ---: | ---: | --- |
| `f32` | 4 | - | reference |
| `f16` | 2 | - | default |
| `bf16` | 2 | - | |
| `f8_e4m3` | 1 | - | |
| `q8_0` | 1.0625 | 34 B / 32 | close to f16 |
| `q5_1` | 0.75 | 24 B / 32 | |
| `q5_0` | 0.6875 | 22 B / 32 | |
| `q4_1` | 0.625 | 20 B / 32 | zero point, asymmetric blocks |
| `q4_0` | 0.5625 | 18 B / 32 | |
| `iq4_nl` | 0.5625 | 18 B / 32 | non-uniform 16-entry grid |

The cache size for one type is

```
bytes = n_ctx * n_layer * n_head_kv * n_embd_head * bytes_per_element
```

with one term for K and one for V. Layers with sliding-window attention only
keep `n_swa` tokens, so they stop growing once the context passes the window,
unless `--swa-full` keeps the full-size cache.

Example, Qwen3.5-4B (8 KV layers, 4 KV heads, head dim 256): 8192 elements
per token for K and for V, so 4.0 GiB at 128K in f16, 2.1 GiB in q8_0 and
1.1 GiB in q4_0.

## Quality and speed

The trade-off depends on the model, but the ordering is stable. Example,
Qwen3.5-4B on an RX 9060 XT (gfx1200), wikitext-2, KLD at 16K against f16 KV,
speed at 4096 prefill and 128K decode, peak VRAM at 128K:

| cache | bytes/elem | mean KLD | 99.9 % KLD | ES 99.9 % | pp4096 t/s | tg128 @128K | VRAM @128K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| f16 | 2 | 0 (base) | 0 | 0 | 4278 | 39.9 | 7448 MiB |
| q8_0 | 1.0625 | 0.00058 | 0.016 | 0.096 | 4228 | 42.8 | 5588 MiB |
| q4_1 | 0.625 | 0.00306 | 0.104 | 0.268 | 4225 | 47.4 | 4688 MiB |
| q4_1 + `--kv-q4-ls` | 0.625 | 0.00259 | 0.088 | 0.204 | 4230 | 47.1 | 4688 MiB |
| q4_0 | 0.5625 | 0.00390 | 0.151 | 0.439 | 4225 | 43.3 | 4560 MiB |
| q4u32 | 0.5625 | 0.00301 | 0.076 | 0.137 | 4206 | 43.6 | 4560 MiB |

q8_0 halves the memory and stays within 0.001 mean KLD of f16, and it keeps
the smallest tail of the tested types. q4_0/q4_1 are visibly lossy but usually
fine for chat and retrieval;
q4_1 spends one extra bit and a zero point and gets a better mean than q4_0 at
long context, but its tail is heavier at 16K. Its kernel pair must be compiled
as well, otherwise decode converts K/V to f16 on every call.

`q4u32` (`--kv-q4-ls`) targets the tail. Stock q4_0 sizes the step for the largest value
in the block, so one outlier coarsens the grid for the other 31 values, and
the positions that suffer are the ones in the tail. The fitted writer keeps
the q4_0 footprint and the same kernels, but at 16K it cuts the 99.9 %
quantile by 49 % and `ES 99.9 %` by 69 % versus stock q4_0 (0.151 to 0.076 and
0.439 to 0.137), with the mean down 23 %. At 128K the deltas are 11 % and 16 %,
mean 10 %. The worst case is bounded by stock q4_0 because every block is
scored and the max-magnitude scale competes.

The advantage shrinks with context: at long context each position attends to
many rows, so a single badly quantized block matters less.

### Second model: Ministral 3 8B

Dense attention, 34 layers, head dim 128, Q4_K_M. KLD at 32K against f16 KV,
speed and peak VRAM at 32K:

| cache | bytes/elem | mean KLD | 99.9 % KLD | ES 99.9 % | pp32768 t/s | tg128 @32768 | VRAM @32768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| f16 | 2 | base | base | base | 1338 | 28.7 | 9618 MiB |
| q8_0 | 1.0625 | 0.00057 | 0.0154 | 0.0506 | 1314 | 30.2 | 7558 MiB |
| q4_1 | 0.625 | 0.00418 | 0.0916 | 0.204 | 1318 | 34.6 | 6596 MiB |
| q4_1 + `--kv-q4-ls` | 0.625 | 0.00372 | 0.1076 | 0.160 | 1305 | 34.0 | 6596 MiB |
| q4_0 | 0.5625 | 0.00515 | 0.1549 | 0.367 | 1316 | 31.3 | 6459 MiB |
| q4u32 | 0.5625 | 0.00455 | 0.1082 | 0.248 | 1314 | 31.0 | 6459 MiB |

q4u32 cuts the mean KLD by 12 % and the 99.9 % quantile by 30 % against q4_0
at the same footprint. q4_1 is better at 16K and 32K, but its tail degrades
with context: at 64K it gives mean 0.00545 and ES 99.9 % 0.4505, while q4u32
stays at 0.00528 and 0.2259. At 64K the f16 cache peaks at 13.4 GiB and
q4_0/q4u32 at 7.7 GiB.

### Across context, against int8

The tables above pin the context to compare speed and memory. The same runs at
more contexts show the ordering: `q8_0` stays 2.7 to 10 times below the fitted
q4_1 in mean KLD for 1.7 times the memory, and the q4 types converge towards it
as the context grows.

Qwen3.5-4B, mean KLD against f16 KV, one chunk:

| cache | bytes/elem | 16K | 32K | 64K | 128K |
| --- | ---: | ---: | ---: | ---: | ---: |
| q8_0 (int8) | 1.0625 | 0.00058 | 0.00056 | 0.00073 | 0.00100 |
| q5_1 | 0.75 | 0.00118 | 0.00114 | 0.00132 | 0.00161 |
| q4_1 + `--kv-q4-ls` | 0.625 | 0.00259 | 0.00252 | 0.00280 | 0.00303 |
| q4u32 | 0.5625 | 0.00301 | 0.00318 | 0.00334 | 0.00364 |
| q4_0 | 0.5625 | 0.00390 | 0.00356 | 0.00364 | 0.00402 |

ES 99.9 % against f16 KV, same runs:

| cache | 16K | 32K | 64K | 128K |
| --- | ---: | ---: | ---: | ---: |
| q8_0 (int8) | 0.096 | 0.026 | 0.033 | 0.057 |
| q5_1 | 0.149 | 0.043 | 0.072 | 0.117 |
| q4_1 + `--kv-q4-ls` | 0.204 | 0.073 | 0.119 | 0.144 |
| q4u32 | 0.137 | 0.091 | 0.110 | 0.145 |
| q4_0 | 0.439 | 0.114 | 0.138 | 0.173 |

The 99.9 % quantile sits between the two: 0.0157 for int8 and 0.088 for the
fitted q4_1 at 16K, 0.026 and 0.073 at 128K. q5_1 is the rung worth knowing
about: at 0.75 bytes per element it closes most of the gap to int8 without any
fitted writer (`-ctk q5_1 -ctv q5_1`, the pair must be compiled), and at 16K
its ES 99.9 % is above q4u32 because 16 positions make that column noisy.

Ministral 3 8B, mean KLD:

| cache | bytes/elem | 16K | 32K | 64K |
| --- | ---: | ---: | ---: | ---: |
| q8_0 (int8) | 1.0625 | 0.00041 | 0.00057 | 0.00165 |
| q5_1 | 0.75 | 0.00162 | 0.00143 | 0.00247 |
| q4_1 + `--kv-q4-ls` | 0.625 | 0.00411 | 0.00372 | 0.00452 |
| q4u32 | 0.5625 | 0.00516 | 0.00455 | 0.00528 |
| q4_0 | 0.5625 | 0.00527 | 0.00515 | 0.00587 |

ES 99.9 %:

| cache | 16K | 32K | 64K |
| --- | ---: | ---: | ---: |
| q8_0 (int8) | 0.030 | 0.051 | 0.229 |
| q5_1 | 0.355 | 0.075 | 0.223 |
| q4_1 + `--kv-q4-ls` | 0.587 | 0.160 | 0.287 |
| q4u32 | 0.612 | 0.248 | 0.226 |
| q4_0 | 0.524 | 0.367 | 0.314 |

Two things stand out. At 16K on the dense model int8 is 20 times below the q4
types in the extreme tail (0.030 against 0.587): with 34 layers reading the
cache, the same small step shows up in the logits far more often. At 64K that
advantage is gone: int8 gives 0.229 and q4u32 0.226, so the extreme tail there
is no longer set by the cache type. The ES at 64K already averages the worst 65
positions, while at 16K it averages the worst 16, which is also why the 16K
column moves the most between runs.

So int8 buys the most where the cache is read by many layers and the context
is short. At 128K on the hybrid the fitted q4_1 is within 3 times the mean KLD
of int8 for 41 % less cache, and on the dense model at 64K q4u32 matches int8
in the extreme tail (0.226 against 0.229).

### Where to spend the bits

The two caches do not carry the same error. With one side in f16 and the other
in q4_1 plus `--kv-q4-ls`, at 32K the dense 8B gives mean KLD 0.00294 when
only K is quantized and 0.00104 when only V is, and the ES 99.9 % splits 0.187
against 0.048. On the hybrid 4B the two sides are close (0.00161 and 0.00144),
because only 8 of its 32 layers read the cache.

So the better precision belongs on K, where it shapes the attention logits.
Mixing the types is an ordinary CLI choice, but on CUDA/HIP the pair must be
compiled (`GGML_CUDA_FA_QUANTS=q8_0-q4_1;q4_1-q8_0`). At 32K:

| cache | bytes/elem | hybrid mean | hybrid ES 99.9 % | dense mean | dense ES 99.9 % |
| --- | ---: | ---: | ---: | ---: | ---: |
| q8_0 K + q4_1 fit V | 0.844 | 0.00146 | 0.046 | 0.00107 | 0.061 |
| q4_1 fit K + q8_0 V | 0.844 | 0.00168 | 0.049 | 0.00324 | 0.159 |
| q4_1 fit on both | 0.625 | 0.00252 | 0.073 | 0.00372 | 0.160 |
| q5_1 on both | 0.75 | 0.00114 | 0.043 | 0.00143 | 0.075 |

On the dense model the choice of the side is worth three times the mean KLD,
on the hybrid about 15 %. q5_1 on both sides is the cheaper and better option
on the hybrid; on the dense model the mixed int8-K setting wins. Both are well
below the q4 types, so q5_1 or a mixed setting is what to recommend when the
q4 footprint is not the binding constraint.

Also checked and not worth it: q5_1 on K with a cheap V. With q5_1 on K alone
at 0.00082 mean (32K, hybrid), adding q4u32 on V costs another 0.0012 and
adding q4_1 fit 0.0009, while q5_1 on both sides is 0.00114 in total at 0.75
bytes per element. So mixing pays only once K is at int8; with q5_1 on K both
sides want q5_1. Closing the rest of the gap to int8 is unlikely without a
window that keeps the most attended cells at higher precision (Stage 2), which
needs two-pool attention and an LSE merge that upstream does not have yet.

## Measuring the quality

Quantized KV changes the model output even when perplexity barely moves. The
supported way to measure it is `llama-perplexity --kl-divergence`: one run
saves the log-probabilities of the reference (f16 KV), the other compares a
candidate against them.

```sh
# reference, writes a large file (about 30 GiB for a 250k vocabulary at 128K)
llama-perplexity -m model.gguf -f wiki.test.raw -c 131072 --chunks 1 \
    -ctk f16 -ctv f16 --save-all-logits base.logits

# candidate
llama-perplexity -m model.gguf -f wiki.test.raw -c 131072 --chunks 1 \
    -ctk q4_0 -ctv q4_0 --kl-divergence --kl-divergence-base base.logits
```

Both runs must use the same context, chunk count and tokenizer. The report
contains the mean and median KLD, the percentiles, and the expected shortfall
of the tail (`ES 99.0%`, `ES 99.9%`). The expected shortfall is the mean of the
worst 1 % / 0.1 % token positions: a quantile only says where the tail starts,
the ES says how bad it is.

The values depend on the model, the corpus and the context, so measure your
own setup. As a rough guide, mean KLD below 0.005 is hard to notice in
generation, above 0.01 is usually visible.

## Fitted-step writer

`--kv-q4-ls` (or `llama_context_params.kv_q4_ls`) fits the block parameters to
the codes the block receives instead of using the stock min/max or max value:

- q4_0 keeps its 18-byte block and fits the scale; q4_1 keeps its 20-byte block
  and fits the scale and the offset together. The reader and every attention
  kernel are unchanged, so the cache size is identical to the stock type;
- the fit is repeated on its own codes until the fp16 parameters settle, and
  the candidate with the smallest error wins, including the stock block, so
  with the default selection a block never gets worse than the stock writer;
- it is implemented for the CPU and CUDA/HIP writers. Other backends ignore
  the flag and write the stock block, which is still valid because the layout
  and the decoder are the same.

The q4_0 fit is mostly a tail fix: at 16K the mean KLD drops by 23 %, the
99.9 % quantile by 49 % and `ES 99.9 %` by 69 % versus stock q4_0; at 128K the
same comparison gives 10 %, 11 % and 16 %. The q4_1 fit is larger, because the
stock min/max range is very sensitive to one outlier on each side: on the
hybrid 4B it cuts the mean to 0.00259 at 16K and 0.00252 at 32K (stock q4_0:
0.00390 and 0.00356), and on the dense 8B it reduces the 64K tail of stock q4_1
from `ES 99.9 %` 0.4505 to 0.2870. The fitted q4_1 still costs the q4_1
footprint (0.625 bytes per element); q4u32 remains the 4.5-bit option and has
the lighter extreme tail at 16K on the hybrid and at 64K on the dense model.
At 128K on the hybrid the fitted q4_1 leads on the mean and the 99.9 %
quantile, and ES 99.9 % is level with q4u32.

The cost is a few extra passes over each written row: about 1.7 % of prefill
time on the CPU for q4_0, and on a GPU the op is 25 vs 45 microseconds for
4 MiB of rows (q4_0) and 23.2 vs 23.9 microseconds (q4_1) on an RX 9060 XT,
which stays below the run-to-run spread of prefill.

On models with a k-pool indexer (glm5-next, qwen4exp) the pooled indexer keys
are still written with stock q4_0; only the per-token rows use the fitted
writer.

`GGML_Q4_0_LS_STOCK=0` and `GGML_Q4_1_FIT_STOCK=0` drop the stock candidate
from the selection. They are meant for controlled comparisons, not for normal
use.

## Backends

On CUDA/HIP the attention kernel must be compiled for the K/V type pair.
`GGML_CUDA_FA_QUANTS` selects the pairs (default: `q4_0-q4_0`, `q8_0-q8_0`,
`f16-f16`, `bf16-bf16`, `f8_e4m3-f8_e4m3`). A pair that is not compiled is
converted to f16 on every attention call, which is correct but much slower at
long context; for example `q4_1` decode at 128K drops from 47 to 23 tokens/s
when `q4_1-q4_1` is missing. `iq4_nl` is always converted on CUDA/HIP; the CPU
backend reads it directly.

`--kv-q4-ls` does not need a new kernel, it produces ordinary q4_0 or q4_1 blocks.

When the cache type is quantized and `n_embd_head` is a multiple of 64, the
keys and values are rotated with a Hadamard matrix before the write. This
spreads outliers and improves quantization. `LLAMA_ATTN_ROT_DISABLE=1` turns
it off for experiments; there is rarely a reason to.
