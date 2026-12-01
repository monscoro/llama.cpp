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
   sign(d)`. Otherwise keep `d`.

4. Re-quantize with `d_ls` using the same rule, store `fp16(d_ls)` and the
   packed nibbles.

Constant summary:

| symbol | value | note |
| --- | --- | --- |
| block size | 32 | `QK4_0` |
| levels | `-8 .. 7` | `code - 8` |
| grid step | `d = mval / -8` | largest magnitude on the grid |
| rounding | `trunc(x/d + 8.5)` | nearest, ties up |
| refit | `sum(l*x) / sum(l*l)` | one pass, no iteration |
| scale store | `fp16` | same as stock q4_0 |

### Why it helps

For a fixed code assignment, `sum(l*x)/sum(l*l)` is the scale that minimizes
`sum (x - d*l)^2`. The max-magnitude scale is chosen so the peak fits, which
inflates the step for blocks with one outlier. The refit pulls the step back
to the least-squares optimum and keeps the codes, so the block layout and the
decoder stay untouched. Measured on synthetic KV-like blocks the block SSE
drops 3 % to 6 % versus stock q4_0; the real gain shows up in KLD.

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

### Interaction with the Hadamard rotation

Upstream rotates K and V with `prism.hadamard` when the cache type is
quantized and `head_dim % 64 == 0`. The rotation happens before the cache
write, so the writer sees rotated rows. Nothing in Stage 1 depends on that;
the writer works on any 32-value block.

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

Hardware: AMD Radeon RX 9060 XT (gfx1200), ROCm 7.2, Windows.

Speed and memory with `llama-bench` at 4096/32768/131072 context, decoding and
prefill, peak VRAM sampled during the run.

| config | K cache | V cache |
| --- | --- | --- |
| f16 | f16 | f16 |
| q8_0 | q8_0 | q8_0 |
| q4_0 stock | q4_0 | q4_0 |
| q4u32 | q4_0 + `--kv-q4-ls` | q4_0 + `--kv-q4-ls` |
| q4u32w W=256..4096 | hot f16 + cold q4u32 | same |

Quality with `llama-perplexity --kl-divergence` at 16K/32K/128K: PPL, mean
KLD, median KLD, 99.9 % tail KLD. Analysis with `scripts/kld-report.py`
(TODO).
