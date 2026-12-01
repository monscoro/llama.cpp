// Tests for the fitted-step q4_1 row writer (KV cache quantization).
//
// The writer keeps the q4_1 block layout and fits the scale and the offset until they settle.
// It keeps the candidate with the smallest error.
// The test checks the block layout, the determinism, and that no block loses accuracy against stock q4_1.

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cinttypes>
#include <cstring>
#include <vector>

static uint32_t rng_state = 0x12345678u;

static uint32_t rng_u32(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

static float rng_f32(void) {
    return (float) (rng_u32() >> 8) / (float) (1u << 24);
}

// asymmetric blocks with occasional outliers, closer to real KV rows
static void fill_block(float * x, int kind) {
    for (int j = 0; j < QK4_1; ++j) {
        switch (kind) {
            case 0: x[j] = 2.0f*rng_f32() - 1.0f; break;
            case 1: x[j] = (rng_f32() + rng_f32() + rng_f32() + rng_f32() - 2.0f); break;
            case 2: x[j] = ((rng_u32() & 15u) == 0u ? 8.0f : 0.25f)*(2.0f*rng_f32() - 1.0f); break;
            case 3: x[j] = (j == 7) ? 4.0f : 0.05f*(2.0f*rng_f32() - 1.0f); break;
            case 4: x[j] = 0.0f; break;
            default: x[j] = 1.0f + 0.5f*(2.0f*rng_f32() - 1.0f); break;
        }
    }
}

static double block_sse(const float * x, const block_q4_1 * y) {
    float ref[QK4_1];
    dequantize_row_q4_1(y, ref, QK4_1);

    double sse = 0.0;
    for (int j = 0; j < QK4_1; ++j) {
        const double e = (double) x[j] - (double) ref[j];
        sse += e*e;
    }
    return sse;
}

// Checks that the writer is selected through the graph.
// ggml_set_rows with the flag must match the writer; without the flag it must stay bit-identical to stock q4_1.
static bool test_set_rows_flag(void) {
    const int64_t n_embd  = QK4_1*2;
    const int64_t n_rows  = 8;

    ggml_init_params ip = { 16*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        printf("FAIL: ggml_init\n");
        return false;
    }

    ggml_tensor * src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_rows);
    ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_rows);
    ggml_tensor * dst = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_1, n_embd, n_rows);

    for (int64_t r = 0; r < n_rows; ++r) {
        float * row = (float *) ((char *) src->data + r*src->nb[1]);
        for (int64_t j = 0; j < n_embd; ++j) {
            row[j] = (2.0f*rng_f32() - 1.0f)*(1.0f + 0.1f*(float) r) + 0.3f;
        }
        ((int64_t *) idx->data)[r] = n_rows - 1 - r;
    }

    std::vector<block_q4_1> ref_fit(n_rows*n_embd/QK4_1);
    std::vector<block_q4_1> ref_std(n_rows*n_embd/QK4_1);

    for (int64_t r = 0; r < n_rows; ++r) {
        const float * row = (const float *) ((const char *) src->data + r*src->nb[1]);
        quantize_row_q4_1_fit_ex(row, &ref_fit[r*n_embd/QK4_1], n_embd, true);
        quantize_row_q4_1_ref   (row, &ref_std[r*n_embd/QK4_1], n_embd);
    }

    for (int pass = 0; pass < 2; ++pass) {
        const bool use_fit = pass == 1;

        ggml_tensor * out = ggml_set_rows(ctx, dst, src, idx);
        if (use_fit) {
            out->flags |= GGML_TENSOR_FLAG_Q4_1_FIT;
        }

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        if (ggml_graph_compute_with_ctx(ctx, gf, 2) != GGML_STATUS_SUCCESS) {
            printf("FAIL: graph compute\n");
            ggml_free(ctx);
            return false;
        }

        for (int64_t r = 0; r < n_rows; ++r) {
            const int64_t d = n_rows - 1 - r;
            const block_q4_1 * got = (const block_q4_1 *) ((const char *) dst->data + d*dst->nb[1]);
            const block_q4_1 * exp = use_fit ? &ref_fit[r*n_embd/QK4_1] : &ref_std[r*n_embd/QK4_1];

            if (memcmp(got, exp, ggml_row_size(GGML_TYPE_Q4_1, n_embd)) != 0) {
                printf("FAIL: set_rows %s does not match the %s writer (row %" PRId64 ")\n",
                    use_fit ? "fit" : "std", use_fit ? "fit" : "stock", r);
                ggml_free(ctx);
                return false;
            }
        }
    }

    printf("set_rows: flag selects the fitted-step q4_1 writer\n");

    ggml_free(ctx);
    return true;
}

// The K-shift writes the cache with ggml_cpy; the flag must select the same writer there.
static bool test_cpy_flag(void) {
    const int64_t n_embd = QK4_1*2;
    const int64_t n_rows = 8;

    ggml_init_params ip = { 16*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        printf("FAIL: ggml_init\n");
        return false;
    }

    ggml_tensor * src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_rows);
    ggml_tensor * dst = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_1, n_embd, n_rows);

    for (int64_t r = 0; r < n_rows; ++r) {
        float * row = (float *) ((char *) src->data + r*src->nb[1]);
        for (int64_t j = 0; j < n_embd; ++j) {
            row[j] = (2.0f*rng_f32() - 1.0f)*(1.0f + 0.2f*(float) r) - 0.4f;
        }
    }

    std::vector<block_q4_1> ref(n_rows*n_embd/QK4_1);
    for (int64_t r = 0; r < n_rows; ++r) {
        const float * row = (const float *) ((const char *) src->data + r*src->nb[1]);
        quantize_row_q4_1_fit_ex(row, &ref[r*n_embd/QK4_1], n_embd, true);
    }

    ggml_tensor * out = ggml_cpy(ctx, src, dst);
    out->flags |= GGML_TENSOR_FLAG_Q4_1_FIT;

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    if (ggml_graph_compute_with_ctx(ctx, gf, 2) != GGML_STATUS_SUCCESS) {
        printf("FAIL: graph compute (cpy)\n");
        ggml_free(ctx);
        return false;
    }

    for (int64_t r = 0; r < n_rows; ++r) {
        const block_q4_1 * got = (const block_q4_1 *) ((const char *) dst->data + r*dst->nb[1]);
        if (memcmp(got, &ref[r*n_embd/QK4_1], ggml_row_size(GGML_TYPE_Q4_1, n_embd)) != 0) {
            printf("FAIL: cpy does not match the fitted writer (row %" PRId64 ")\n", r);
            ggml_free(ctx);
            return false;
        }
    }

    printf("cpy: flag selects the fitted-step q4_1 writer\n");

    ggml_free(ctx);
    return true;
}

int main(void) {
    const int n_blocks_per_kind = 4096;

    double sse_ref = 0.0;
    double sse_fit = 0.0;
    double sse_ref_kind[6] = {0};
    double sse_fit_kind[6] = {0};

    for (int kind = 0; kind < 6; ++kind) {
        for (int i = 0; i < n_blocks_per_kind; ++i) {
            float x[QK4_1];
            fill_block(x, kind);

            block_q4_1 y_ref;
            block_q4_1 y_fit;
            block_q4_1 y_fit2;

            quantize_row_q4_1_ref   (x, &y_ref,  QK4_1);
            quantize_row_q4_1_fit_ex(x, &y_fit,  QK4_1, true);
            quantize_row_q4_1_fit_ex(x, &y_fit2, QK4_1, true);

            // deterministic and layout-identical to q4_1
            if (memcmp(&y_fit, &y_fit2, sizeof(y_fit)) != 0) {
                printf("FAIL: writer is not deterministic (kind %d, block %d)\n", kind, i);
                return 1;
            }
            if (sizeof(block_q4_1) != 20) {
                printf("FAIL: block_q4_1 is not 20 bytes\n");
                return 1;
            }

            const double e_ref = block_sse(x, &y_ref);
            const double e_fit = block_sse(x, &y_fit);

            // the stock min/max block is kept as a candidate, so a block can never get worse
            if (e_fit > 1.000001*e_ref + 1e-12) {
                printf("FAIL: fit sse %.9f > ref sse %.9f (kind %d, block %d)\n", e_fit, e_ref, kind, i);
                return 1;
            }

            sse_ref += e_ref;
            sse_fit += e_fit;
            sse_ref_kind[kind] += e_ref;
            sse_fit_kind[kind] += e_fit;
        }

        const double g = sse_ref_kind[kind] > 0.0 ? 100.0*(sse_ref_kind[kind] - sse_fit_kind[kind])/sse_ref_kind[kind] : 0.0;
        printf("kind %d: q4_1 %.6f -> fit %.6f (%.2f%% lower)\n", kind, sse_ref_kind[kind], sse_fit_kind[kind], g);
    }

    const double gain = sse_ref > 0.0 ? 100.0*(sse_ref - sse_fit)/sse_ref : 0.0;
    printf("q4_1      sse = %.6f\n", sse_ref);
    printf("q4_1 fit  sse = %.6f (%.2f%% lower)\n", sse_fit, gain);

    // the fit must be a real improvement over large block counts
    if (!(sse_fit < sse_ref)) {
        printf("FAIL: no accuracy gain\n");
        return 1;
    }

    if (!test_set_rows_flag()) {
        return 1;
    }

    if (!test_cpy_flag()) {
        return 1;
    }

    printf("OK\n");
    return 0;
}
