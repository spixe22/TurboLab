#include "gguf.h"
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>

int main(int argc, char ** argv) {
    const char * out_path = "models/qwen35moe_lsa.gguf";
    int in_dim = 512;
    const int d_idx = 64;
    std::vector<int> full_attn_layers = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39};

    if (argc > 1 && std::string(argv[1]) == "--gemma4") {
        out_path = "models/gemma4_lsa.gguf";
        in_dim = 512;
        full_attn_layers = {5, 11, 17, 23, 29, 35, 41, 47};
    } else {
        if (argc > 1) out_path = argv[1];
        if (argc > 2) in_dim = atoi(argv[2]);
    }

    struct gguf_context * ctx = gguf_init_empty();
    gguf_set_val_u32(ctx, "lsa.n_cluster", 512);
    gguf_set_val_u32(ctx, "lsa.n_sink",    4);
    gguf_set_val_u32(ctx, "lsa.n_b_bar",   8);
    gguf_set_val_u32(ctx, "lsa.n_b_max",   16);
    gguf_set_val_u32(ctx, "lsa.d_idx",     d_idx);
    gguf_set_val_u32(ctx, "lsa.n_window",  512);
    gguf_set_val_u32(ctx, "lsa.top_k",     2048);
    gguf_set_val_u32(ctx, "lsa.top_p",     512);
    gguf_set_val_u32(ctx, "lsa.pool_size", 4);

    struct ggml_init_params params = {
        /* .mem_size   = */ (size_t) full_attn_layers.size() * 2 * (in_dim * d_idx * sizeof(float) + 1024),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * gctx = ggml_init(params);
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f / sqrtf((float) in_dim));

    for (int il : full_attn_layers) {
        for (char c : {'q', 'k'}) {
            char name[64];
            snprintf(name, sizeof(name), "blk.%d.lsa_proj_%c.weight", il, c);
            struct ggml_tensor * t = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, in_dim, d_idx);
            ggml_set_name(t, name);
            float * d = (float *) t->data;
            for (int j = 0; j < in_dim * d_idx; ++j) {
                d[j] = dist(rng);
            }
            gguf_add_tensor(ctx, t);
        }
    }

    gguf_write_to_file(ctx, out_path, false);
    gguf_free(ctx);
    ggml_free(gctx);
    printf("Successfully wrote %zu layers (%d in_dim, %d d_idx) to %s\n", full_attn_layers.size(), in_dim, d_idx, out_path);
    return 0;
}
