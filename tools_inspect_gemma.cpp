#include "gguf.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 2) return 1;
    struct gguf_init_params params = { true, nullptr };
    struct gguf_context * ctx = gguf_init_from_file(argv[1], params);
    if (!ctx) return 1;

    int64_t n_kv = gguf_get_n_kv(ctx);
    for (int64_t i = 0; i < n_kv; ++i) {
        const char * key = gguf_get_key(ctx, i);
        if (strcmp(key, "gemma4.attention.sliding_window_pattern") == 0) {
            size_t n = gguf_get_arr_n(ctx, i);
            const bool * arr = (const bool *) gguf_get_arr_data(ctx, i);
            printf("SWA pattern (size %zu):\n", n);
            for (size_t j = 0; j < n; ++j) {
                printf("  layer %2zu: %s\n", j, arr[j] ? "SWA" : "FULL_ATTN");
            }
        }
        if (strcmp(key, "gemma4.attention.head_count_kv") == 0) {
            size_t n = gguf_get_arr_n(ctx, i);
            const uint32_t * arr = (const uint32_t *) gguf_get_arr_data(ctx, i);
            printf("head_count_kv (size %zu):\n", n);
            for (size_t j = 0; j < n; ++j) {
                printf("  layer %2zu: n_head_kv = %u\n", j, arr[j]);
            }
        }
    }

    // Also check tensor names
    int64_t n_tensors = gguf_get_n_tensors(ctx);
    printf("Total tensors: %lld\n", (long long)n_tensors);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx, i);
        if (strstr(name, "blk.5.") || strstr(name, "blk.0.")) {
            const int64_t * ne = gguf_get_tensor_ne(ctx, i); enum ggml_type type = gguf_get_tensor_type(ctx, i);
            printf("  tensor: %-35s ne=[%lld, %lld, %lld, %lld] type=%d\n",
                   name, (long long)ne[0], ne[1], ne[2], ne[3], type);
        }
    }

    gguf_free(ctx);
    return 0;
}
