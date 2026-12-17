#pragma once

#include "models/mistral5/weights.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace ninfer::models::mistral5::kernels {

using B                           = __nv_bfloat16;
inline constexpr int history      = 3 * (3072 + 9216 + 4608);
inline constexpr int state_values = heads * key * value;
inline constexpr int cache_width  = 256 + 256 + 128;
inline constexpr int index_tile   = 16;

void vision_norm(B* x, const B* update, Weight norm, B* out, int n, cudaStream_t stream);
void vision_rope(B* q, B* k, int n, int grid_width, cudaStream_t stream);
void vision_activation(B* gate, const B* up, int count, cudaStream_t stream);
void vision_merge(const B* x, B* out, int n, int grid_width, cudaStream_t stream);
void vision_attention_simt(const B* q, const B* k, const B* v, B* out, int n, cudaStream_t stream);
void overlay(float* streams, const B* vectors, int n, cudaStream_t stream);
void save_embeddings(const float* streams, B* out, int n, cudaStream_t stream);
void embed(const int* tokens, Weight embedding, float* streams, int n, cudaStream_t stream);
void read(const float* streams, Weight logit, Weight norm, B* x, int n, cudaStream_t stream);
void write(float* streams, const Connection& connection, const B* update, const B* extra, int n,
           cudaStream_t stream);
void linear_simt(Weight weights, const B* x, void* y, int rows, int cols, int n, bool fp32,
                 cudaStream_t stream);
void activate(B* x, int count, cudaStream_t stream);
void route(const float* logits, Weight bias, int* ids, float* weights, int n, cudaStream_t stream);
void moe(const Layer& layer, const void* const* table, const int* ids, const float* weights,
         const B* input, B* intermediate, B* products, B* result, int n, cudaStream_t stream);

struct Delta {
    B *q, *k, *v, *beta, *decay, *gate, *out;
};

void delta(const Layer& layer, Delta d, B* conv, float* state, int n, cudaStream_t stream);

void norm(const B* x, Weight weight, Weight bias, B* out, int dim, int n, cudaStream_t stream);

struct Attention {
    B *q, *k, *v, *idx_q, *idx_k, *idx_weight, *out;
    unsigned* scores;
    int* top;
    bool fp8_kv = true;
};

// The MTP cache for token t uses its embedding and the hidden row of t-1.
void draft_input(const int* ids, Weight embedding, const B* prior, const B* current, Weight norm_e,
                 Weight norm_h, B* paired, int n, cudaStream_t stream);
void draft_cache(Attention a, B* cache, const int* position, int n, cudaStream_t stream);
void residual_norm(const B* residual, const B* a, const B* b, Weight norm, B* sum, B* out, int n,
                   cudaStream_t stream);

// The graph reads a dynamic base. An eager call knows how many positions it can reach.
void attend(Attention a, B* cache, const int* position, int limit, int n, cudaStream_t stream);

} // namespace ninfer::models::mistral5::kernels
