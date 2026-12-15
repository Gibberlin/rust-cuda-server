#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define QK4_0 32
#define QK8_0 32

struct block_q4_0 {
    __half d;
    uint8_t qs[QK4_0 / 2];
};

struct block_q8_0 {
    __half d;
    int8_t qs[QK8_0];
};

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

// 1. RMSNorm: out[i] = x[i] * rsqrt(mean(x^2) + eps) * w[i]
__global__ void k_rmsnorm_f32(const float * x, const float * w, float * out, int n, float eps) {
    __shared__ float s_inv_rms;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = x[i];
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);

    __shared__ float warp_sums[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = ss;
    __syncthreads();

    if (threadIdx.x == 0) {
        float total = 0.0f;
        int n_warps = (blockDim.x + 31) >> 5;
        for (int i = 0; i < n_warps; ++i) total += warp_sums[i];
        s_inv_rms = rsqrtf(total / (float)n + eps);
    }
    __syncthreads();

    float inv = s_inv_rms;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        out[i] = x[i] * inv * w[i];
    }
}

// 2. Rotary Position Embedding (in-place)
__global__ void k_rope_f32(float * vec, int n_heads, int head_dim, int pos, float freq_base) {
    int h = blockIdx.x;
    int pair = threadIdx.x;
    if (h >= n_heads || pair * 2 >= head_dim) return;

    float freq = powf(freq_base, -(float)(2 * pair) / (float)head_dim);
    float angle = (float)pos * freq;
    float c = cosf(angle);
    float s = sinf(angle);

    int base = h * head_dim + pair * 2;
    float x0 = vec[base];
    float x1 = vec[base + 1];
    vec[base]     = x0 * c - x1 * s;
    vec[base + 1] = x0 * s + x1 * c;
}

// 3. Quantized Q4_0 Matrix-Vector Multiply (1 warp per output row)
__global__ void k_matvec_q4_0_f32(const block_q4_0 * W, const float * x, float * y, int rows, int cols) {
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;

    int lane = threadIdx.x & 31;
    int n_blocks = cols / QK4_0;
    const block_q4_0 * row_ptr = W + (size_t)row * n_blocks;

    float acc = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        float d = __half2float(row_ptr[b].d);
        const uint8_t * qs = row_ptr[b].qs;
        const float * xb = x + b * QK4_0;
        float sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint8_t byte = qs[j];
            float q0 = (float)((int)(byte & 0x0F) - 8);
            float q1 = (float)((int)(byte >> 4) - 8);
            sum += q0 * xb[j] + q1 * xb[j + 16];
        }
        acc += d * sum;
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

// 4. Quantized Q8_0 Matrix-Vector Multiply (1 warp per output row)
__global__ void k_matvec_q8_0_f32(const block_q8_0 * W, const float * x, float * y, int rows, int cols) {
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;

    int lane = threadIdx.x & 31;
    int n_blocks = cols / QK8_0;
    const block_q8_0 * row_ptr = W + (size_t)row * n_blocks;

    float acc = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        float d = __half2float(row_ptr[b].d);
        const int8_t * qs = row_ptr[b].qs;
        const float * xb = x + b * QK8_0;
        float sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < QK8_0; ++j) {
            sum += (float)qs[j] * xb[j];
        }
        acc += d * sum;
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

// 5. FP16 Matrix-Vector Multiply (1 warp per output row)
__global__ void k_matvec_f16_f32(const __half * W, const float * x, float * y, int rows, int cols) {
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;

    int lane = threadIdx.x & 31;
    const __half * row_ptr = W + (size_t)row * cols;

    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        acc += __half2float(row_ptr[c]) * x[c];
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

// 6. SwiGLU: gate[i] = silu(gate[i]) * up[i]
__global__ void k_silu_mul_f32(float * gate, const float * up, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float silu = g / (1.0f + expf(-g));
        gate[i] = silu * up[i];
    }
}

// 7. Residual Add: dst[i] += src[i]
__global__ void k_add_residual_f32(float * dst, const float * src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// 8. KV Cache Update + GQA Flash-Decode Attention (1 block per query head)
__global__ void k_kv_cache_update_f16(__half * k_cache, __half * v_cache, const float * k, const float * v, int pos, int kv_dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kv_dim) {
        size_t off = (size_t)pos * kv_dim + i;
        k_cache[off] = __float2half(k[i]);
        v_cache[off] = __float2half(v[i]);
    }
}

__global__ void k_flash_decode_gqa_f32(
    const float * q,
    const __half * k_cache,
    const __half * v_cache,
    float * out,
    int seq_len,
    int n_head,
    int n_head_kv,
    int head_dim
) {
    int h = blockIdx.x;
    if (h >= n_head) return;

    int kv_h = h / (n_head / n_head_kv);
    int kv_dim = n_head_kv * head_dim;
    const float * qh = q + h * head_dim;
    float * oh = out + h * head_dim;

    extern __shared__ float smem[];
    float * scores = smem; // [seq_len]
    float scale = rsqrtf((float)head_dim);

    float max_score = -1e30f;
    for (int t = threadIdx.x; t < seq_len; t += blockDim.x) {
        const __half * kh = k_cache + (size_t)t * kv_dim + kv_h * head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            dot += qh[d] * __half2float(kh[d]);
        }
        dot *= scale;
        scores[t] = dot;
        max_score = fmaxf(max_score, dot);
    }

    __shared__ float s_max;
    __shared__ float s_sum;
    // Single-thread reduction for simplicity; warp-reduce for production.
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = -1e30f;
        for (int t = 0; t < seq_len; ++t) m = fmaxf(m, scores[t]);
        s_max = m;
        float sum = 0.0f;
        for (int t = 0; t < seq_len; ++t) {
            float p = expf(scores[t] - m);
            scores[t] = p;
            sum += p;
        }
        s_sum = 1.0f / sum;
    }
    __syncthreads();

    float inv_sum = s_sum;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < seq_len; ++t) {
            const __half * vh = v_cache + (size_t)t * kv_dim + kv_h * head_dim;
            acc += scores[t] * __half2float(vh[d]);
        }
        oh[d] = acc * inv_sum;
    }
}

extern "C" {

void cuda_rmsnorm_f32(const float * x, const float * w, float * out, int n, float eps, cudaStream_t stream) {
    k_rmsnorm_f32<<<1, 256, 0, stream>>>(x, w, out, n, eps);
}

void cuda_rope_f32(float * vec, int n_heads, int head_dim, int pos, float freq_base, cudaStream_t stream) {
    k_rope_f32<<<n_heads, head_dim / 2, 0, stream>>>(vec, n_heads, head_dim, pos, freq_base);
}

void cuda_matvec_q4_0_f32(const void * W, const float * x, float * y, int rows, int cols, cudaStream_t stream) {
    int warps_per_block = 8;
    int blocks = (rows + warps_per_block - 1) / warps_per_block;
    k_matvec_q4_0_f32<<<blocks, warps_per_block * 32, 0, stream>>>((const block_q4_0 *)W, x, y, rows, cols);
}

void cuda_matvec_q8_0_f32(const void * W, const float * x, float * y, int rows, int cols, cudaStream_t stream) {
    int warps_per_block = 8;
    int blocks = (rows + warps_per_block - 1) / warps_per_block;
    k_matvec_q8_0_f32<<<blocks, warps_per_block * 32, 0, stream>>>((const block_q8_0 *)W, x, y, rows, cols);
}

void cuda_matvec_f16_f32(const void * W, const float * x, float * y, int rows, int cols, cudaStream_t stream) {
    int warps_per_block = 8;
    int blocks = (rows + warps_per_block - 1) / warps_per_block;
    k_matvec_f16_f32<<<blocks, warps_per_block * 32, 0, stream>>>((const __half *)W, x, y, rows, cols);
}

void cuda_silu_mul_f32(float * gate, const float * up, int n, cudaStream_t stream) {
    int blocks = (n + 255) / 256;
    k_silu_mul_f32<<<blocks, 256, 0, stream>>>(gate, up, n);
}

void cuda_add_residual_f32(float * dst, const float * src, int n, cudaStream_t stream) {
    int blocks = (n + 255) / 256;
    k_add_residual_f32<<<blocks, 256, 0, stream>>>(dst, src, n);
}

void cuda_kv_cache_update_f16(void * k_cache, void * v_cache, const float * k, const float * v, int pos, int kv_dim, cudaStream_t stream) {
    int blocks = (kv_dim + 255) / 256;
    k_kv_cache_update_f16<<<blocks, 256, 0, stream>>>((__half *)k_cache, (__half *)v_cache, k, v, pos, kv_dim);
}

void cuda_flash_decode_gqa_f32(const float * q, const void * k_cache, const void * v_cache, float * out, int seq_len, int n_head, int n_head_kv, int head_dim, cudaStream_t stream) {
    size_t smem_bytes = (size_t)seq_len * sizeof(float);
    k_flash_decode_gqa_f32<<<n_head, 128, smem_bytes, stream>>>(q, (const __half *)k_cache, (const __half *)v_cache, out, seq_len, n_head, n_head_kv, head_dim);
}

} // extern "C"
