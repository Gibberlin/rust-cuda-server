#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define QK4_0 32
#define QK8_0 32
#define QK_K 256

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

// 2. Rotary Position Embedding (in-place, supports interleaved LLaMA & split-half NeoX + partial rope_dim)
__global__ void k_rope_f32(float * vec, int n_heads, int head_dim, int rope_dim, int pos, float freq_base, int neox) {
    int h = blockIdx.x;
    int pair = threadIdx.x;
    if (h >= n_heads || pair * 2 >= rope_dim) return;

    float freq = powf(freq_base, -(float)(2 * pair) / (float)rope_dim);
    float angle = (float)pos * freq;
    float c = cosf(angle);
    float s = sinf(angle);

    int base = h * head_dim;
    int i0 = neox ? (base + pair) : (base + pair * 2);
    int i1 = neox ? (base + pair + rope_dim / 2) : (base + pair * 2 + 1);
    float x0 = vec[i0];
    float x1 = vec[i1];
    vec[i0] = x0 * c - x1 * s;
    vec[i1] = x0 * s + x1 * c;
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

// 5b. FP32 Matrix-Vector Multiply (1 warp per output row)
__global__ void k_matvec_f32_f32(const float * W, const float * x, float * y, int rows, int cols) {
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;

    int lane = threadIdx.x & 31;
    const float * row_ptr = W + (size_t)row * cols;

    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        acc += row_ptr[c] * x[c];
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

// 5c. BF16 Matrix-Vector Multiply (1 warp per output row)
__global__ void k_matvec_bf16_f32(const uint16_t * W, const float * x, float * y, int rows, int cols) {
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;

    int lane = threadIdx.x & 31;
    const uint16_t * row_ptr = W + (size_t)row * cols;

    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        uint32_t bits = ((uint32_t)row_ptr[c]) << 16;
        acc += __uint_as_float(bits) * x[c];
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

__device__ __forceinline__ void get_scale_min_k4_dev(int j, const uint8_t * q, uint8_t & sc, uint8_t & m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// 5d. Q4_K Matrix-Vector Multiply (1 warp per output row)
__global__ void k_matvec_q4_k_f32(const uint8_t * W, const float * x, float * y, int rows, int cols) {
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;

    int lane = threadIdx.x & 31;
    int n_blocks = cols / QK_K;
    const uint8_t * row_ptr = W + (size_t)row * n_blocks * 144;

    float acc = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        const uint8_t * blk = row_ptr + (size_t)b * 144;
        uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        uint16_t min_bits = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
        float d = __half2float(__ushort_as_half(d_bits));
        float min_v = __half2float(__ushort_as_half(min_bits));
        const uint8_t * scales = blk + 4;
        const uint8_t * qs = blk + 16;
        const float * xb = x + b * QK_K;

        int is = 0;
        for (int il = 0; il < 4; ++il) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(is, scales, sc1, m1);
            get_scale_min_k4_dev(is + 1, scales, sc2, m2);
            float d1 = d * (float)sc1;
            float min1 = min_v * (float)m1;
            float d2 = d * (float)sc2;
            float min2 = min_v * (float)m2;
            const uint8_t * q_chunk = qs + il * 32;
            int base = il * 64;
            float sum1 = 0.0f, sum2 = 0.0f, xsum1 = 0.0f, xsum2 = 0.0f;
            #pragma unroll
            for (int l = 0; l < 32; ++l) {
                float x1 = xb[base + l];
                float x2 = xb[base + 32 + l];
                sum1 += (float)(q_chunk[l] & 0x0F) * x1;
                sum2 += (float)(q_chunk[l] >> 4) * x2;
                xsum1 += x1;
                xsum2 += x2;
            }
            acc += d1 * sum1 - min1 * xsum1 + d2 * sum2 - min2 * xsum2;
            is += 2;
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

// 5e. Q6_K Matrix-Vector Multiply (1 warp per output row)
__global__ void k_matvec_q6_k_f32(const uint8_t * W, const float * x, float * y, int rows, int cols) {
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;

    int lane = threadIdx.x & 31;
    int n_blocks = cols / QK_K;
    const uint8_t * row_ptr = W + (size_t)row * n_blocks * 210;

    float acc = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        const uint8_t * blk = row_ptr + (size_t)b * 210;
        const uint8_t * ql = blk;
        const uint8_t * qh = blk + 128;
        const int8_t * scales = (const int8_t *)(blk + 192);
        uint16_t d_bits = (uint16_t)blk[208] | ((uint16_t)blk[209] << 8);
        float d = __half2float(__ushort_as_half(d_bits));
        const float * xb = x + b * QK_K;

        float block_sum = 0.0f;
        for (int half = 0; half < 2; ++half) {
            const uint8_t * ql_h = ql + half * 64;
            const uint8_t * qh_h = qh + half * 32;
            const int8_t * sc_h = scales + half * 8;
            const float * xh = xb + half * 128;

            #pragma unroll
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int q1 = (int)((ql_h[l] & 0x0F) | ((qh_h[l] & 0x03) << 4)) - 32;
                int q2 = (int)((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 0x03) << 4)) - 32;
                int q3 = (int)((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4)) - 32;
                int q4 = (int)((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4)) - 32;

                block_sum += (float)sc_h[is] * (float)q1 * xh[l]
                    + (float)sc_h[is + 2] * (float)q2 * xh[l + 32]
                    + (float)sc_h[is + 4] * (float)q3 * xh[l + 64]
                    + (float)sc_h[is + 6] * (float)q4 * xh[l + 96];
            }
        }
        acc += d * block_sum;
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

// 6b. GeGLU/GeLU-tanh: gate[i] = gelu(gate[i]) * up[i]
__global__ void k_gelu_mul_f32(float * gate, const float * up, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float t = tanhf(0.7978845608f * (g + 0.044715f * g * g * g));
        gate[i] = 0.5f * g * (1.0f + t) * up[i];
    }
}

// 6c. Per-head Attention Sigmoid Gate: attn_out[h*hd + d] *= sigmoid(gates[h])
__global__ void k_attn_gate_sigmoid_f32(float * attn_out, const float * gates, int n_head, int head_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_head * head_dim;
    if (idx < total) {
        int h = idx / head_dim;
        float g = 1.0f / (1.0f + expf(-gates[h]));
        attn_out[idx] *= g;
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
    int head_dim,
    int sliding_window
) {
    int h = blockIdx.x;
    if (h >= n_head) return;

    int kv_h = h / (n_head / n_head_kv);
    int kv_dim = n_head_kv * head_dim;
    const float * qh = q + h * head_dim;
    float * oh = out + h * head_dim;

    int start_t = (sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0;

    extern __shared__ float smem[];
    float * scores = smem; // [seq_len]
    float scale = rsqrtf((float)head_dim);

    for (int t = start_t + threadIdx.x; t < seq_len; t += blockDim.x) {
        const __half * kh = k_cache + (size_t)t * kv_dim + kv_h * head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            dot += qh[d] * __half2float(kh[d]);
        }
        scores[t] = dot * scale;
    }

    __shared__ float s_sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = -1e30f;
        for (int t = start_t; t < seq_len; ++t) m = fmaxf(m, scores[t]);
        float sum = 0.0f;
        for (int t = start_t; t < seq_len; ++t) {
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
        for (int t = start_t; t < seq_len; ++t) {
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

void cuda_rope_f32(float * vec, int n_heads, int head_dim, int rope_dim, int pos, float freq_base, int neox, cudaStream_t stream) {
    int n_pairs = rope_dim / 2;
    if (n_pairs > 0) {
        k_rope_f32<<<n_heads, n_pairs, 0, stream>>>(vec, n_heads, head_dim, rope_dim, pos, freq_base, neox);
    }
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

void cuda_matvec_f32_f32(const void * W, const float * x, float * y, int rows, int cols, cudaStream_t stream) {
    int warps_per_block = 8;
    int blocks = (rows + warps_per_block - 1) / warps_per_block;
    k_matvec_f32_f32<<<blocks, warps_per_block * 32, 0, stream>>>((const float *)W, x, y, rows, cols);
}

void cuda_matvec_bf16_f32(const void * W, const float * x, float * y, int rows, int cols, cudaStream_t stream) {
    int warps_per_block = 8;
    int blocks = (rows + warps_per_block - 1) / warps_per_block;
    k_matvec_bf16_f32<<<blocks, warps_per_block * 32, 0, stream>>>((const uint16_t *)W, x, y, rows, cols);
}

void cuda_matvec_q4_k_f32(const void * W, const float * x, float * y, int rows, int cols, cudaStream_t stream) {
    int warps_per_block = 8;
    int blocks = (rows + warps_per_block - 1) / warps_per_block;
    k_matvec_q4_k_f32<<<blocks, warps_per_block * 32, 0, stream>>>((const uint8_t *)W, x, y, rows, cols);
}

void cuda_matvec_q6_k_f32(const void * W, const float * x, float * y, int rows, int cols, cudaStream_t stream) {
    int warps_per_block = 8;
    int blocks = (rows + warps_per_block - 1) / warps_per_block;
    k_matvec_q6_k_f32<<<blocks, warps_per_block * 32, 0, stream>>>((const uint8_t *)W, x, y, rows, cols);
}

static int select_best_cuda_device() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        return -1;
    }
    int best_dev = 0;
    int best_is_discrete = -1;
    size_t best_vram = 0;
    for (int d = 0; d < count; ++d) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) continue;
        int is_discrete = (prop.integrated == 0) ? 1 : 0;
        if (is_discrete > best_is_discrete ||
            (is_discrete == best_is_discrete && prop.totalGlobalMem > best_vram)) {
            best_dev = d;
            best_is_discrete = is_discrete;
            best_vram = prop.totalGlobalMem;
        }
    }
    cudaSetDevice(best_dev);
    return best_dev;
}

int cuda_select_best_device() {
    return select_best_cuda_device();
}

void * cuda_alloc_and_copy(const void * host_ptr, size_t bytes) {
    void * dev = nullptr;
    if (cudaMalloc(&dev, bytes) != cudaSuccess) return nullptr;
    if (host_ptr != nullptr && cudaMemcpy(dev, host_ptr, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(dev);
        return nullptr;
    }
    return dev;
}

void cuda_free_ptr(void * dev_ptr) {
    if (dev_ptr != nullptr) cudaFree(dev_ptr);
}

int cuda_copy_h2d(void * dst, const void * src, size_t bytes) {
    return cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess ? 0 : -1;
}

int cuda_copy_d2d(void * dst, const void * src, size_t bytes) {
    return cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice) == cudaSuccess ? 0 : -1;
}

int cuda_copy_d2h(void * dst, const void * src, size_t bytes) {
    return cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost) == cudaSuccess ? 0 : -1;
}

int cuda_get_device_info(int * count_out, char * name_buf, int name_cap, size_t * free_bytes_out, size_t * total_bytes_out) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        if (count_out) *count_out = 0;
        return -1;
    }
    if (count_out) *count_out = count;
    int dev = select_best_cuda_device();
    if (dev < 0) dev = 0;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess && name_buf && name_cap > 0) {
        int i = 0;
        for (; i < name_cap - 1 && prop.name[i] != '\0'; ++i) {
            name_buf[i] = prop.name[i];
        }
        name_buf[i] = '\0';
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        if (free_bytes_out) *free_bytes_out = free_b;
        if (total_bytes_out) *total_bytes_out = total_b;
    }
    return 0;
}

void cuda_silu_mul_f32(float * gate, const float * up, int n, cudaStream_t stream) {
    int blocks = (n + 255) / 256;
    k_silu_mul_f32<<<blocks, 256, 0, stream>>>(gate, up, n);
}

void cuda_gelu_mul_f32(float * gate, const float * up, int n, cudaStream_t stream) {
    int blocks = (n + 255) / 256;
    k_gelu_mul_f32<<<blocks, 256, 0, stream>>>(gate, up, n);
}

void cuda_attn_gate_sigmoid_f32(float * attn_out, const float * gates, int n_head, int head_dim, cudaStream_t stream) {
    int total = n_head * head_dim;
    int blocks = (total + 255) / 256;
    k_attn_gate_sigmoid_f32<<<blocks, 256, 0, stream>>>(attn_out, gates, n_head, head_dim);
}

void cuda_add_residual_f32(float * dst, const float * src, int n, cudaStream_t stream) {
    int blocks = (n + 255) / 256;
    k_add_residual_f32<<<blocks, 256, 0, stream>>>(dst, src, n);
}

void cuda_kv_cache_update_f16(void * k_cache, void * v_cache, const float * k, const float * v, int pos, int kv_dim, cudaStream_t stream) {
    int blocks = (kv_dim + 255) / 256;
    k_kv_cache_update_f16<<<blocks, 256, 0, stream>>>((__half *)k_cache, (__half *)v_cache, k, v, pos, kv_dim);
}

void cuda_flash_decode_gqa_f32(const float * q, const void * k_cache, const void * v_cache, float * out, int seq_len, int n_head, int n_head_kv, int head_dim, int sliding_window, cudaStream_t stream) {
    size_t smem_bytes = (size_t)seq_len * sizeof(float);
    k_flash_decode_gqa_f32<<<n_head, 128, smem_bytes, stream>>>(q, (const __half *)k_cache, (const __half *)v_cache, out, seq_len, n_head, n_head_kv, head_dim, sliding_window);
}

} // extern "C"
