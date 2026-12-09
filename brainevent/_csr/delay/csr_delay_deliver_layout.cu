// Copyright 2026 BrainX Ecosystem Limited. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================

/*
 * csr_delay_deliver_layout.cu
 * ===========================
 *
 * Per-edge-delay spike delivery on a precomputed delay-major layout
 * (CSRDelayLayout, #203 / #205).
 *
 * The edges of every row are sorted by (delay, column), delays lie in
 * [0, L), and delay_ptr[i * L + d] is
 * the first position of delay d in row i (the segment ends at
 * delay_ptr[i * L + d + 1], or indptr[i + 1] for d = L - 1). A step
 *
 *   for every active row i, for every d, for every edge e of segment (i, d):
 *     ring[(t + d) mod L, off[i] + indices[e]] += w_e * f(x[i])
 *
 * with off = col_offset (a block-diagonal layout keeps narrow block-relative
 * indices, #274) in the _offset entry points, and 0 in the others.
 *
 * runs in two kernels:
 *   1. compact the active rows (x != 0, NaN active) into scratch[0:count],
 *      scratch[n_pre] = count;
 *   2. a persistent grid takes the items (d, active row) in delay-major
 *      order, G lanes per item (G: the power of two in [16, 256] at or above
 *      the mean segment length nse / (n_pre * L)). Concurrent items share one
 *      ring row (t + d) mod L, which stays in L2 while it is updated.
 *
 * Entry points:
 *   csr_delay_deliver_layout_{wt}_{ev}         (no column offset)
 *   csr_delay_deliver_layout_offset_{wt}_{ev}  (one more operand, col_offset)
 *     wt in {f32, f64, f16, bf16}
 *     ev in {bool (int8 events), float (float32 events),
 *            wv (weighted: events of the weight dtype)}
 *   Homogeneous / heterogeneous weights, uint8 / uint16 / int32 indices and
 *   int32 / int64 indptr (and delay_ptr, same dtype) are dispatched at runtime.
 *
 * Operands: ring (L, n_post), events (n_pre,), weights (1,) or (nse,),
 *   indices (nse,) uint8, uint16 or int32, indptr (n_pre + 1,), delay_ptr (n_pre, L),
 *   t (1,) int32 in [0, L), then col_offset (n_pre,) int32 in the _offset entry points;
 *   outputs: ring (aliased to operand 0), scratch (n_pre + 1,) int32.
 */

#include "cuda_common.h"
#include "brainevent/common.h"

// -------------------------------------------------------------------------
// Type helpers
// -------------------------------------------------------------------------

template <typename WT> struct LayoutW;
template <> struct LayoutW<float> {
    using acc = float;
    static __device__ __forceinline__ float read(float x) { return x; }
    static __device__ __forceinline__ void add(float* p, float v) { atomic_add_f32(p, v); }
};
template <> struct LayoutW<double> {
    using acc = double;
    static __device__ __forceinline__ double read(double x) { return x; }
    static __device__ __forceinline__ void add(double* p, double v) { atomic_add_f64(p, v); }
};
template <> struct LayoutW<__half> {
    using acc = float;
    static __device__ __forceinline__ float read(__half x) { return __half2float(x); }
    static __device__ __forceinline__ void add(__half* p, float v) { atomic_add_f16(p, v); }
};
template <> struct LayoutW<__nv_bfloat16> {
    using acc = float;
    static __device__ __forceinline__ float read(__nv_bfloat16 x) { return __bfloat162float(x); }
    static __device__ __forceinline__ void add(__nv_bfloat16* p, float v) { atomic_add_bf16(p, v); }
};

__device__ __forceinline__ float layout_ev_value(int8_t x) { return static_cast<float>(x); }
__device__ __forceinline__ float layout_ev_value(float x) { return x; }
__device__ __forceinline__ double layout_ev_value(double x) { return x; }
__device__ __forceinline__ float layout_ev_value(__half x) { return __half2float(x); }
__device__ __forceinline__ float layout_ev_value(__nv_bfloat16 x) { return __bfloat162float(x); }

// Column-index dtypes: CSRDelayLayout.build stores the narrowest that holds [0, n_post).
#define LAYOUT_DISPATCH_INDICES(DTYPE, IDX_T, ...)                                          \
    [&] {                                                                                   \
        switch (DTYPE) {                                                                    \
            case BE::DType::UInt8: { using IDX_T = uint8_t; __VA_ARGS__ break; }            \
            case BE::DType::UInt16: { using IDX_T = uint16_t; __VA_ARGS__ break; }          \
            case BE::DType::Int32: { using IDX_T = int32_t; __VA_ARGS__ break; }            \
            default:                                                                        \
                BE_CHECK(false) << "[be] csr_delay_deliver_layout requires uint8, uint16 or int32 " \
                                << "indices, got " << BE::dtype_name(DTYPE);                \
        }                                                                                   \
    }()

// Lanes per (delay, row) item, as log2: 16 to 256 (one block).
#define LAYOUT_MIN_GROUP_LOG2 4
#define LAYOUT_MAX_GROUP_LOG2 8

// -------------------------------------------------------------------------
// Kernels
// -------------------------------------------------------------------------

template <typename EVT>
__global__ void __launch_bounds__(256) _layout_compact_kern(
    const EVT* __restrict__ events, int32_t* __restrict__ scratch, int n_pre
) {
    int i = (int)(blockIdx.x * (uint32_t)blockDim.x) + threadIdx.x;
    if (i < n_pre && layout_ev_value(events[i]) != 0) {
        scratch[atomicAdd(&scratch[n_pre], 1)] = i;
    }
}

// FIXED_LOG2 > 0 compiles the lane count in (the common 16-lane case); 0 reads it
// from group_log2 at run time.
template <int FIXED_LOG2, typename IndptrT, typename IdxT, bool HOMO, bool WEIGHTED, typename EVT, typename WT>
__global__ void __launch_bounds__(256) _layout_deliver_kern(
    WT* __restrict__ ring, const EVT* __restrict__ events, const WT* __restrict__ weights,
    const IdxT* __restrict__ indices, const IndptrT* __restrict__ indptr,
    const IndptrT* __restrict__ delay_ptr, const int32_t* __restrict__ col_offset,
    const int32_t* __restrict__ scratch, const int32_t* __restrict__ t_ptr, int n_pre, int L, int n_post,
    int runtime_log2
) {
    using ACC = typename LayoutW<WT>::acc;
    const int group_log2 = FIXED_LOG2 > 0 ? FIXED_LOG2 : runtime_log2;
    const int n_active = scratch[n_pre];
    const int64_t total = static_cast<int64_t>(n_active) * L;
    const int group = 1 << group_log2;
    const int sub = (int)(threadIdx.x & (group - 1));
    const int64_t n_groups = (static_cast<int64_t>(gridDim.x) * blockDim.x) >> group_log2;
    const int t_mod = __ldg(t_ptr);
    const ACC w_homo = HOMO ? LayoutW<WT>::read(weights[0]) : ACC(0);
    for (int64_t item = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> group_log2;
         item < total; item += n_groups) {
        // Delay-major: item -> (d, a) with a fastest, so resident groups share d.
        const int d = static_cast<int>(item / n_active);
        const int a = static_cast<int>(item - static_cast<int64_t>(d) * n_active);
        const int row = scratch[a];
        const int64_t base = static_cast<int64_t>(row) * L + d;
        const IndptrT start = __ldg(&delay_ptr[base]);
        const IndptrT end = (d + 1 < L) ? __ldg(&delay_ptr[base + 1]) : __ldg(&indptr[row + 1]);
        if (start >= end) continue;
        const ACC factor = WEIGHTED ? static_cast<ACC>(layout_ev_value(events[row])) : ACC(1);
        // t_mod + d < 2 L may exceed INT_MAX; compare against L - t_mod instead.
        const int slot = (d >= L - t_mod) ? d - (L - t_mod) : t_mod + d;
        WT* dst = ring + static_cast<int64_t>(slot) * n_post;
        if (col_offset != nullptr) dst += __ldg(&col_offset[row]);
        for (IndptrT p = start + sub; p < end; p += group) {
            const ACC v = HOMO ? w_homo * factor : LayoutW<WT>::read(weights[p]) * factor;
            LayoutW<WT>::add(&dst[static_cast<int32_t>(__ldg(&indices[p]))], v);
        }
    }
}

static int layout_grid_size() {
    static int grid = 0;
    if (grid == 0) {
        int dev = 0, sms = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        grid = (sms > 0 ? sms : 80) * 32;
    }
    return grid;
}

template <typename IndptrT, typename IdxT, bool HOMO, bool WEIGHTED, typename EVT, typename WT>
static void layout_launch(
    WT* ring, const EVT* events, const WT* weights, const IdxT* indices,
    const IndptrT* indptr, const IndptrT* delay_ptr, const int32_t* col_offset, int32_t* scratch,
    const int32_t* t_ptr, int n_pre, int L, int n_post, int64_t nse, cudaStream_t s
) {
    // Lanes per (delay, row) item: the power of two in [16, 256] at or above the mean
    // segment length nse / (n_pre * L), so that long segments (short rings, dense or hub
    // rows) are not walked by 16 lanes while most of the grid idles. Host-side sizes
    // only: no device read.
    const double mean_seg = (double)nse / ((double)n_pre * (double)L);
    int group_log2 = LAYOUT_MIN_GROUP_LOG2;
    while (group_log2 < LAYOUT_MAX_GROUP_LOG2 && (double)(1 << group_log2) < mean_seg) ++group_log2;
    cudaMemsetAsync(scratch + n_pre, 0, sizeof(int32_t), s);
    _layout_compact_kern<EVT><<<(n_pre + 255) / 256, 256, 0, s>>>(events, scratch, n_pre);
    if (group_log2 == LAYOUT_MIN_GROUP_LOG2) {
        _layout_deliver_kern<LAYOUT_MIN_GROUP_LOG2, IndptrT, IdxT, HOMO, WEIGHTED, EVT, WT>
            <<<layout_grid_size(), 256, 0, s>>>(
            ring, events, weights, indices, indptr, delay_ptr, col_offset, scratch, t_ptr, n_pre, L, n_post,
            group_log2);
    } else {
        _layout_deliver_kern<0, IndptrT, IdxT, HOMO, WEIGHTED, EVT, WT><<<layout_grid_size(), 256, 0, s>>>(
            ring, events, weights, indices, indptr, delay_ptr, col_offset, scratch, t_ptr, n_pre, L, n_post,
            group_log2);
    }
}

// -------------------------------------------------------------------------
// FFI entry points
// -------------------------------------------------------------------------

#define FFI_CSR_DELAY_DELIVER_LAYOUT(SUFFIX, WEIGHT_C_T, EVENT_C_T, WEIGHTED)                \
static void csr_delay_deliver_layout_body##SUFFIX(                                           \
    const BE::Tensor& events,                                                                \
    const BE::Tensor& weights,                                                               \
    const BE::Tensor& indices,                                                               \
    const BE::Tensor& indptr,                                                                \
    const BE::Tensor& delay_ptr,                                                             \
    const BE::Tensor& t,                                                                     \
    const BE::Tensor* col_offset,                                                            \
    BE::Tensor& out_ring,                                                                    \
    BE::Tensor& scratch,                                                                     \
    int64_t stream                                                                           \
) {                                                                                          \
    BE_CHECK(delay_ptr.dtype() == indptr.dtype())                                            \
        << "[be] csr_delay_deliver_layout requires delay_ptr with the indptr dtype, got "    \
        << BE::dtype_name(delay_ptr.dtype());                                                \
    BE_CHECK(t.dtype() == BE::DType::Int32)                                                  \
        << "[be] csr_delay_deliver_layout requires an int32 t, got "                         \
        << BE::dtype_name(t.dtype());                                                        \
    BE_CHECK(scratch.dtype() == BE::DType::Int32)                                            \
        << "[be] csr_delay_deliver_layout requires an int32 scratch buffer";                 \
    BE_CHECK(out_ring.ndim() == 2) << "[be] csr_delay_deliver_layout ring must be 2-D";      \
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);                                 \
    int L = static_cast<int>(out_ring.size(0));                                              \
    int n_post = static_cast<int>(out_ring.size(1));                                         \
    int n_pre = static_cast<int>(indptr.size(0)) - 1;                                        \
    BE_CHECK(scratch.size(0) == static_cast<int64_t>(n_pre) + 1)                             \
        << "[be] csr_delay_deliver_layout scratch must have n_pre + 1 entries";              \
    BE_CHECK(delay_ptr.size(0) == static_cast<int64_t>(n_pre) * L)                           \
        << "[be] csr_delay_deliver_layout delay_ptr must have n_pre * L entries";            \
    if (col_offset != nullptr) {                                                             \
        BE_CHECK(col_offset->dtype() == BE::DType::Int32)                                    \
            << "[be] csr_delay_deliver_layout requires an int32 col_offset, got "            \
            << BE::dtype_name(col_offset->dtype());                                          \
        BE_CHECK(col_offset->size(0) == static_cast<int64_t>(n_pre))                         \
            << "[be] csr_delay_deliver_layout col_offset must have n_pre entries";           \
    }                                                                                        \
    int64_t nse = static_cast<int64_t>(indices.size(0));                                     \
    if (n_pre <= 0 || nse == 0 || L <= 0 || n_post <= 0) return;                             \
    bool homo = (weights.size(0) == 1);                                                      \
    WEIGHT_C_T* d_ring = static_cast<WEIGHT_C_T*>(out_ring.data_ptr());                      \
    const EVENT_C_T* d_ev = static_cast<const EVENT_C_T*>(events.data_ptr());                \
    const WEIGHT_C_T* d_w = static_cast<const WEIGHT_C_T*>(weights.data_ptr());              \
    int32_t* d_scratch = static_cast<int32_t*>(scratch.data_ptr());                          \
    const int32_t* d_t = static_cast<const int32_t*>(t.data_ptr());                          \
    const int32_t* d_off = col_offset == nullptr                                             \
        ? nullptr : static_cast<const int32_t*>(col_offset->data_ptr());                     \
    LAYOUT_DISPATCH_INDICES(indices.dtype(), IdxT, {                                        \
    const IdxT* d_idx = static_cast<const IdxT*>(indices.data_ptr());                       \
    BE_DISPATCH_CSR_INDPTR(indptr.dtype(), IndptrT, {                                        \
        const IndptrT* d_ipt = static_cast<const IndptrT*>(indptr.data_ptr());               \
        const IndptrT* d_dptr = static_cast<const IndptrT*>(delay_ptr.data_ptr());           \
        if (homo) {                                                                          \
            layout_launch<IndptrT, IdxT, true, WEIGHTED, EVENT_C_T, WEIGHT_C_T>(             \
                d_ring, d_ev, d_w, d_idx, d_ipt, d_dptr, d_off, d_scratch, d_t, n_pre, L, n_post, nse, s); \
        } else {                                                                             \
            layout_launch<IndptrT, IdxT, false, WEIGHTED, EVENT_C_T, WEIGHT_C_T>(            \
                d_ring, d_ev, d_w, d_idx, d_ipt, d_dptr, d_off, d_scratch, d_t, n_pre, L, n_post, nse, s); \
        }                                                                                    \
    });                                                                                      \
    });                                                                                      \
}                                                                                            \
void csr_delay_deliver_layout##SUFFIX(                                                       \
    const BE::Tensor ring,                                                                   \
    const BE::Tensor events,                                                                 \
    const BE::Tensor weights,                                                                \
    const BE::Tensor indices,                                                                \
    const BE::Tensor indptr,                                                                 \
    const BE::Tensor delay_ptr,                                                              \
    const BE::Tensor t,                                                                      \
    BE::Tensor out_ring,                                                                     \
    BE::Tensor scratch,                                                                      \
    int64_t stream                                                                           \
) {                                                                                          \
    csr_delay_deliver_layout_body##SUFFIX(                                                   \
        events, weights, indices, indptr, delay_ptr, t, nullptr, out_ring, scratch, stream); \
}                                                                                            \
void csr_delay_deliver_layout_offset##SUFFIX(                                                \
    const BE::Tensor ring,                                                                   \
    const BE::Tensor events,                                                                 \
    const BE::Tensor weights,                                                                \
    const BE::Tensor indices,                                                                \
    const BE::Tensor indptr,                                                                 \
    const BE::Tensor delay_ptr,                                                              \
    const BE::Tensor t,                                                                      \
    const BE::Tensor col_offset,                                                             \
    BE::Tensor out_ring,                                                                     \
    BE::Tensor scratch,                                                                      \
    int64_t stream                                                                           \
) {                                                                                          \
    csr_delay_deliver_layout_body##SUFFIX(                                                   \
        events, weights, indices, indptr, delay_ptr, t, &col_offset, out_ring, scratch,      \
        stream);                                                                             \
}

// @BE csr_delay_deliver_layout_f32_bool arg arg arg arg arg arg arg ret ret stream
// @BE csr_delay_deliver_layout_offset_f32_bool arg arg arg arg arg arg arg arg ret ret stream
FFI_CSR_DELAY_DELIVER_LAYOUT(_f32_bool, float, int8_t, false)
// @BE csr_delay_deliver_layout_f32_float arg arg arg arg arg arg arg ret ret stream
// @BE csr_delay_deliver_layout_offset_f32_float arg arg arg arg arg arg arg arg ret ret stream
FFI_CSR_DELAY_DELIVER_LAYOUT(_f32_float, float, float, false)
// @BE csr_delay_deliver_layout_f32_wv arg arg arg arg arg arg arg ret ret stream
// @BE csr_delay_deliver_layout_offset_f32_wv arg arg arg arg arg arg arg arg ret ret stream
FFI_CSR_DELAY_DELIVER_LAYOUT(_f32_wv, float, float, true)
// @BE csr_delay_deliver_layout_f64_bool arg arg arg arg arg arg arg ret ret stream
// @BE csr_delay_deliver_layout_offset_f64_bool arg arg arg arg arg arg arg arg ret ret stream
FFI_CSR_DELAY_DELIVER_LAYOUT(_f64_bool, double, int8_t, false)
// @BE csr_delay_deliver_layout_f64_float arg arg arg arg arg arg arg ret ret stream
// @BE csr_delay_deliver_layout_offset_f64_float arg arg arg arg arg arg arg arg ret ret stream
FFI_CSR_DELAY_DELIVER_LAYOUT(_f64_float, double, float, false)
// @BE csr_delay_deliver_layout_f64_wv arg arg arg arg arg arg arg ret ret stream
// @BE csr_delay_deliver_layout_offset_f64_wv arg arg arg arg arg arg arg arg ret ret stream
FFI_CSR_DELAY_DELIVER_LAYOUT(_f64_wv, double, double, true)
// @BE csr_delay_deliver_layout_f16_bool arg arg arg arg arg arg arg ret ret stream
// @BE csr_delay_deliver_layout_offset_f16_bool arg arg arg arg arg arg arg arg ret ret stream
FFI_CSR_DELAY_DELIVER_LAYOUT(_f16_bool, __half, int8_t, false)
// @BE csr_delay_deliver_layout_f16_float arg arg arg arg arg arg arg ret ret stream
// @BE csr_delay_deliver_layout_offset_f16_float arg arg arg arg arg arg arg arg ret ret stream
FFI_CSR_DELAY_DELIVER_LAYOUT(_f16_float, __half, float, false)
// @BE csr_delay_deliver_layout_f16_wv arg arg arg arg arg arg arg ret ret stream
// @BE csr_delay_deliver_layout_offset_f16_wv arg arg arg arg arg arg arg arg ret ret stream
FFI_CSR_DELAY_DELIVER_LAYOUT(_f16_wv, __half, __half, true)
// @BE csr_delay_deliver_layout_bf16_bool arg arg arg arg arg arg arg ret ret stream
// @BE csr_delay_deliver_layout_offset_bf16_bool arg arg arg arg arg arg arg arg ret ret stream
FFI_CSR_DELAY_DELIVER_LAYOUT(_bf16_bool, __nv_bfloat16, int8_t, false)
// @BE csr_delay_deliver_layout_bf16_float arg arg arg arg arg arg arg ret ret stream
// @BE csr_delay_deliver_layout_offset_bf16_float arg arg arg arg arg arg arg arg ret ret stream
FFI_CSR_DELAY_DELIVER_LAYOUT(_bf16_float, __nv_bfloat16, float, false)
// @BE csr_delay_deliver_layout_bf16_wv arg arg arg arg arg arg arg ret ret stream
// @BE csr_delay_deliver_layout_offset_bf16_wv arg arg arg arg arg arg arg arg ret ret stream
FFI_CSR_DELAY_DELIVER_LAYOUT(_bf16_wv, __nv_bfloat16, __nv_bfloat16, true)
