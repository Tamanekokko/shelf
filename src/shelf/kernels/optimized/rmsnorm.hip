#include <shelf/kernels/optimized/rmsnorm.h>
#include "detail/rmsnorm_device.h"
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cstddef>

namespace shelf::kernel {

extern "C" __global__ __launch_bounds__(256)
void shelf_rmsnorm_bf16_pf_oneplus(RmsNormBf16PfOnePlusArgs args);

extern "C" __global__ __launch_bounds__(256)
void shelf_rmsnorm_f32_pg_direct(RmsNormF32PgDirectArgs args);

extern "C" __global__ __launch_bounds__(256)
void shelf_rmsnorm_bf16_f32_pg_oneplus(RmsNormBf16F32PgOnePlusArgs args);

namespace {

template <RmsNormDataType InT, RmsNormDataType OutT, RmsNormDataType Wt,
          RmsNormWeightLayout WLayout, RmsNormWeightMode WMode>
__device__ __forceinline__ void rmsnorm_block_body(
    const void* input, const void* weight, void* output,
    uint32_t rows, uint32_t features, uint32_t group_size,
    uint32_t input_row_stride, uint32_t output_row_stride, float eps) {
    (void)rows;
    const uint32_t groups = features / group_size;
    const uint32_t work = blockIdx.x;
    const uint32_t row = static_cast<uint32_t>(work / groups);
    const uint32_t gi = static_cast<uint32_t>(work % groups);
    detail::rmsnorm_row_body<InT, OutT, Wt, WLayout, WMode>(
        input, weight, output, row, gi, group_size,
        input_row_stride, output_row_stride, eps);
}

template <RmsNormDataType InT, RmsNormDataType OutT, RmsNormDataType Wt,
          RmsNormWeightLayout WLayout, RmsNormWeightMode WMode>
__global__ __launch_bounds__(256)
void rmsnorm_impl(const void* input, const void* weight, void* output,
                  uint32_t rows, uint32_t features, uint32_t group_size,
                  uint32_t input_row_stride, uint32_t output_row_stride,
                  float eps) {
    rmsnorm_block_body<InT, OutT, Wt, WLayout, WMode>(
        input, weight, output, rows, features, group_size,
        input_row_stride, output_row_stride, eps);
}

template <RmsNormDataType I, RmsNormDataType O, RmsNormDataType W,
          RmsNormWeightLayout L, RmsNormWeightMode M>
hipError_t launch_one(const void* input, const void* weight, void* output,
                      uint32_t rows, uint32_t features, uint32_t group_size,
                      uint32_t input_row_stride, uint32_t output_row_stride,
                      float eps, hipStream_t stream) {
    const uint32_t grid = rmsnorm_bf16_pf_oneplus_grid(rows, features, group_size);
    if (grid == 0u) return hipSuccess;
    const uint32_t block = rmsnorm_bf16_pf_oneplus_block_size(group_size);
    if constexpr (I == RmsNormDataType::BF16 &&
                  O == RmsNormDataType::BF16 &&
                  W == RmsNormDataType::BF16 &&
                  L == RmsNormWeightLayout::PER_FEATURE &&
                  M == RmsNormWeightMode::ONE_PLUS) {
        RmsNormBf16PfOnePlusArgs args{};
        args.input = input;
        args.weight = weight;
        args.output = output;
        args.rows = rows;
        args.features = features;
        args.group_size = group_size;
        args.input_row_stride = input_row_stride;
        args.output_row_stride = output_row_stride;
        args.eps = eps;
        shelf_rmsnorm_bf16_pf_oneplus<<<grid, block, 0, stream>>>(args);
    } else if constexpr (I == RmsNormDataType::BF16 &&
                         O == RmsNormDataType::F32 &&
                         W == RmsNormDataType::BF16 &&
                         L == RmsNormWeightLayout::PER_GROUP &&
                         M == RmsNormWeightMode::ONE_PLUS) {
        RmsNormBf16F32PgOnePlusArgs args{};
        args.input = input;
        args.weight = weight;
        args.output = output;
        args.rows = rows;
        args.features = features;
        args.group_size = group_size;
        args.input_row_stride = input_row_stride;
        args.output_row_stride = output_row_stride;
        args.eps = eps;
        shelf_rmsnorm_bf16_f32_pg_oneplus<<<grid, block, 0, stream>>>(args);
    } else if constexpr (I == RmsNormDataType::F32 &&
                         O == RmsNormDataType::F32 &&
                         W == RmsNormDataType::BF16 &&
                         L == RmsNormWeightLayout::PER_GROUP &&
                         M == RmsNormWeightMode::DIRECT) {
        RmsNormF32PgDirectArgs args{};
        args.input = input;
        args.weight = weight;
        args.output = output;
        args.rows = rows;
        args.features = features;
        args.group_size = group_size;
        args.input_row_stride = input_row_stride;
        args.output_row_stride = output_row_stride;
        args.eps = eps;
        shelf_rmsnorm_f32_pg_direct<<<grid, block, 0, stream>>>(args);
    } else {
        rmsnorm_impl<I, O, W, L, M><<<grid, block, 0, stream>>>(
            input, weight, output, rows, features, group_size,
            input_row_stride, output_row_stride, eps);
    }
    return hipGetLastError();
}

}

extern "C" __global__ __launch_bounds__(256)
void shelf_rmsnorm_bf16_pf_oneplus(
    RmsNormBf16PfOnePlusArgs args) {
    rmsnorm_block_body<RmsNormDataType::BF16, RmsNormDataType::BF16,
                       RmsNormDataType::BF16, RmsNormWeightLayout::PER_FEATURE,
                       RmsNormWeightMode::ONE_PLUS>(
        args.input, args.weight, args.output, args.rows, args.features,
        args.group_size, args.input_row_stride, args.output_row_stride,
        args.eps);
}

extern "C" __global__ __launch_bounds__(256)
void shelf_rmsnorm_bf16_f32_pg_oneplus(
    RmsNormBf16F32PgOnePlusArgs args) {
    rmsnorm_block_body<RmsNormDataType::BF16, RmsNormDataType::F32,
                       RmsNormDataType::BF16, RmsNormWeightLayout::PER_GROUP,
                       RmsNormWeightMode::ONE_PLUS>(
        args.input, args.weight, args.output, args.rows, args.features,
        args.group_size, args.input_row_stride, args.output_row_stride, args.eps);
}

extern "C" __global__ __launch_bounds__(256)
void shelf_rmsnorm_f32_pg_direct(RmsNormF32PgDirectArgs args) {
    rmsnorm_block_body<RmsNormDataType::F32, RmsNormDataType::F32,
                       RmsNormDataType::BF16, RmsNormWeightLayout::PER_GROUP,
                       RmsNormWeightMode::DIRECT>(
        args.input, args.weight, args.output, args.rows, args.features,
        args.group_size, args.input_row_stride, args.output_row_stride,
        args.eps);
}

namespace {
__global__ void rmsnorm_offset_bf16_kernel(
    const __hip_bfloat16* input, const __hip_bfloat16* weight, __hip_bfloat16* output,
    uint32_t features, uint32_t group, uint32_t in_stride, uint32_t out_stride,
    bool per_feature, float eps, float offset) {
    const uint32_t groups = features / group;
    const uint32_t row = blockIdx.x / groups, g = blockIdx.x % groups;
    const uint32_t tid = threadIdx.x;
    const auto* x = input + static_cast<size_t>(row) * in_stride + g * group;
    auto* y = output + static_cast<size_t>(row) * out_stride + g * group;
    __shared__ float inverse;
    __shared__ float partial[256];
    if (group == 128u) {
        // Preserve the correctness reduction order for PLaMo's Q/K head norms.
        // A parallel reduction can cross a BF16 rounding boundary in deeper models.
        if (tid == 0) {
            float sum = 0.f;
            for (uint32_t i = 0; i < group; ++i) {
                const float v = __bfloat162float(x[i]);
                sum += v * v;
            }
            inverse = rsqrtf(sum / static_cast<float>(group) + eps);
        }
    } else {
        float sum = 0.f;
        for (uint32_t i = tid; i < group; i += blockDim.x) {
            const float v = __bfloat162float(x[i]);
            sum += v * v;
        }
        partial[tid] = sum;
        __syncthreads();
        for (uint32_t step = blockDim.x / 2; step; step >>= 1) {
            if (tid < step) partial[tid] += partial[tid + step];
            __syncthreads();
        }
        if (tid == 0) inverse = rsqrtf(partial[0] / static_cast<float>(group) + eps);
    }
    __syncthreads();
    const float inv = inverse;
    const auto* w = weight + (per_feature ? g * group : 0);
    for (uint32_t i = tid; i < group; i += blockDim.x) {
        const float norm = __bfloat162float(__float2bfloat16(__bfloat162float(x[i]) * inv));
        const float scale = __bfloat162float(__float2bfloat16(offset + __bfloat162float(w[i])));
        y[i] = __float2bfloat16(norm * scale);
    }
}
}

namespace {
template <uint32_t kThreads, uint32_t kMaxVec>
__global__ __launch_bounds__(kThreads) void rmsnorm_offset_bf16_vec8_kernel(
    const __hip_bfloat16* __restrict__ input,
    const __hip_bfloat16* __restrict__ weight,
    __hip_bfloat16* __restrict__ output,
    uint32_t features, uint32_t group, uint32_t in_stride, uint32_t out_stride,
    bool per_feature, float eps, float offset) {
    const uint32_t groups = features / group;
    const uint32_t row = blockIdx.x / groups, g = blockIdx.x % groups;
    const uint32_t tid = threadIdx.x;
    const uint32_t vec_n = group >> 3;
    const uint4* __restrict__ x4 =
        reinterpret_cast<const uint4*>(input + static_cast<size_t>(row) * in_stride + g * group);
    const uint4* __restrict__ w4 =
        reinterpret_cast<const uint4*>(weight + (per_feature ? g * group : 0u));
    uint4* __restrict__ y4 =
        reinterpret_cast<uint4*>(output + static_cast<size_t>(row) * out_stride + g * group);

    uint4 xv[kMaxVec];
    float sum = 0.f;
#pragma unroll
    for (uint32_t k = 0u; k < kMaxVec; ++k) {
        const uint32_t idx = tid + k * kThreads;
        if (idx < vec_n) {
            const uint4 v = x4[idx];
            xv[k] = v;
            const __hip_bfloat16* xb = reinterpret_cast<const __hip_bfloat16*>(&v);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float f = __bfloat162float(xb[j]);
                sum += f * f;
            }
        }
    }

    for (uint32_t off = warpSize >> 1; off > 0u; off >>= 1) {
        sum += __shfl_xor(sum, off, warpSize);
    }
    __shared__ float warp_sums[kThreads / 32u];
    const uint32_t lane = tid % warpSize;
    const uint32_t warp_id = tid / warpSize;
    const uint32_t num_warps = kThreads / warpSize;
    if (lane == 0u) warp_sums[warp_id] = sum;
    __syncthreads();

    float total = 0.f;
#pragma unroll
    for (uint32_t w = 0u; w < (kThreads / 32u); ++w) {
        if (w < num_warps) total += warp_sums[w];
    }
    const float inv = rsqrtf(total / static_cast<float>(group) + eps);

#pragma unroll
    for (uint32_t k = 0u; k < kMaxVec; ++k) {
        const uint32_t idx = tid + k * kThreads;
        if (idx < vec_n) {
            const uint4 wv = w4[idx];
            const __hip_bfloat16* xb = reinterpret_cast<const __hip_bfloat16*>(&xv[k]);
            const __hip_bfloat16* wb = reinterpret_cast<const __hip_bfloat16*>(&wv);
            uint4 ov;
            __hip_bfloat16* yb = reinterpret_cast<__hip_bfloat16*>(&ov);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float norm = __bfloat162float(__float2bfloat16(__bfloat162float(xb[j]) * inv));
                const float scale = __bfloat162float(__float2bfloat16(offset + __bfloat162float(wb[j])));
                yb[j] = __float2bfloat16(norm * scale);
            }
            y4[idx] = ov;
        }
    }
}
}  // namespace

hipError_t launch_rmsnorm_offset_bf16(
    const void* input, const void* weight, void* output, uint32_t rows,
    uint32_t features, uint32_t group_size, uint32_t input_stride,
    uint32_t output_stride, bool weight_per_feature, float eps, float offset,
    hipStream_t stream, bool small_group) {
    if (!group_size || !features || features % group_size) return hipErrorInvalidValue;
    const uint32_t blocks = rows * (features / group_size);
    const uintptr_t in_addr = reinterpret_cast<uintptr_t>(input);
    const uintptr_t w_addr = reinterpret_cast<uintptr_t>(weight);
    const uintptr_t out_addr = reinterpret_cast<uintptr_t>(output);
    const bool aligned16 = ((in_addr | w_addr | out_addr) & 15u) == 0u &&
                           (group_size & 7u) == 0u &&
                           (input_stride & 7u) == 0u &&
                           (output_stride & 7u) == 0u;
    if (aligned16 && group_size >= 256u && group_size <= 8192u) {
        if (group_size <= 4096u) {
            rmsnorm_offset_bf16_vec8_kernel<256u, 2u><<<blocks, 256u, 0, stream>>>(
                static_cast<const __hip_bfloat16*>(input), static_cast<const __hip_bfloat16*>(weight),
                static_cast<__hip_bfloat16*>(output), features, group_size, input_stride,
                output_stride, weight_per_feature, eps, offset);
        } else {
            rmsnorm_offset_bf16_vec8_kernel<256u, 4u><<<blocks, 256u, 0, stream>>>(
                static_cast<const __hip_bfloat16*>(input), static_cast<const __hip_bfloat16*>(weight),
                static_cast<__hip_bfloat16*>(output), features, group_size, input_stride,
                output_stride, weight_per_feature, eps, offset);
        }
        return hipGetLastError();
    }
    const uint32_t threads = small_group && group_size == 128u ? 32u : 256u;
    rmsnorm_offset_bf16_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const __hip_bfloat16*>(input), static_cast<const __hip_bfloat16*>(weight),
        static_cast<__hip_bfloat16*>(output), features, group_size, input_stride,
        output_stride, weight_per_feature, eps, offset);
    return hipGetLastError();
}

uint32_t rmsnorm_bf16_pf_oneplus_block_size(uint32_t group_size) noexcept {
    return detail::rmsnorm_block_size(group_size);
}

uint32_t rmsnorm_bf16_pf_oneplus_grid(uint32_t rows, uint32_t features,
                                      uint32_t group_size) noexcept {
    if (group_size == 0u || features == 0u || features % group_size != 0u) {
        return 0u;
    }
    return rows * (features / group_size);
}

hipError_t launch_rmsnorm(
    const void* input,
    RmsNormDataType input_dtype,
    const void* weight,
    RmsNormDataType weight_dtype,
    RmsNormWeightLayout weight_layout,
    RmsNormWeightMode weight_mode,
    void* output,
    RmsNormDataType output_dtype,
    uint32_t rows,
    uint32_t features,
    uint32_t group_size,
    uint32_t input_row_stride,
    uint32_t output_row_stride,
    float eps,
    hipStream_t stream) {
    using T = RmsNormDataType;
    using L = RmsNormWeightLayout;
    using M = RmsNormWeightMode;
    if (group_size == 0u || features == 0u || features % group_size != 0u) {
        return hipErrorInvalidValue;
    }
    if (input_dtype != T::BF16 && input_dtype != T::F32) return hipErrorInvalidValue;
    if (output_dtype != T::BF16 && output_dtype != T::F32) return hipErrorInvalidValue;
    if (weight_dtype != T::BF16) return hipErrorInvalidValue;
    const bool in_b = input_dtype == T::BF16;
    const bool out_b = output_dtype == T::BF16;
    const bool pf = weight_layout == L::PER_FEATURE;
    const bool pg = weight_layout == L::PER_GROUP;
    const bool none = weight_layout == L::NONE;
    const bool op = weight_mode == M::ONE_PLUS;
    if (in_b && out_b) {
        if (pf) {
            if (op) return launch_one<T::BF16, T::BF16, T::BF16, L::PER_FEATURE, M::ONE_PLUS>(
                input, weight, output, rows, features, group_size, input_row_stride, output_row_stride, eps, stream);
            return launch_one<T::BF16, T::BF16, T::BF16, L::PER_FEATURE, M::DIRECT>(
                input, weight, output, rows, features, group_size, input_row_stride, output_row_stride, eps, stream);
        }
        if (pg) {
            if (op) return launch_one<T::BF16, T::BF16, T::BF16, L::PER_GROUP, M::ONE_PLUS>(
                input, weight, output, rows, features, group_size, input_row_stride, output_row_stride, eps, stream);
            return launch_one<T::BF16, T::BF16, T::BF16, L::PER_GROUP, M::DIRECT>(
                input, weight, output, rows, features, group_size, input_row_stride, output_row_stride, eps, stream);
        }
        if (none) return launch_one<T::BF16, T::BF16, T::BF16, L::NONE, M::ONE_PLUS>(
            input, weight, output, rows, features, group_size, input_row_stride, output_row_stride, eps, stream);
        return hipErrorInvalidValue;
    }
    if (in_b && !out_b) {
        if (pf) {
            if (op) return launch_one<T::BF16, T::F32, T::BF16, L::PER_FEATURE, M::ONE_PLUS>(
                input, weight, output, rows, features, group_size, input_row_stride, output_row_stride, eps, stream);
            return launch_one<T::BF16, T::F32, T::BF16, L::PER_FEATURE, M::DIRECT>(
                input, weight, output, rows, features, group_size, input_row_stride, output_row_stride, eps, stream);
        }
        if (pg) {
            if (op) return launch_one<T::BF16, T::F32, T::BF16, L::PER_GROUP, M::ONE_PLUS>(
                input, weight, output, rows, features, group_size, input_row_stride, output_row_stride, eps, stream);
            return launch_one<T::BF16, T::F32, T::BF16, L::PER_GROUP, M::DIRECT>(
                input, weight, output, rows, features, group_size, input_row_stride, output_row_stride, eps, stream);
        }
        return hipErrorInvalidValue;
    }
    if (!in_b && out_b) {
        return hipErrorInvalidValue;
    }
    if (!in_b && !out_b) {
        if (pf) {
            if (op) return launch_one<T::F32, T::F32, T::BF16, L::PER_FEATURE, M::ONE_PLUS>(
                input, weight, output, rows, features, group_size, input_row_stride, output_row_stride, eps, stream);
            return launch_one<T::F32, T::F32, T::BF16, L::PER_FEATURE, M::DIRECT>(
                input, weight, output, rows, features, group_size, input_row_stride, output_row_stride, eps, stream);
        }
        if (pg) {
            if (op) return launch_one<T::F32, T::F32, T::BF16, L::PER_GROUP, M::ONE_PLUS>(
                input, weight, output, rows, features, group_size, input_row_stride, output_row_stride, eps, stream);
            return launch_one<T::F32, T::F32, T::BF16, L::PER_GROUP, M::DIRECT>(
                input, weight, output, rows, features, group_size, input_row_stride, output_row_stride, eps, stream);
        }
        if (none) return launch_one<T::F32, T::F32, T::BF16, L::NONE, M::DIRECT>(
            input, weight, output, rows, features, group_size, input_row_stride, output_row_stride, eps, stream);
        return hipErrorInvalidValue;
    }
    return hipErrorInvalidValue;
}

}
