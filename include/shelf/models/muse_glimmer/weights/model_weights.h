#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/status.h>
#include <shelf/models/muse_glimmer/model/config.h>
#include <shelf/runtime/tp/pipeline_parallel.h>
#include <shelf/weights/matrix_weight.h>
#include <hip/hip_runtime.h>
#include <string>
#include <vector>

namespace shelf::muse_glimmer {

struct LayerWeights {
    gpu::Tensor input_layernorm;
    gpu::Tensor post_attention_layernorm;
    gpu::Tensor pre_feedforward_layernorm;
    gpu::Tensor post_feedforward_layernorm;
    shelf::weights::MatrixWeight q_proj;
    shelf::weights::MatrixWeight k_proj;
    shelf::weights::MatrixWeight v_proj;
    shelf::weights::MatrixWeight o_proj;
    shelf::weights::MatrixWeight attn_gate_proj;
    shelf::weights::MatrixWeight mlp_gate_proj;
    shelf::weights::MatrixWeight mlp_up_proj;
    shelf::weights::MatrixWeight mlp_down_proj;
    shelf::weights::MatrixWeight index_qk_proj;
    shelf::weights::MatrixWeight index_q_proj;
    shelf::weights::MatrixWeight index_k_proj;
    gpu::Tensor index_q_layernorm;
    gpu::Tensor index_k_layernorm;
    bool has_qsa_indexer = false;
};

struct ModelWeights {
    shelf::weights::MatrixWeight embed_tokens;
    shelf::weights::MatrixWeight lm_head;
    gpu::Tensor final_norm;
    gpu::Tensor unweighted_hidden_zero;
    gpu::Tensor unweighted_head_zero;
    std::vector<LayerWeights> layers;
    shelf::runtime::PipelineStage stage;
    std::uint32_t tp_size = 1u;
    std::uint32_t tp_rank = 0u;
    bool vocab_parallel_lm_head = false;
};

bool uses_exl3_linear(const ModelWeights& weights) noexcept;
shelf::weights::Exl3LinearShape exl3_linear_shape(const ModelWeights& weights) noexcept;

Result<ModelWeights> load_weights(
    const std::string& model_dir,
    const Config& config,
    gpu::GpuArena& arena,
    hipStream_t stream,
    bool verify_payload_crc = false,
    const shelf::runtime::PipelineStage& stage = {},
    std::uint32_t tp_size = 1u,
    std::uint32_t tp_rank = 0u,
    bool vocab_parallel_lm_head = true);

}  // namespace shelf::muse_glimmer
