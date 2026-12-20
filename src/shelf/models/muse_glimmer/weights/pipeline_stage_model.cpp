#include <shelf/models/muse_glimmer/weights/pipeline_stage_model.h>
#include <shelf/models/muse_glimmer/model/config.h>
#include <shelf/models/muse_glimmer/model/executor_definition.h>
#include <shelf/models/muse_glimmer/weights/model_weights.h>
#include <shelf/models/pipeline_stage_model.h>
#include <shelf/weights/weight_bytes.h>

namespace shelf::muse_glimmer {
namespace {

using ::shelf::weights::add_matrix_bytes;

class MuseGlimmerPipelineStageModel final : public shelf::models::PipelineStageModel {
public:
    MuseGlimmerPipelineStageModel(Config config, ModelWeights weights)
        : config_(std::move(config)), weights_(std::move(weights)) {
        const auto& stage = weights_.stage;
        const std::uint32_t lo = stage.enabled ? stage.layers.layer_lo : 0u;
        const std::uint32_t hi = stage.enabled
            ? stage.layers.layer_hi
            : static_cast<std::uint32_t>(config_.num_hidden_layers);
        geometry_.hidden_size = config_.hidden_size;
        geometry_.vocab_size = config_.vocab_size;
        geometry_.num_layers = static_cast<std::uint32_t>(config_.num_hidden_layers);
        kv_geometry_.num_attention_layers = hi - lo;
        kv_geometry_.kv_heads = static_cast<std::uint32_t>(config_.num_key_value_heads);
        kv_geometry_.head_dim = static_cast<std::uint32_t>(config_.head_dim);
        stop_tokens_.push_back(static_cast<std::int32_t>(config_.eos_token_id));
    }

    const ::shelf::runtime::ModelGeometry& geometry() const override { return geometry_; }
    const ::shelf::runtime::KvGeometry& kv_geometry() const override { return kv_geometry_; }
    const ::shelf::state::GdnStatePoolLayout& gdn_layout() const override { return gdn_layout_; }
    const shelf::scheduling::StopTokens& stop_tokens() const override { return stop_tokens_; }

    std::uint64_t weight_bytes() const override {
        std::uint64_t total = 0;
        add_matrix_bytes(total, weights_.embed_tokens);
        add_matrix_bytes(total, weights_.lm_head);
        for (const auto& l : weights_.layers) {
            add_matrix_bytes(total, l.q_proj);
            add_matrix_bytes(total, l.k_proj);
            add_matrix_bytes(total, l.v_proj);
            add_matrix_bytes(total, l.o_proj);
            add_matrix_bytes(total, l.attn_gate_proj);
            add_matrix_bytes(total, l.mlp_gate_proj);
            add_matrix_bytes(total, l.mlp_up_proj);
            add_matrix_bytes(total, l.mlp_down_proj);
            add_matrix_bytes(total, l.index_qk_proj);
            add_matrix_bytes(total, l.index_q_proj);
            add_matrix_bytes(total, l.index_k_proj);
        }
        return total;
    }

    std::uint64_t host_pinned_bytes() const override { return 0; }
    std::size_t token_row_ffn_size() const override { return config_.intermediate_size; }
    bool uses_exl3_linear() const override { return ::shelf::muse_glimmer::uses_exl3_linear(weights_); }
    shelf::weights::Exl3LinearShape exl3_linear_shape() const {
        return ::shelf::muse_glimmer::exl3_linear_shape(weights_);
    }

    Result<::shelf::runtime::ModelDefinition> build_model_definition(
        const ::shelf::runtime::ExecutorConfig& config) const override {
        return ::shelf::muse_glimmer::build_model_definition(
            config_, weights_, config, exl3_linear_shape());
    }

private:
    Config config_;
    ModelWeights weights_;
    ::shelf::runtime::ModelGeometry geometry_;
    ::shelf::runtime::KvGeometry kv_geometry_;
    ::shelf::state::GdnStatePoolLayout gdn_layout_{};
    shelf::scheduling::StopTokens stop_tokens_;
};

}  // namespace

Result<std::unique_ptr<::shelf::runtime::PipelineStageModel>> build_pipeline_stage_model(
    const std::string& model_dir,
    const ::shelf::runtime::PipelineStage& stage,
    gpu::GpuArena& arena,
    hipStream_t stream,
    const shelf::weights::ModelLoadOptions& load_options) {
    auto cfg = read_config(model_dir);
    if (!cfg.ok()) return cfg.status();
    auto w = load_weights(model_dir, cfg.value(), arena, stream,
                          load_options.verify_quantized_payload_crc, stage);
    if (!w.ok()) return w.status();
    return std::unique_ptr<::shelf::runtime::PipelineStageModel>(
        std::make_unique<MuseGlimmerPipelineStageModel>(cfg.release(), w.release()));
}

}  // namespace shelf::muse_glimmer
