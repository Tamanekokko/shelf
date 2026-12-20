#include <shelf/models/muse_glimmer/weights/tp_rank_model.h>
#include <shelf/inference/state/qsa_state_pool.h>
#include <shelf/models/muse_glimmer/model/config.h>
#include <shelf/models/muse_glimmer/model/executor_definition.h>
#include <shelf/models/muse_glimmer/weights/model_weights.h>
#include <shelf/models/tp_rank_model.h>
#include <shelf/weights/weight_bytes.h>

namespace shelf::muse_glimmer {
namespace {

using ::shelf::weights::add_matrix_bytes;

class MuseGlimmerTpRankModel final : public shelf::models::TpRankModel {
public:
    MuseGlimmerTpRankModel(Config config,
                           ModelWeights weights,
                           ::shelf::runtime::TensorParallelContext context,
                           std::uint32_t max_context_tokens)
        : config_(std::move(config)),
          weights_(std::move(weights)),
          context_(context),
          max_context_tokens_(max_context_tokens) {
        const auto& stage = weights_.stage;
        const std::uint32_t lo = stage.enabled ? stage.layers.layer_lo : 0u;
        const std::uint32_t hi = stage.enabled
            ? stage.layers.layer_hi
            : static_cast<std::uint32_t>(config_.num_hidden_layers);
        geometry_.hidden_size = config_.hidden_size;
        geometry_.vocab_size = config_.vocab_size;
        geometry_.num_layers = static_cast<std::uint32_t>(config_.num_hidden_layers);
        kv_geometry_.num_attention_layers = hi - lo;
        kv_geometry_.kv_heads = context_.local_key_value_heads;
        kv_geometry_.head_dim = static_cast<std::uint32_t>(config_.head_dim);
        stop_tokens_.push_back(static_cast<std::int32_t>(config_.eos_token_id));
    }

    const ::shelf::runtime::ModelGeometry& geometry() const override { return geometry_; }
    const ::shelf::runtime::TensorParallelContext& context() const override { return context_; }
    const ::shelf::runtime::KvGeometry& kv_geometry() const override { return kv_geometry_; }
    const ::shelf::state::GdnStatePoolLayout& gdn_layout() const override { return gdn_layout_; }
    const shelf::scheduling::StopTokens& stop_tokens() const override { return stop_tokens_; }

    const shelf::weights::MatrixWeight* lm_head() const override { return &weights_.lm_head; }
    const shelf::weights::MatrixWeight* embed_tokens() const override {
        return &weights_.embed_tokens;
    }

    std::uint64_t weight_bytes() const override {
        std::uint64_t total = 0;
        if (!weights_.embed_tokens.host_resident) add_matrix_bytes(total, weights_.embed_tokens);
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

    std::size_t prefix_capture_reserve_bytes(
        std::size_t max_scheduled_requests) const override {
        const auto& stage = weights_.stage;
        const std::uint32_t lo = stage.enabled ? stage.layers.layer_lo : 0u;
        const std::uint32_t hi = stage.enabled
            ? stage.layers.layer_hi
            : static_cast<std::uint32_t>(config_.num_hidden_layers);
        const std::uint32_t qsa_layers = config_.qsa_layer_count(lo, hi);
        if (qsa_layers == 0u) return 0u;
        const std::uint32_t ratio = static_cast<std::uint32_t>(config_.indexer.compress_ratio);
        const std::uint32_t blocks = (max_context_tokens_ + ratio - 1u) / ratio;
        const auto layout = ::shelf::state::QsaKeyStatePoolLayout::make(
            qsa_layers, static_cast<std::uint32_t>(config_.indexer.head_dim), ratio, blocks);
        return ::shelf::state::qsa_key_state_pool_bytes(
                   static_cast<std::uint32_t>(max_scheduled_requests), layout,
                   ::shelf::state::QsaPoolStorage::PrefixCapture)
            .total();
    }

    bool uses_qsa_state() const override {
        const auto& stage = weights_.stage;
        const std::uint32_t lo = stage.enabled ? stage.layers.layer_lo : 0u;
        const std::uint32_t hi = stage.enabled
            ? stage.layers.layer_hi
            : static_cast<std::uint32_t>(config_.num_hidden_layers);
        return config_.qsa_layer_count(lo, hi) > 0u;
    }

    std::uint64_t host_pinned_bytes() const override { return 0; }
    std::size_t token_row_ffn_size() const override { return config_.intermediate_size; }
    bool uses_exl3_linear() const override {
        return ::shelf::muse_glimmer::uses_exl3_linear(weights_);
    }
    shelf::weights::Exl3LinearShape exl3_linear_shape() const override {
        return ::shelf::muse_glimmer::exl3_linear_shape(weights_);
    }

    Result<::shelf::runtime::ModelDefinition> build_model_definition(
        const ::shelf::runtime::ExecutorConfig& config) const override {
        return ::shelf::muse_glimmer::build_model_definition(
            config_, weights_, config, exl3_linear_shape());
    }

    const Config* muse_glimmer_config() const override { return &config_; }
    const ModelWeights* muse_glimmer_weights() const override { return &weights_; }

private:
    Config config_;
    ModelWeights weights_;
    ::shelf::runtime::TensorParallelContext context_;
    ::shelf::runtime::ModelGeometry geometry_;
    ::shelf::runtime::KvGeometry kv_geometry_;
    ::shelf::state::GdnStatePoolLayout gdn_layout_{};
    shelf::scheduling::StopTokens stop_tokens_;
    std::uint32_t max_context_tokens_ = 512u;
};

}  // namespace

Result<std::unique_ptr<::shelf::runtime::TpRankModel>> build_tp_rank_model(
    const ::shelf::runtime::TpRankRuntimeConfig& config,
    gpu::GpuArena& arena,
    hipStream_t stream) {
    if (config.tp_size == 0u || config.tp_rank >= config.tp_size) {
        return Status::invalid_argument("muse_glimmer: invalid tp_size or tp_rank",
                                        __FILE__, __LINE__);
    }
    auto cfg_res = read_config(config.model_dir);
    if (!cfg_res.ok()) return cfg_res.status();
    const Config& cfg = cfg_res.value();

    const bool shard_lm_head =
        config.load_options.vocab_parallel_lm_head &&
        config.tp_size > 1u &&
        (cfg.vocab_size % config.tp_size) == 0u;

    auto w_res = load_weights(
        config.model_dir,
        cfg,
        arena,
        stream,
        config.load_options.verify_quantized_payload_crc,
        config.pipeline_stage,
        config.tp_size,
        config.tp_rank,
        shard_lm_head);
    if (!w_res.ok()) return w_res.status();

    ::shelf::runtime::TensorParallelContext ctx;
    ctx.tp_size = config.tp_size;
    ctx.tp_rank = config.tp_rank;
    ctx.ep_size = 1u;
    ctx.ep_rank = 0u;
    ctx.local_attention_heads = static_cast<std::uint32_t>(cfg.num_attention_heads / config.tp_size);
    ctx.local_key_value_heads = static_cast<std::uint32_t>(cfg.num_key_value_heads / config.tp_size);
    ctx.local_intermediate_size = static_cast<std::uint32_t>(cfg.intermediate_size / config.tp_size);
    ctx.vocab_parallel_lm_head = w_res.value().vocab_parallel_lm_head;
    ctx.local_vocab_size = ctx.vocab_parallel_lm_head
        ? static_cast<std::uint32_t>(cfg.vocab_size / config.tp_size)
        : static_cast<std::uint32_t>(cfg.vocab_size);

    return std::unique_ptr<::shelf::runtime::TpRankModel>(
        std::make_unique<MuseGlimmerTpRankModel>(cfg_res.release(), w_res.release(), ctx,
                                                 config.max_seq_len + 1u));
}

}  // namespace shelf::muse_glimmer
