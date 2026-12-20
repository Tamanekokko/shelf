#include <shelf/models/muse_glimmer/model/executor_definition.h>
#include <shelf/models/muse_glimmer/model/lower_to_primitives.h>

namespace shelf::muse_glimmer {

Result<shelf::runtime::ModelDefinition> build_model_definition(
    const Config& config,
    const ModelWeights& weights,
    const shelf::runtime::ExecutorConfig& executor_config,
    const shelf::weights::Exl3LinearShape& exl3_linear_shape) {
    auto lowered = lower_to_primitives(config, weights);
    if (!lowered.ok()) return lowered.status();

    const bool stage_enabled = weights.stage.enabled;
    const std::uint32_t layer_lo = stage_enabled ? weights.stage.layers.layer_lo : 0u;
    const std::uint32_t layer_hi = stage_enabled
        ? weights.stage.layers.layer_hi
        : static_cast<std::uint32_t>(config.num_hidden_layers);
    const std::uint32_t local_layers = layer_hi - layer_lo;

    shelf::runtime::ModelDefinition definition;
    auto& input = definition.input;
    input.model.geometry.hidden_size = config.hidden_size;
    input.model.geometry.vocab_size = config.vocab_size;
    input.model.geometry.num_layers = static_cast<std::uint32_t>(config.num_hidden_layers);
    if (!stage_enabled || weights.stage.first()) {
        input.model.embed_tokens = &weights.embed_tokens;
    }
    input.lowered = lowered.release();

    const std::uint32_t tp_size = weights.tp_size == 0u ? 1u : weights.tp_size;
    auto& resolved = definition.config;
    resolved = executor_config;
    resolved.exl3_linear_shape = exl3_linear_shape;

    shelf::runtime::EffectiveRopeProfile local;
    local.theta = config.rope_theta;
    local.rotary_dim = static_cast<std::uint32_t>(config.head_dim);
    local.float32_frequencies = true;
    resolved.rope_profiles = {local};

    resolved.rope.rotary_dim = static_cast<std::uint32_t>(config.head_dim);
    resolved.rope.legacy_theta = static_cast<float>(config.rope_theta);
    resolved.kv.head_dim = static_cast<std::uint32_t>(config.head_dim);
    resolved.kv.kv_heads = static_cast<std::uint32_t>(config.num_key_value_heads / tp_size);
    resolved.kv.num_attention_layers = local_layers;
    resolved.stop_tokens = {static_cast<std::int32_t>(config.eos_token_id)};
    return definition;
}

}  // namespace shelf::muse_glimmer
