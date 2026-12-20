#pragma once

#include <shelf/core/status.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace shelf::muse_glimmer {

struct QsaIndexerConfig {
    std::size_t n_heads = 0;
    std::size_t kv_heads = 0;
    std::size_t head_dim = 0;
    std::size_t budget = 0;
    std::size_t compress_ratio = 0;
    std::size_t rotary_dim = 0;
    double rope_theta = 10000000.0;

    bool enabled() const noexcept {
        return n_heads > 0 && head_dim > 0 && compress_ratio > 0 && budget > 0;
    }
};

struct Config {
    std::size_t num_hidden_layers = 0;
    std::size_t hidden_size = 0;
    std::size_t num_attention_heads = 0;
    std::size_t num_key_value_heads = 0;
    std::size_t head_dim = 0;
    std::size_t intermediate_size = 0;
    std::size_t vocab_size = 0;
    std::size_t max_position_embeddings = 0;
    std::size_t sliding_window = 2048;
    double rms_norm_eps = 1e-5;
    double post_norm_eps = 1e-8;
    double qk_scale_factor = 3.87;
    double output_multiplier = 1.0;
    double final_logit_softcapping = 20.0;
    double rope_theta = 500000.0;
    std::uint32_t eos_token_id = 200001u;
    std::vector<bool> is_sliding_layer;
    std::vector<double> layer_rope_theta;
    QsaIndexerConfig indexer;

    bool is_sliding(std::size_t layer) const {
        return layer < is_sliding_layer.size() && is_sliding_layer[layer];
    }
    bool has_rope(std::size_t layer) const {
        return layer < layer_rope_theta.size() && layer_rope_theta[layer] > 0.0;
    }
    bool has_qsa() const noexcept {
        return indexer.enabled();
    }
    std::uint32_t qsa_layer_count(std::uint32_t lo, std::uint32_t hi) const noexcept {
        if (!has_qsa()) return 0u;
        std::uint32_t count = 0u;
        for (std::uint32_t i = lo; i < hi && i < num_hidden_layers; ++i) {
            if (!is_sliding(i)) ++count;
        }
        return count;
    }
};

Result<bool> is_muse_glimmer_config(const std::string& model_dir);
Result<Config> read_config(const std::string& model_dir);

}  // namespace shelf::muse_glimmer
