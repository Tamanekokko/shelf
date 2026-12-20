#include <shelf/models/muse_glimmer/model/config.h>
#include <shelf/kernels/optimized/qsa.h>

#include <fstream>
#include <nlohmann/json.hpp>

namespace shelf::muse_glimmer {
namespace {

Result<nlohmann::json> read_json(const std::string& model_dir) {
    std::ifstream file(model_dir + "/config.json");
    if (!file)
        return Status::invalid_argument("muse_glimmer: cannot open config.json", __FILE__, __LINE__);
    try {
        auto root = nlohmann::json::parse(file);
        if (!root.is_object())
            return Status::invalid_argument("muse_glimmer: config.json must be an object", __FILE__, __LINE__);
        return root;
    } catch (const nlohmann::json::exception& e) {
        return Status::invalid_argument(
            (std::string("muse_glimmer: invalid config.json: ") + e.what()).c_str(), __FILE__, __LINE__);
    }
}

const nlohmann::json& text_section(const nlohmann::json& root) {
    if (root.contains("text_config") && root["text_config"].is_object()) return root["text_config"];
    return root;
}

}  // namespace

Result<bool> is_muse_glimmer_config(const std::string& model_dir) {
    auto root = read_json(model_dir);
    if (!root.ok()) return root.status();
    const auto& r = root.value();
    if (r.contains("model_type") && r["model_type"].is_string()) {
        const std::string mt = r["model_type"].get<std::string>();
        if (mt == "muse_glimmer" || mt == "muse_glimmer_text") return true;
    }
    return false;
}

Result<Config> read_config(const std::string& model_dir) {
    auto res = read_json(model_dir);
    if (!res.ok()) return res.status();
    const auto& root = res.value();
    const auto& tc = text_section(root);
    try {
        const std::string mt = root.value("model_type", std::string{});
        if (mt != "muse_glimmer" && mt != "muse_glimmer_text")
            return Status::unsupported("muse_glimmer: wrong model_type", __FILE__, __LINE__);
        Config c;
        c.num_hidden_layers = tc.at("num_hidden_layers").get<std::size_t>();
        c.hidden_size = tc.at("hidden_size").get<std::size_t>();
        c.num_attention_heads = tc.at("num_attention_heads").get<std::size_t>();
        c.num_key_value_heads = tc.value("num_key_value_heads", c.num_attention_heads);
        c.head_dim = tc.value("head_dim", c.hidden_size / c.num_attention_heads);
        c.intermediate_size = tc.at("intermediate_size").get<std::size_t>();
        c.vocab_size = tc.at("vocab_size").get<std::size_t>();
        c.max_position_embeddings = tc.value("max_position_embeddings", std::size_t{1048576});
        c.sliding_window = tc.value("sliding_window", std::size_t{2048});
        c.rms_norm_eps = tc.value("rms_norm_eps", 1e-5);
        c.post_norm_eps = tc.value("post_norm_eps", 1e-8);
        c.qk_scale_factor = tc.value("qk_scale_factor", 3.87);
        c.output_multiplier = tc.value("output_multiplier", 1.0);
        c.final_logit_softcapping = tc.value("final_logit_softcapping", 20.0);
        c.eos_token_id = tc.value("eos_token_id", root.value("eos_token_id", 200001u));

        c.is_sliding_layer.assign(c.num_hidden_layers, false);
        if (tc.contains("layer_types") && tc["layer_types"].is_array() &&
            tc["layer_types"].size() == c.num_hidden_layers) {
            for (std::size_t i = 0; i < c.num_hidden_layers; ++i)
                c.is_sliding_layer[i] = (tc["layer_types"][i].get<std::string>() == "sliding_attention");
        }
        c.layer_rope_theta.assign(c.num_hidden_layers, 500000.0);
        if (tc.contains("layer_rope_theta") && tc["layer_rope_theta"].is_array() &&
            tc["layer_rope_theta"].size() == c.num_hidden_layers) {
            for (std::size_t i = 0; i < c.num_hidden_layers; ++i) {
                double th = tc["layer_rope_theta"][i].get<double>();
                c.layer_rope_theta[i] = th;
                if (th > 0.0) c.rope_theta = th;
            }
        }
        if (c.num_hidden_layers == 0 || c.hidden_size == 0 || c.head_dim == 0 ||
            c.num_key_value_heads == 0 || c.num_attention_heads % c.num_key_value_heads != 0)
            return Status::invalid_argument("muse_glimmer: invalid geometry", __FILE__, __LINE__);

        const auto read_qsa_size = [&](const char* flat_key, const char* nested_key,
                                       std::size_t fallback) -> std::size_t {
            if (tc.contains(flat_key) && !tc[flat_key].is_null())
                return tc[flat_key].get<std::size_t>();
            if (tc.contains("indexer") && tc["indexer"].is_object() &&
                tc["indexer"].contains(nested_key) && !tc["indexer"][nested_key].is_null())
                return tc["indexer"][nested_key].get<std::size_t>();
            if (root.contains(flat_key) && !root[flat_key].is_null())
                return root[flat_key].get<std::size_t>();
            return fallback;
        };
        const auto read_qsa_double = [&](const char* flat_key, const char* nested_key,
                                         double fallback) -> double {
            if (tc.contains(flat_key) && !tc[flat_key].is_null())
                return tc[flat_key].get<double>();
            if (tc.contains("indexer") && tc["indexer"].is_object() &&
                tc["indexer"].contains(nested_key) && !tc["indexer"][nested_key].is_null())
                return tc["indexer"][nested_key].get<double>();
            if (root.contains(flat_key) && !root[flat_key].is_null())
                return root[flat_key].get<double>();
            return fallback;
        };

        const std::size_t idx_heads = read_qsa_size("indexer_n_heads", "n_heads", 0u);
        if (idx_heads > 0u) {
            c.indexer.n_heads = idx_heads;
            c.indexer.kv_heads = read_qsa_size("indexer_kv_heads", "kv_heads", 1u);
            c.indexer.head_dim = read_qsa_size("indexer_head_dim", "head_dim",
                                               ::shelf::kernel::kQsaHeadDim);
            c.indexer.budget = read_qsa_size("indexer_budget", "budget", 2048u);
            c.indexer.compress_ratio = read_qsa_size("indexer_compress_ratio", "compress_ratio", 4u);
            c.indexer.rotary_dim = read_qsa_size("indexer_rotary_dim", "rotary_dim", 64u);
            c.indexer.rope_theta = read_qsa_double("indexer_rope_theta", "rope_theta", 10000000.0);

            const bool ratio_pow2 = c.indexer.compress_ratio > 0u &&
                                    (c.indexer.compress_ratio & (c.indexer.compress_ratio - 1u)) == 0u;
            if (c.indexer.kv_heads != 1u ||
                c.indexer.head_dim != ::shelf::kernel::kQsaHeadDim ||
                c.indexer.n_heads > ::shelf::kernel::kQsaSelectMaxHeads ||
                !ratio_pow2 ||
                c.indexer.budget == 0u ||
                (c.indexer.budget % c.indexer.compress_ratio) != 0u ||
                (c.indexer.budget / c.indexer.compress_ratio) > ::shelf::kernel::kQsaSelectMaxTopK ||
                c.indexer.rotary_dim == 0u ||
                (c.indexer.rotary_dim & 1u) != 0u ||
                c.indexer.rotary_dim > c.indexer.head_dim ||
                c.indexer.rope_theta <= 0.0) {
                return Status::invalid_argument(
                    "muse_glimmer: invalid QSA indexer configuration", __FILE__, __LINE__);
            }
        }
        return c;
    } catch (const nlohmann::json::exception& e) {
        return Status::invalid_argument(
            (std::string("muse_glimmer: invalid config: ") + e.what()).c_str(), __FILE__, __LINE__);
    }
}

}  // namespace shelf::muse_glimmer
