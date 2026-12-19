#include <shelf/models/muse_glimmer/model/config.h>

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
        return c;
    } catch (const nlohmann::json::exception& e) {
        return Status::invalid_argument(
            (std::string("muse_glimmer: invalid config: ") + e.what()).c_str(), __FILE__, __LINE__);
    }
}

}  // namespace shelf::muse_glimmer
