#include <shelf/models/muse_glimmer/weights/model_weights.h>

#include <shelf/quantization/weight_format.h>
#include <shelf/weights/weight_store.h>

#include <cstdint>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace shelf::muse_glimmer {
namespace {

using shelf::quantization::WeightFormat;
using shelf::weights::MatrixLoadRequest;
using shelf::weights::WeightStore;

Result<gpu::Tensor> alloc_zero_bf16(std::size_t len, gpu::GpuArena& arena, hipStream_t stream) {
    const std::size_t bytes = len * sizeof(std::uint16_t);
    auto alloc = arena.allocate_aligned(bytes, 256);
    if (!alloc.ok()) return alloc.status();
    const hipError_t herr = hipMemsetAsync(alloc.value().data(), 0, bytes, stream);
    if (herr != hipSuccess)
        return Status::hip_error("muse_glimmer: zero buffer memset", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    return gpu::Tensor::create<std::uint16_t>(alloc.value(), {len}, {1});
}

}  // namespace

bool uses_exl3_linear(const ModelWeights& w) noexcept {
    for (const auto& l : w.layers) {
        if (l.q_proj.encoding == shelf::weights::MatrixEncoding::Exl3) return true;
    }
    return false;
}

Result<ModelWeights> load_weights(
    const std::string& dir,
    const Config& cfg,
    gpu::GpuArena& arena,
    hipStream_t stream,
    bool verify_payload_crc,
    const shelf::runtime::PipelineStage& stage) {
    auto store_res = WeightStore::open(dir, verify_payload_crc);
    if (!store_res.ok()) return store_res.status();
    const WeightStore store = store_res.release();

    const bool stage_enabled = stage.enabled;
    const std::uint32_t layer_lo = stage_enabled ? stage.layers.layer_lo : 0u;
    const std::uint32_t layer_hi = stage_enabled
        ? stage.layers.layer_hi
        : static_cast<std::uint32_t>(cfg.num_hidden_layers);
    if (layer_lo >= layer_hi || layer_hi > cfg.num_hidden_layers)
        return Status::invalid_argument("muse_glimmer: invalid pipeline stage range", __FILE__, __LINE__);
    const bool first_stage = !stage_enabled || stage.first();
    const bool last_stage = !stage_enabled || stage.last(static_cast<std::uint32_t>(cfg.num_hidden_layers));

    const std::string base = store.has_tensor("model.language_model.layers.0.input_layernorm.weight")
        ? "model.language_model."
        : "model.";

    auto check = [&](const std::string& name,
                     std::initializer_list<std::uint64_t> shape,
                     bool linear,
                     bool allow_int8_w32 = false) -> Status {
        auto info_res = store.probe(name);
        if (!info_res.ok()) return info_res.status();
        const auto& info = info_res.value();
        const bool format_ok =
            info.format == WeightFormat::Bf16 ||
            (linear && info.format == WeightFormat::Exl3Mul24) ||
            (allow_int8_w32 && info.format == WeightFormat::Int8W32);
        if (info.shape != std::vector<std::uint64_t>(shape) || !format_ok) {
            return Status::invalid_argument(
                ("muse_glimmer: invalid tensor shape or format: " + name).c_str(), __FILE__, __LINE__);
        }
        if (info.format == WeightFormat::Exl3Mul24 && info.exl3_half_rate) {
            return Status::unsupported(
                ("muse_glimmer: EXL3 requires integer-rate mul24: " + name).c_str(), __FILE__, __LINE__);
        }
        return Status::make_ok();
    };

    const std::uint64_t h = cfg.hidden_size;
    const std::uint64_t q = cfg.num_attention_heads * cfg.head_dim;
    const std::uint64_t kv = cfg.num_key_value_heads * cfg.head_dim;
    const std::uint64_t f = cfg.intermediate_size;
    const std::uint64_t vocab = cfg.vocab_size;

    Status st = Status::make_ok();
    if (first_stage) {
        st = check(base + "embed_tokens.weight", {vocab, h}, false, true);
        if (!st.ok()) return st;
    }
    if (last_stage) {
        st = check("lm_head.weight", {vocab, h}, true, true);
        if (!st.ok()) return st;
        st = check(base + "norm.weight", {h}, false);
        if (!st.ok()) return st;
    }
    for (std::uint32_t i = layer_lo; i < layer_hi; ++i) {
        const std::string p = base + "layers." + std::to_string(i) + ".";
        for (const char* n : {"input_layernorm.weight", "post_attention_layernorm.weight",
                              "pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight"}) {
            st = check(p + n, {h}, false);
            if (!st.ok()) return st;
        }
        for (const auto& item : std::initializer_list<std::pair<const char*, std::pair<std::uint64_t, std::uint64_t>>>{
                 {"self_attn.q_proj.weight", {q, h}},
                 {"self_attn.k_proj.weight", {kv, h}},
                 {"self_attn.v_proj.weight", {kv, h}},
                 {"self_attn.o_proj.weight", {h, q}},
                 {"self_attn.gate_proj.weight", {q, h}},
                 {"mlp.gate_proj.weight", {f, h}},
                 {"mlp.up_proj.weight", {f, h}},
                 {"mlp.down_proj.weight", {h, f}}}) {
            st = check(p + item.first, {item.second.first, item.second.second}, true);
            if (!st.ok()) return st;
        }
    }

    auto load_mat = [&](const std::string& name, shelf::weights::MatrixWeight& dst) -> Status {
        MatrixLoadRequest req;
        req.logical_name = name;
        auto r = store.load_matrix(req, arena, nullptr, stream);
        if (!r.ok()) return r.status();
        dst = r.release();
        return Status::make_ok();
    };
    auto load_vec = [&](const std::string& name, gpu::Tensor& dst) -> Status {
        auto r = store.load_vector(name, arena, stream);
        if (!r.ok()) return r.status();
        dst = r.release();
        return Status::make_ok();
    };

    ModelWeights w;
    w.stage = stage;
    auto z_h = alloc_zero_bf16(cfg.hidden_size, arena, stream);
    if (!z_h.ok()) return z_h.status();
    w.unweighted_hidden_zero = z_h.release();
    auto z_d = alloc_zero_bf16(cfg.head_dim, arena, stream);
    if (!z_d.ok()) return z_d.status();
    w.unweighted_head_zero = z_d.release();

    if (first_stage) {
        st = load_mat(base + "embed_tokens.weight", w.embed_tokens);
        if (!st.ok()) return st;
    }
    if (last_stage) {
        st = load_mat("lm_head.weight", w.lm_head);
        if (!st.ok()) return st;
        st = load_vec(base + "norm.weight", w.final_norm);
        if (!st.ok()) return st;
    }
    w.layers.resize(cfg.num_hidden_layers);
    for (std::uint32_t i = layer_lo; i < layer_hi; ++i) {
        auto& l = w.layers[i];
        const std::string p = base + "layers." + std::to_string(i) + ".";
        for (const auto& item : std::initializer_list<std::pair<const char*, gpu::Tensor*>>{
                 {"input_layernorm.weight", &l.input_layernorm},
                 {"post_attention_layernorm.weight", &l.post_attention_layernorm},
                 {"pre_feedforward_layernorm.weight", &l.pre_feedforward_layernorm},
                 {"post_feedforward_layernorm.weight", &l.post_feedforward_layernorm}}) {
            st = load_vec(p + item.first, *item.second);
            if (!st.ok()) return st;
        }
        for (const auto& item : std::initializer_list<std::pair<const char*, shelf::weights::MatrixWeight*>>{
                 {"self_attn.q_proj.weight", &l.q_proj},
                 {"self_attn.k_proj.weight", &l.k_proj},
                 {"self_attn.v_proj.weight", &l.v_proj},
                 {"self_attn.o_proj.weight", &l.o_proj},
                 {"self_attn.gate_proj.weight", &l.attn_gate_proj},
                 {"mlp.gate_proj.weight", &l.mlp_gate_proj},
                 {"mlp.up_proj.weight", &l.mlp_up_proj},
                 {"mlp.down_proj.weight", &l.mlp_down_proj}}) {
            st = load_mat(p + item.first, *item.second);
            if (!st.ok()) return st;
        }
    }
    return w;
}

}  // namespace shelf::muse_glimmer
