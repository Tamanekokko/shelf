#include <shelf/models/muse_glimmer/model/lower_to_primitives.h>
#include <shelf/models/common/emitter.h>
#include <shelf/models/common/qwen_backbone/qsa/indexer_lowering.h>
#include <shelf/models/common/qwen_backbone/weight_slot.h>

#include <cmath>
#include <cstdint>
#include <string>

namespace shelf::muse_glimmer {
namespace RT = shelf::runtime;

Result<::shelf::runtime::LoweredPrimitives> lower_to_primitives(
    const Config& c, const ModelWeights& w, std::uint32_t max_context_tokens) {
    if (w.layers.size() != c.num_hidden_layers || c.head_dim == 0 ||
        c.num_key_value_heads == 0 || c.num_attention_heads % c.num_key_value_heads != 0)
        return Status::invalid_argument("muse_glimmer: invalid lowering geometry", __FILE__, __LINE__);

    const bool stage_enabled = w.stage.enabled;
    const uint32_t layer_lo = stage_enabled ? w.stage.layers.layer_lo : 0u;
    const uint32_t layer_hi = stage_enabled
        ? w.stage.layers.layer_hi
        : static_cast<uint32_t>(c.num_hidden_layers);
    if (layer_lo >= layer_hi || layer_hi > c.num_hidden_layers)
        return Status::invalid_argument("muse_glimmer: invalid pipeline stage range", __FILE__, __LINE__);
    const bool first_stage = !stage_enabled || w.stage.first();
    const bool last_stage = !stage_enabled || w.stage.last(static_cast<uint32_t>(c.num_hidden_layers));

    const uint32_t tp_size = w.tp_size == 0u ? 1u : w.tp_size;
    const uint32_t tp_rank = w.tp_rank;
    const bool tp_active = tp_size > 1u;
    if (tp_active &&
        (c.num_attention_heads % tp_size != 0u ||
         c.num_key_value_heads % tp_size != 0u ||
         c.intermediate_size % tp_size != 0u ||
         tp_rank >= tp_size)) {
        return Status::invalid_argument("muse_glimmer: invalid TP lowering geometry", __FILE__, __LINE__);
    }

    const uint32_t local_q_heads = static_cast<uint32_t>(c.num_attention_heads / tp_size);
    const uint32_t local_kv_heads = static_cast<uint32_t>(c.num_key_value_heads / tp_size);
    const uint32_t h = static_cast<uint32_t>(c.hidden_size);
    const uint32_t d = static_cast<uint32_t>(c.head_dim);
    const uint32_t q = local_q_heads * d;
    const uint32_t kv = local_kv_heads * d;
    const uint32_t f = static_cast<uint32_t>(c.intermediate_size / tp_size);

    ::shelf::runtime::LoweredPrimitives lowered;
    auto& pg = lowered.graph;
    ::shelf::models::Emitter em{pg};

    auto weight = [&](const shelf::weights::MatrixWeight& m) {
        lowered.weights.push_back(::shelf::qwen_backbone::make_weight_slot(m));
        return static_cast<uint32_t>(lowered.weights.size() - 1);
    };
    auto param = [&](const gpu::Tensor& t) {
        RT::StaticParameterSlot p{};
        p.device_ptr = t.data();
        p.elements = t.ndim() == 1 ? static_cast<uint32_t>(t.dim(0)) : 0;
        p.dtype = RT::ValueDType::BF16;
        lowered.parameters.push_back(p);
        return static_cast<uint32_t>(lowered.parameters.size() - 1);
    };
    const uint32_t p_zero_h = param(w.unweighted_hidden_zero);
    const uint32_t p_zero_d = param(w.unweighted_head_zero);

    auto norm_p = [&](RT::ValueId input, uint32_t width, uint32_t group,
                      uint32_t pidx, float offset, float eps, const std::string& name,
                      RT::ValueRowDomain domain = RT::ValueRowDomain::TOKEN_ROWS) {
        RT::RmsNormNode node;
        node.shape = RT::RowwiseShapeKey{width};
        node.eps = eps;
        node.group_size = group;
        node.parameter_index = pidx;
        node.weight_mode = RT::RmsNormWeightMode::OFFSET_BF16;
        node.weight_offset = offset;
        auto out = em.value(width, RT::ValueDType::BF16, domain);
        em.emit(RT::PrimitiveNode{node}, {input}, {out});
        pg.nodes.back().debug_name = name;
        return out;
    };
    auto residual = [&](RT::ValueId a, RT::ValueId b, const std::string& name,
                        uint32_t cvec_layer = UINT32_MAX) {
        auto out = em.value(h);
        RT::ResidualAddNode rn{RT::RowwiseShapeKey{h}, cvec_layer};
        em.emit(RT::PrimitiveNode{rn}, {a, b}, {out});
        pg.nodes.back().debug_name = name;
        return out;
    };

    RT::ValueId x{0};
    if (first_stage) {
        auto tokens = em.value(0, RT::ValueDType::I32);
        auto emb_raw = em.value(h);
        RT::EmbeddingLookupNode emb;
        emb.vocab_size = w.embed_tokens.rows;
        emb.hidden_size = h;
        emb.weight_shape = {w.embed_tokens.rows, w.embed_tokens.cols};
        emb.weight_index = weight(w.embed_tokens);
        em.emit(RT::PrimitiveNode{emb}, {tokens}, {emb_raw});
        pg.nodes.back().debug_name = "embedding";
        pg.external_inputs.push_back(tokens);
        x = norm_p(emb_raw, h, h, p_zero_h, 1.0f, static_cast<float>(c.rms_norm_eps), "embed_norm");
    } else {
        x = em.value(h);
        pg.external_inputs.push_back(x);
    }

    const RT::AttentionShapeKey attn{local_q_heads, local_kv_heads, d, d};
    const float attn_scale = static_cast<float>(c.qk_scale_factor / std::sqrt(static_cast<double>(d)));
    const float rms_eps = static_cast<float>(c.rms_norm_eps);
    const float post_eps = static_cast<float>(c.post_norm_eps);
    const uint32_t effective_max_ctx = max_context_tokens != 0u ? max_context_tokens : 512u;
    uint32_t next_qsa_state = 0u;

    for (uint32_t i = layer_lo; i < layer_hi; ++i) {
        const auto& l = w.layers[i];
        const uint32_t local_idx = i - layer_lo;
        const std::string p = "L" + std::to_string(i) + ".";
        lowered.layer_input_values.emplace_back(i, x);

        auto n = norm_p(x, h, h, param(l.input_layernorm), 1.0f, rms_eps, p + "input_layernorm");
        auto qraw = em.linear(l.q_proj, weight(l.q_proj), n);
        pg.nodes.back().debug_name = p + "q_proj";
        auto kraw = em.linear(l.k_proj, weight(l.k_proj), n);
        pg.nodes.back().debug_name = p + "k_proj";
        auto v = em.linear(l.v_proj, weight(l.v_proj), n);
        pg.nodes.back().debug_name = p + "v_proj";

        auto qn = norm_p(qraw, q, d, p_zero_d, 1.0f, rms_eps, p + "q_norm");
        auto kn = norm_p(kraw, kv, d, p_zero_d, 1.0f, rms_eps, p + "k_norm");

        RT::ValueId qr = qn;
        RT::ValueId kr = kn;
        if (c.has_rope(i)) {
            RT::RoPENode rope{attn, d, d, static_cast<float>(c.layer_rope_theta[i]), 1.0f, 0u, true};
            qr = em.unary(RT::PrimitiveNode{rope}, qn, q);
            pg.nodes.back().debug_name = p + "q_rope";
            kr = em.unary(RT::PrimitiveNode{rope}, kn, kv);
            pg.nodes.back().debug_name = p + "k_rope";
        }

        auto state = pg.alloc_state(RT::PrimitiveStateKind::KV_CACHE, local_idx);
        em.emit(RT::PrimitiveNode{RT::KvAppendNode{attn, local_idx}}, {kr, v}, {}, {}, {state});
        pg.nodes.back().debug_name = p + "kv_append";

        auto context = em.value(q);
        RT::PagedAttentionNode pan{attn, attn_scale, local_idx};
        pan.sliding_window = c.is_sliding(i) ? static_cast<uint32_t>(c.sliding_window) : 0u;
        if (c.has_qsa() && !c.is_sliding(i) && l.has_qsa_indexer) {
            const uint32_t ratio = static_cast<uint32_t>(c.indexer.compress_ratio);
            const uint32_t blocks = (effective_max_ctx + ratio - 1u) / ratio;
            const uint32_t mask_bytes = ((blocks + 31u) / 32u) * 4u;
            ::shelf::qwen_backbone::QsaIndexerGeometry geo;
            geo.hidden = h;
            geo.heads = static_cast<uint32_t>(c.indexer.n_heads);
            geo.head_dim = static_cast<uint32_t>(c.indexer.head_dim);
            geo.rotary_dim = static_cast<uint32_t>(c.indexer.rotary_dim);
            geo.compress_ratio = ratio;
            geo.blocks = blocks;
            geo.top_k = static_cast<uint32_t>(c.indexer.budget / c.indexer.compress_ratio);
            geo.mask_bytes = mask_bytes;
            geo.state_index = next_qsa_state++;
            geo.theta = static_cast<float>(c.indexer.rope_theta);
            geo.position_scale = 1.0f;
            geo.eps = rms_eps;
            geo.pre_pool_key_norm = false;

            ::shelf::qwen_backbone::QsaIndexerWeights idx_w;
            ::shelf::qwen_backbone::QsaIndexerIndices idx_i;
            if (l.index_qk_proj.rows > 0u) {
                idx_w.qk_proj = &l.index_qk_proj;
                idx_i.w_qk_proj = weight(l.index_qk_proj);
            } else {
                idx_w.q_proj = &l.index_q_proj;
                idx_w.k_proj = &l.index_k_proj;
                idx_i.w_q_proj = weight(l.index_q_proj);
                idx_i.w_k_proj = weight(l.index_k_proj);
            }
            idx_i.p_q_norm = param(l.index_q_layernorm);
            idx_i.p_k_norm = param(l.index_k_layernorm);

            auto qsa_out = ::shelf::qwen_backbone::emit_qsa_indexer(
                em, geo, idx_w, idx_i, n, p.c_str());
            if (!qsa_out.ok()) return qsa_out.status();

            pan.has_block_mask = true;
            pan.mask_bytes = pg.value_features(qsa_out.value().mask);
            pan.block_size = ratio;
            em.emit(RT::PrimitiveNode{pan}, {qr, qsa_out.value().mask}, {context}, {state});
        } else {
            em.emit(RT::PrimitiveNode{pan}, {qr}, {context}, {state});
        }
        pg.nodes.back().debug_name = p + "attention";

        auto gate_lin = em.linear(l.attn_gate_proj, weight(l.attn_gate_proj), n);
        pg.nodes.back().debug_name = p + "attn_gate_proj";
        auto gate_sig = em.unary(RT::PrimitiveNode{RT::SigmoidNode{RT::RowwiseShapeKey{q}}}, gate_lin, q);
        pg.nodes.back().debug_name = p + "attn_gate_sigmoid";
        auto gated = em.value(q);
        em.emit(RT::PrimitiveNode{RT::MulNode{RT::RowwiseShapeKey{q}}}, {context, gate_sig}, {gated});
        pg.nodes.back().debug_name = p + "attn_gated";

        auto out = em.linear(l.o_proj, weight(l.o_proj), gated);
        pg.nodes.back().debug_name = p + "o_proj";
        if (tp_active) pg.nodes.back().tp_combine = 1;
        out = norm_p(out, h, h, param(l.post_attention_layernorm), 1.0f, post_eps, p + "post_attn_norm");
        auto ar = residual(x, out, p + "attn_residual", i);

        auto n2 = norm_p(ar, h, h, param(l.pre_feedforward_layernorm), 1.0f, rms_eps, p + "pre_ffn_norm");
        auto mg = em.linear(l.mlp_gate_proj, weight(l.mlp_gate_proj), n2);
        pg.nodes.back().debug_name = p + "mlp_gate";
        auto mu = em.linear(l.mlp_up_proj, weight(l.mlp_up_proj), n2);
        pg.nodes.back().debug_name = p + "mlp_up";
        auto sw = em.value(f);
        em.emit(RT::PrimitiveNode{RT::SwiGluNode{RT::RowwiseShapeKey{f}, true}}, {mg, mu}, {sw});
        pg.nodes.back().debug_name = p + "mlp_swiglu";
        auto md = em.linear(l.mlp_down_proj, weight(l.mlp_down_proj), sw);
        pg.nodes.back().debug_name = p + "mlp_down";
        if (tp_active) pg.nodes.back().tp_combine = 1;
        md = norm_p(md, h, h, param(l.post_feedforward_layernorm), 1.0f, post_eps, p + "post_ffn_norm");
        x = residual(ar, md, p + "output", i);
        lowered.layer_output_values.emplace_back(i, x);
    }

    if (!last_stage) {
        pg.external_outputs = {x};
        return lowered;
    }

    auto selected = em.value(h, RT::ValueDType::BF16, RT::ValueRowDomain::OUTPUT_ROWS);
    em.emit(RT::PrimitiveNode{RT::OutputGatherNode{RT::RowwiseShapeKey{h}}}, {x}, {selected});
    pg.nodes.back().debug_name = "selected_hidden";

    auto normalized = norm_p(selected, h, h, param(w.final_norm), 0.0f, rms_eps,
                             "final_norm", RT::ValueRowDomain::OUTPUT_ROWS);
    const uint32_t lm_idx = weight(w.lm_head);
    const uint32_t global_vocab = static_cast<uint32_t>(c.vocab_size);
    const bool vocab_parallel = tp_active && w.vocab_parallel_lm_head &&
                                w.lm_head.rows * tp_size == global_vocab;
    const uint32_t out_vocab = vocab_parallel ? global_vocab : w.lm_head.rows;
    RT::ValueId logits_bf16{0};
    if (vocab_parallel) {
        logits_bf16 = em.value(out_vocab, RT::ValueDType::BF16, RT::ValueRowDomain::OUTPUT_ROWS);
        RT::LinearNode ln;
        ln.shape = RT::MatrixwiseShapeKey{w.lm_head.rows, w.lm_head.cols};
        ln.weight_index = lm_idx;
        ln.out_dtype = RT::ValueDType::BF16;
        em.emit(RT::PrimitiveNode{ln}, {normalized}, {logits_bf16});
        pg.nodes.back().debug_name = "logits_bf16";
        pg.nodes.back().tp_combine = 1;
        pg.nodes.back().tp_combine_local_cols = w.lm_head.rows;
        lowered.weights[lm_idx].output_col_offset = tp_rank * w.lm_head.rows;
        lowered.weights[lm_idx].output_col_total = out_vocab;
    } else {
        logits_bf16 = em.linear(w.lm_head, lm_idx, normalized);
        pg.nodes.back().debug_name = "logits_bf16";
    }

    auto logits = em.value(out_vocab, RT::ValueDType::F32, RT::ValueRowDomain::OUTPUT_ROWS);
    RT::ScaleNode sc{RT::RowwiseShapeKey{out_vocab},
                     static_cast<float>(c.output_multiplier),
                     static_cast<float>(c.final_logit_softcapping)};
    em.emit(RT::PrimitiveNode{sc}, {logits_bf16}, {logits});
    pg.nodes.back().debug_name = "logits";

    auto sampled = em.value(1, RT::ValueDType::I32, RT::ValueRowDomain::OUTPUT_ROWS);
    em.emit(RT::PrimitiveNode{RT::SamplingNode{out_vocab}}, {logits}, {sampled});
    pg.nodes.back().debug_name = "sampled";

    pg.external_outputs = {selected, logits, sampled, x};
    return lowered;
}

}  // namespace shelf::muse_glimmer
