from __future__ import annotations
import math
from typing_extensions import override
import torch
from ..model.config import Config, no_default
from ..model.model import Model
from ..util.rope import RopeStyle
from ..modules import RMSNorm, Embedding, TransformerBlock, Attention, GatedMLP, Linear
from ..modules.attn import prepare_for_attn


class MuseGlimmerConfig(Config):
    arch_string = "MuseGlimmerForConditionalGeneration"

    def __init__(self, directory: str, **kwargs):
        super().__init__(directory, {"text": MuseGlimmerModel}, **kwargs)

        self.vocab_size = self.read_cfg(int, "text_config->vocab_size", 202048)
        self.hidden_size = self.read_cfg(int, "text_config->hidden_size", no_default)
        self.intermediate_size = self.read_cfg(int, "text_config->intermediate_size", no_default)
        self.num_hidden_layers = self.read_cfg(int, "text_config->num_hidden_layers", no_default)
        self.num_q_heads = self.read_cfg(int, "text_config->num_attention_heads", no_default)
        self.num_kv_heads = self.read_cfg(int, "text_config->num_key_value_heads", self.num_q_heads)
        self.head_dim = self.read_cfg(int, "text_config->head_dim", self.hidden_size // self.num_q_heads)
        self.rms_norm_eps = self.read_cfg(float, "text_config->rms_norm_eps", 1e-5)
        self.post_norm_eps = self.read_cfg(float, "text_config->post_norm_eps", 1e-8)
        self.qk_scale_factor = self.read_cfg(float, "text_config->qk_scale_factor", 3.87)
        self.output_multiplier = self.read_cfg(float, "text_config->output_multiplier", 1.0)
        self.final_logit_softcapping = self.read_cfg(float, "text_config->final_logit_softcapping", 20.0)
        self.sliding_window = self.read_cfg(int, "text_config->sliding_window", 2048)
        self.tie_word_embeddings = self.read_cfg(bool, "text_config->tie_word_embeddings", False)

        layer_types = self.read_cfg(list, "text_config->layer_types", None)
        self.swa_pattern = [
            (self.sliding_window - 1) if t == "sliding_attention" else -1
            for t in (layer_types or ["full_attention"] * self.num_hidden_layers)
        ]
        self.layer_rope_theta = self.read_cfg(
            list, "text_config->layer_rope_theta", [500000.0] * self.num_hidden_layers
        )
        self.rope_settings_local = self.read_rope_settings_default(
            RopeStyle.NEOX, config_dict=self.config_dict.get("text_config", self.config_dict)
        )


class MuseGlimmerModel(Model):
    config_class = MuseGlimmerConfig

    def __init__(self, config: MuseGlimmerConfig, key_prefix: str = "model.language_model", **kwargs):
        super().__init__(config, **kwargs)
        sm_scale = config.qk_scale_factor / math.sqrt(config.head_dim)

        self.modules += [
            Embedding(
                config=config,
                key=f"{key_prefix}.embed_tokens",
                vocab_size=config.vocab_size,
                hidden_size=config.hidden_size,
            ),
            RMSNorm(
                config=config,
                key=f"{key_prefix}.embed_norm",
                rms_norm_eps=config.rms_norm_eps,
                unweighted=True,
            ),
        ]

        self.first_block_idx = len(self.modules)

        for idx in range(config.num_hidden_layers):
            has_rope = bool(config.layer_rope_theta[idx])
            self.modules.append(
                TransformerBlock(
                    config=config,
                    key=f"{key_prefix}.layers.{idx}",
                    layer_idx=idx,
                    attn_norm=RMSNorm(
                        config=config,
                        key=f"{key_prefix}.layers.{idx}.input_layernorm",
                        rms_norm_eps=config.rms_norm_eps,
                        constant_bias=1.0,
                    ),
                    attn=Attention(
                        config=config,
                        key=f"{key_prefix}.layers.{idx}.self_attn",
                        layer_idx=idx,
                        hidden_size=config.hidden_size,
                        head_dim=config.head_dim,
                        num_q_heads=config.num_q_heads,
                        num_kv_heads=config.num_kv_heads,
                        rope_settings=config.rope_settings_local if has_rope else None,
                        sm_scale=sm_scale,
                        sliding_window=config.swa_pattern[idx],
                        key_q="q_proj",
                        key_k="k_proj",
                        key_v="v_proj",
                        key_o="o_proj",
                        key_g="gate_proj",
                        full_gate=True,
                        qmap="block.attn",
                        q_norm=RMSNorm(
                            config=config,
                            key=f"{key_prefix}.layers.{idx}.self_attn.q_norm",
                            rms_norm_eps=config.rms_norm_eps,
                            unweighted=True,
                        ),
                        k_norm=RMSNorm(
                            config=config,
                            key=f"{key_prefix}.layers.{idx}.self_attn.k_norm",
                            rms_norm_eps=config.rms_norm_eps,
                            unweighted=True,
                        ),
                        out_dtype=torch.float,
                    ),
                    attn_post_norm=RMSNorm(
                        config=config,
                        key=f"{key_prefix}.layers.{idx}.post_attention_layernorm",
                        rms_norm_eps=config.post_norm_eps,
                        constant_bias=1.0,
                    ),
                    mlp_norm=RMSNorm(
                        config=config,
                        key=f"{key_prefix}.layers.{idx}.pre_feedforward_layernorm",
                        rms_norm_eps=config.rms_norm_eps,
                        constant_bias=1.0,
                    ),
                    mlp=GatedMLP(
                        config=config,
                        key=f"{key_prefix}.layers.{idx}.mlp",
                        hidden_size=config.hidden_size,
                        intermediate_size=config.intermediate_size,
                        key_up="up_proj",
                        key_gate="gate_proj",
                        key_down="down_proj",
                        qmap="block.mlp",
                        interm_dtype=torch.half,
                        out_dtype=torch.float,
                    ),
                    mlp_post_norm=RMSNorm(
                        config=config,
                        key=f"{key_prefix}.layers.{idx}.post_feedforward_layernorm",
                        rms_norm_eps=config.post_norm_eps,
                        constant_bias=1.0,
                    ),
                )
            )

        self.last_kv_module_idx = len(self.modules) - 1

        self.modules += [
            RMSNorm(
                config=config,
                key=f"{key_prefix}.norm",
                rms_norm_eps=config.rms_norm_eps,
                constant_bias=0.0,
                out_dtype=torch.half,
            ),
            Linear(
                config=config,
                key="lm_head",
                qbits_key="head_bits",
                in_features=config.hidden_size,
                out_features=config.vocab_size,
                qmap="block",
                softcap=config.final_logit_softcapping,
                caps={"logits_output": True},
            ),
        ]

        self.logit_layer_idx = len(self.modules) - 1

    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        return prepare_for_attn(input_ids, params)
