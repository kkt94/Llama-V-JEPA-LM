"""Llama-V-JEPA-LM language model for TokenSpeed.

The video encoder and bridge run outside the engine (make_embeds.py). A request carries the prompt token ids, with the
video positions covered by one VIDEO multimodal item whose `feature` is the bridge output for those positions
([n_video_tokens, hidden], bf16). The "encoder" here is the identity: TokenSpeed's multimodal embedder scatters the
feature into the token embeddings at the item's offsets, which is the released model's masked_scatter.
The wrapped language model is TokenSpeed's own Qwen3 / Llama / Qwen3-MoE implementation.
"""
from __future__ import annotations

import importlib
from collections.abc import Iterable

import torch

from tokenspeed.runtime.multimodal.embedder import EncoderSpec, VisionEmbedder
from tokenspeed.runtime.multimodal.inputs import Modality

from . import ARCHITECTURES


def _identity_encoder(items):
    return torch.cat([it.feature.reshape(-1, it.feature.shape[-1]) for it in items], dim=0)


class _VJepaLM(torch.nn.Module):
    BASE: type = None

    def __init__(self, config, mapping, quant_config=None, prefix: str = "", is_multimodal_active: bool = True,
                 mm_attention_backend: str | None = None, **kwargs):
        super().__init__()
        self.config = config
        self.mapping = mapping
        self.quant_config = quant_config
        self.is_multimodal_active = is_multimodal_active
        self.language_model = self.BASE(config=config, mapping=mapping, quant_config=quant_config)
        self.vision_embedder = VisionEmbedder(encoder_mapping=getattr(mapping, "vision", None))

    # ---- multimodal seam --------------------------------------------------------------------------------------------
    def get_multimodal_encoder_specs(self):
        return {Modality.VIDEO: EncoderSpec(_identity_encoder)}

    @torch.no_grad()
    def multimodal_input_embeds(self, input_ids, ctx, multimodal_context):
        if (multimodal_context is None or not multimodal_context.has_extend_inputs()
                or ctx.forward_mode.is_decode_or_idle()):
            return None
        input_embeds, model_kwargs = self.vision_embedder.apply(
            input_ids=input_ids, text_embedding=self.language_model.model.embed_tokens, ctx=multimodal_context,
            encoders=self.get_multimodal_encoder_specs(), multimodal_model=self)
        assert not model_kwargs, "the V-JEPA-LM path is embeds-only"
        return input_embeds

    def forward(self, ctx, input_ids, positions, *args, **kwargs):
        multimodal_context = kwargs.pop("multimodal_context", None)
        input_embeds = self.multimodal_input_embeds(input_ids, ctx, multimodal_context)
        if input_embeds is not None:
            kwargs["input_embeds"] = input_embeds
        return self.language_model.forward(ctx, input_ids, positions, *args, **kwargs)

    # ---- delegation to the language model ---------------------------------------------------------------------------
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]], **kwargs):
        return self.language_model.load_weights(weights, **kwargs)

    def post_load_weights(self):
        if hasattr(self.language_model, "post_load_weights"):
            self.language_model.post_load_weights()

    def get_input_embeddings(self):
        return self.language_model.model.embed_tokens

    @property
    def lm_head(self):
        return self.language_model.lm_head

    @property
    def logits_processor(self):
        return self.language_model.logits_processor

    def get_embed_and_head(self):
        return self.language_model.get_embed_and_head()

    def set_embed_and_head(self, embed, head):
        return self.language_model.set_embed_and_head(embed, head)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            lm = self._modules.get("language_model")
            if lm is None:
                raise
            return getattr(lm, name)


def _make(arch: str, module: str, cls: str):
    base = getattr(importlib.import_module(module), cls)
    attrs = {"BASE": base, "__module__": __name__, "__qualname__": arch}
    # class-level hooks some loaders call before construction (e.g. MoE expert placement)
    for hook in ("get_model_config_for_expert_location",):
        if hasattr(base, hook):
            attrs[hook] = classmethod(lambda c, config, _h=hook, _b=base: getattr(_b, _h)(config))
    return type(arch, (_VJepaLM,), attrs)


for _arch, (_mod, _cls) in ARCHITECTURES.items():
    globals()[_arch] = _make(_arch, _mod, _cls)

EntryClass = [globals()[a] for a in ARCHITECTURES]
