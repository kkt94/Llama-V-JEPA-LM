"""Registration (lightweight: no model code is imported here)."""
from tokenspeed_kernel.import_ref import ImportRef

from . import ARCHITECTURES


# The in-tree Qwen3 / Llama declare no ModelProfile (TokenSpeed falls back to its architecture table: plain MHA), so
# there is no base profile to copy. The values below restate that fallback plus is_multimodal=True; only the fields the
# installed ModelProfile defines are passed, and a new required field stops with its name.
PROFILE = dict(
    configure_attention=("tokenspeed.runtime.configs.model_config", "configure_mha_attention"),
    cache_family="mha",
    linear_attention=None,
    default_attention_backend=None,
    request_token_history=False,
    is_multimodal=True,
    tokenizer_kwargs={},
    attention_instances_per_layer=1,
    numerics_envelopes=frozenset({"auto"}),
    create_attention_config=None,
)


def model_profile(hf_config):
    """plain multi-head attention decoder, declared multimodal so that requests may carry the video embeddings as a
    multimodal item"""
    import dataclasses
    from tokenspeed.runtime.configs.model_profile import ModelProfile
    fields = {f.name: f for f in dataclasses.fields(ModelProfile)}
    kw = {k: (ImportRef(*v) if k == "configure_attention" else v) for k, v in PROFILE.items() if k in fields}
    missing = [n for n, f in fields.items() if n not in kw and f.default is dataclasses.MISSING
               and f.default_factory is dataclasses.MISSING]
    if missing:
        raise RuntimeError(f"vjlm-tokenspeed: this TokenSpeed's ModelProfile has new required fields {missing}; "
                           f"add them to PROFILE in vjlm_tokenspeed/plugin.py")
    return ModelProfile(**kw)


def register():
    from tokenspeed.runtime.plugins.registry import register_model
    for arch in ARCHITECTURES:
        register_model(ImportRef("vjlm_tokenspeed.model", arch), architectures=(arch,), profile_factory=model_profile)
