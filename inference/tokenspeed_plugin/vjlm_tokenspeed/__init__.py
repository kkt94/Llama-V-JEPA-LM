"""TokenSpeed plugin for the Llama-V-JEPA-LM language models (see plugin.py and model.py)."""

# architecture name in the exported config -> (module, class) of the in-tree TokenSpeed language model it wraps
ARCHITECTURES = {
    "VJepaQwen3ForCausalLM": ("tokenspeed.runtime.models.qwen3", "Qwen3ForCausalLM"),
    "VJepaLlamaForCausalLM": ("tokenspeed.runtime.models.llama", "LlamaForCausalLM"),
    "VJepaQwen3MoeForCausalLM": ("tokenspeed.runtime.models.qwen3_moe", "Qwen3MoeForCausalLM"),
}
# exported (stock) architecture -> plugin architecture
FROM_STOCK = {
    "Qwen3ForCausalLM": "VJepaQwen3ForCausalLM",
    "LlamaForCausalLM": "VJepaLlamaForCausalLM",
    "Qwen3MoeForCausalLM": "VJepaQwen3MoeForCausalLM",
}
