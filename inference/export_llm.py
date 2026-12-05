"""Export the language model of a released Llama-V-JEPA-LM model as a standard Hugging Face causal LM
(Qwen3ForCausalLM / LlamaForCausalLM / Qwen3MoeForCausalLM) that vLLM and SGLang load without custom code.

The video encoder and the bridge are not exported: they run in PyTorch (make_embeds.py) and the engine receives the
prompt embeddings. Tensors are copied unchanged (bf16).

    python export_llm.py --model kkt94/Llama-V-JEPA-LM-Qwen3-4B --out ./llm_qwen3_4b
"""
import argparse
import json
import os
import shutil

from safetensors import safe_open
from safetensors.torch import save_file

ARCH = {"qwen3": "Qwen3ForCausalLM", "llama": "LlamaForCausalLM", "qwen3_moe": "Qwen3MoeForCausalLM"}
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json",
                   "tokenizer.model", "chat_template.jinja"]
PREFIX = "language_model."
SHARD_BYTES = 5 * 1024 ** 3


def resolve(model):
    if os.path.isdir(model):
        return model
    from huggingface_hub import snapshot_download
    return snapshot_download(model, allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "vocab*", "merges*", "*.jinja"])


def unfuse_experts(name, t):
    """transformers 5 stores the MoE experts of a layer fused: mlp.experts.gate_up_proj [E, 2*I, H] (gate rows first,
    as its forward does gate, up = linear(x, gate_up_proj[e]).chunk(2)) and mlp.experts.down_proj [E, H, I].
    Engines' Qwen3-MoE loaders read the per-expert format (mlp.experts.{e}.gate_proj.weight [I, H], up_proj, down_proj
    [H, I]); SGLang 1.0 silently skips the fused names and runs with uninitialised experts. Write the per-expert form."""
    if name.endswith(".mlp.experts.gate_up_proj") and t.dim() == 3:
        base, inter = name[: -len("gate_up_proj")], t.shape[1] // 2
        for e in range(t.shape[0]):
            yield f"{base}{e}.gate_proj.weight", t[e, :inter]
            yield f"{base}{e}.up_proj.weight", t[e, inter:]
    elif name.endswith(".mlp.experts.down_proj") and t.dim() == 3:
        base = name[: -len("down_proj")]
        for e in range(t.shape[0]):
            yield f"{base}{e}.down_proj.weight", t[e]
    else:
        yield name, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src = resolve(a.model)
    os.makedirs(a.out, exist_ok=True)

    cfg = json.load(open(os.path.join(src, "config.json")))
    tc = dict(cfg["text_config"])
    mt = tc["model_type"]
    if mt not in ARCH:
        raise SystemExit(f"unsupported language model type {mt}")
    tc["architectures"] = [ARCH[mt]]
    tc["torch_dtype"] = "bfloat16"
    tc["tie_word_embeddings"] = bool(cfg.get("tie_word_embeddings", tc.get("tie_word_embeddings", False)))
    rp = tc.get("rope_parameters")
    if rp:   # also write the transformers 4.x fields, which the engines' pinned transformers may expect
        tc["rope_theta"] = rp["rope_theta"]
        if rp.get("rope_type", "default") != "default":
            tc["rope_scaling"] = {k: v for k, v in rp.items() if k != "rope_theta"}
    # note for users of this folder: the model was trained with bf16-rounded RoPE frequencies (see vllm_run.py)
    tc["vjlm_rope_inv_freq_bf16"] = bool(cfg.get("rope_inv_freq_bf16", True))
    json.dump(tc, open(os.path.join(a.out, "config.json"), "w"), indent=2)

    # weights: every tensor under language_model.*, prefix removed, re-sharded
    idx_path = os.path.join(src, "model.safetensors.index.json")
    files = sorted(set(json.load(open(idx_path))["weight_map"].values())) if os.path.exists(idx_path) else ["model.safetensors"]
    weight_map, shard, size, n_shard, total = {}, {}, 0, 0, 0
    names = []

    def flush():
        nonlocal shard, size, n_shard
        if not shard:
            return
        n_shard += 1
        name = f"model-{n_shard:05d}.safetensors"
        save_file(shard, os.path.join(a.out, name), metadata={"format": "pt"})
        names.append(name)
        for k in shard:
            weight_map[k] = name
        shard, size = {}, 0

    def add(name, t):
        nonlocal size, total
        nb = t.numel() * t.element_size()
        if size + nb > SHARD_BYTES:
            flush()
        shard[name] = t.contiguous()
        size += nb
        total += nb

    for fn in files:
        with safe_open(os.path.join(src, fn), framework="pt") as f:
            for k in f.keys():
                if not k.startswith(PREFIX):
                    continue
                name, t = k[len(PREFIX):], f.get_tensor(k)
                for n, x in unfuse_experts(name, t):
                    add(n, x)
    flush()
    # final names model-0000i-of-0000n
    final = {}
    for i, name in enumerate(names, 1):
        new = f"model-{i:05d}-of-{len(names):05d}.safetensors"
        os.replace(os.path.join(a.out, name), os.path.join(a.out, new))
        final[name] = new
    weight_map = {k: final[v] for k, v in weight_map.items()}
    json.dump({"metadata": {"total_size": total}, "weight_map": weight_map},
              open(os.path.join(a.out, "model.safetensors.index.json"), "w"), indent=2)

    for fn in TOKENIZER_FILES:
        if os.path.exists(os.path.join(src, fn)):
            shutil.copy(os.path.join(src, fn), os.path.join(a.out, fn))
    if "lm_head.weight" not in weight_map and not tc["tie_word_embeddings"]:
        raise SystemExit("lm_head.weight missing and embeddings not tied")
    print(f"{len(weight_map)} tensors, {total / 1e9:.2f} GB, {len(names)} shards -> {a.out} ({ARCH[mt]})")


if __name__ == "__main__":
    main()
