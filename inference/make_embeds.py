"""Compute the prompt embeddings (video tokens spliced into the prompt) for vLLM / SGLang, in the Hugging Face
environment of the released model. Use this when the engine's environment cannot import the released model code
(e.g. a different transformers version); otherwise vllm_run.py can do it in one process.

    python make_embeds.py --model kkt94/Llama-V-JEPA-LM-Qwen3-4B --input questions.jsonl --output embeds.pt

Output: torch file {"items": [{"id", "kind", "embeds" [L, H] bf16, "n_options", "input_ids", "vis_mask"}], "letter_ids",
"stop_ids", "model"}. input_ids / vis_mask (the prompt tokens and which of them are video tokens) serve TokenSpeed.
Size is about L * H * 2 bytes per question (4B model: ~5.6 MB).
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fast_hf import encode, load, proc, prompt_embeds, read_jsonl, stop_token_ids  # noqa: E402


def load_encoder_only(path, device="cuda"):
    """the released model without the language model's transformer layers (only its token embeddings are needed)"""
    from transformers import AutoModel
    model = AutoModel.from_pretrained(path, trust_remote_code=True, dtype=torch.bfloat16)
    model.language_model.model.layers = torch.nn.ModuleList()
    model._prepare_rope()
    return model.to(device).eval()


def build(model, items, enc_batch=4):
    keys = sorted({(it["video"], it.get("start_sec"), it.get("end_sec")) for it in items}, key=str)
    ev_of = dict(zip(keys, encode(model, [k[0] for k in keys], [(k[1], k[2]) for k in keys], batch_size=enc_batch)))
    out = []
    for it in items:
        ev = ev_of[(it["video"], it.get("start_sec"), it.get("end_sec"))]
        opts = it.get("options")
        emb, ids, vis = prompt_embeds(model, ev, it["question"], opts, with_ids=True)
        out.append({"id": it["id"], "kind": "mc" if opts else "chat", "n_options": len(opts) if opts else 0,
                    "embeds": emb, "input_ids": ids, "vis_mask": vis})
    tok = model.tokenizer
    return {"items": out, "letter_ids": proc(model).letter_ids(tok, 10), "stop_ids": stop_token_ids(model)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--enc-batch", type=int, default=4)
    a = ap.parse_args()
    model = load_encoder_only(a.model)
    data = build(model, read_jsonl(a.input), a.enc_batch)
    data["model"] = a.model
    torch.save(data, a.output)
    print(f"{len(data['items'])} prompts -> {a.output}")


if __name__ == "__main__":
    main()
