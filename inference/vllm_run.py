"""Run a released Llama-V-JEPA-LM model on vLLM: the video encoder and bridge run in PyTorch, vLLM serves the exported
language model (export_llm.py) from prompt embeddings.

Two ways:
  # 1) one process (the vLLM environment can also import the released model code)
  python vllm_run.py --llm ./llm_qwen3_4b --model kkt94/Llama-V-JEPA-LM-Qwen3-4B --input questions.jsonl --output out_vllm.jsonl
  # 2) two environments: make_embeds.py in the model's environment, then
  python vllm_run.py --llm ./llm_qwen3_4b --embeds embeds.pt --output out_vllm.jsonl

Multiple choice: one generated token with the top-20 log-probabilities; an option letter outside the top 20 gets -inf
(reported). The argmax over the letters equals the argmax of their logits, the rule of model.choose.

RoPE: the models were trained and evaluated with the rotary frequencies rounded to bf16 (config rope_inv_freq_bf16).
--rope-bf16 (default on) patches vLLM's rotary embedding the same way. The patch lives in this process, so the engine
runs in-process (VLLM_ENABLE_V1_MULTIPROCESSING=0) and with tensor parallel 1; compare with --no-rope-bf16 to see the
effect. Needs prompt-embeds support in the V1 engine (built with vLLM 0.33).
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def patch_rope_bf16():
    """round the inverse frequencies of every vLLM rotary embedding to bf16 before its cos/sin cache is built
    (after any scaling, e.g. Llama 3's, as the released code rounds the final frequencies)."""
    import importlib
    patched = []
    for modname in ("vllm.model_executor.layers.rotary_embedding.base", "vllm.model_executor.layers.rotary_embedding"):
        try:
            mod = importlib.import_module(modname)
        except ImportError:
            continue
        for name in dir(mod):
            cls = getattr(mod, name)
            if not isinstance(cls, type) or "_compute_cos_sin_cache" not in cls.__dict__ or cls in [c for c, _ in patched]:
                continue
            orig = cls.__dict__["_compute_cos_sin_cache"]

            def wrapped(self, *a, _orig=orig, **k):
                inner = self._compute_inv_freq
                self._compute_inv_freq = lambda *aa, **kk: inner(*aa, **kk).to(torch.bfloat16).float()
                try:
                    return _orig(self, *a, **k)
                finally:
                    self.__dict__.pop("_compute_inv_freq", None)
            cls._compute_cos_sin_cache = wrapped
            patched.append((cls, modname))
    if not patched:
        print("WARNING: no vLLM rotary class patched; running with fp32 RoPE frequencies", file=sys.stderr)
    else:
        print("RoPE bf16 patch:", ", ".join(f"{m}.{c.__name__}" for c, m in patched), file=sys.stderr)
    return len(patched)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True, help="folder written by export_llm.py")
    ap.add_argument("--embeds", help="file written by make_embeds.py")
    ap.add_argument("--model", help="released model (HF id or folder), to compute the embeddings in this process")
    ap.add_argument("--input", help="questions jsonl (with --model)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--rope-bf16", action=argparse.BooleanOptionalAction, default=True)
    a = ap.parse_args()

    t0 = time.time()
    if a.embeds:
        data = torch.load(a.embeds, weights_only=False)
    else:
        from fast_hf import read_jsonl
        from make_embeds import build, load_encoder_only
        enc = load_encoder_only(a.model)
        data = build(enc, read_jsonl(a.input))
        del enc
        torch.cuda.empty_cache()
    t_embed = time.time() - t0

    if a.rope_bf16:
        patch_rope_bf16()
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.llm, dtype="bfloat16", enable_prompt_embeds=True, gpu_memory_utilization=a.gpu_memory_utilization,
              max_model_len=a.max_model_len, max_logprobs=20, tensor_parallel_size=1)

    items = data["items"]
    mc = [it for it in items if it["kind"] == "mc"]
    ch = [it for it in items if it["kind"] == "chat"]
    rows, missing = {}, 0
    t0 = time.time()
    if mc:
        sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)
        outs = llm.generate([{"prompt_embeds": it["embeds"]} for it in mc], sp)
        for it, o in zip(mc, outs):
            lp = o.outputs[0].logprobs[0]
            sc = []
            for tid in data["letter_ids"][:it["n_options"]]:
                if tid in lp:
                    sc.append(float(lp[tid].logprob))
                else:
                    sc.append(float("-inf"))
                    missing += 1
            rows[it["id"]] = {"id": it["id"], "kind": "mc", "answer": int(max(range(len(sc)), key=sc.__getitem__)),
                              "scores": sc, "scores_are": "logprobs"}
    t_mc = time.time() - t0
    t0 = time.time()
    if ch:
        sp = SamplingParams(max_tokens=a.max_new_tokens, temperature=0.0, stop_token_ids=data["stop_ids"],
                            skip_special_tokens=True)
        outs = llm.generate([{"prompt_embeds": it["embeds"]} for it in ch], sp)
        for it, o in zip(ch, outs):
            rows[it["id"]] = {"id": it["id"], "kind": "chat", "answer": o.outputs[0].text}
    t_ch = time.time() - t0
    with open(a.output, "w") as f:
        for it in items:
            f.write(json.dumps(rows[it["id"]], ensure_ascii=False) + "\n")
    print(json.dumps({"rope_bf16": a.rope_bf16, "embed_s": round(t_embed, 2), "mc_items": len(mc), "mc_s": round(t_mc, 2),
                      "letters_outside_top20": missing, "chat_items": len(ch), "chat_s": round(t_ch, 2)}))


if __name__ == "__main__":
    main()
