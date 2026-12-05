"""Run a released Llama-V-JEPA-LM model on SGLang: the video encoder and bridge run in PyTorch, SGLang serves the
exported language model (export_llm.py) from input embeddings. Same inputs and outputs as vllm_run.py.

  # two environments: make_embeds.py in the model's environment, then
  python sglang_run.py --llm ./llm_qwen3_4b --embeds embeds.pt --output out_sglang.jsonl
  # one process (the SGLang environment can also import the released model code)
  python sglang_run.py --llm ./llm_qwen3_4b --model kkt94/Llama-V-JEPA-LM-Qwen3-4B --input questions.jsonl --output out.jsonl

Multiple choice: one generated token with the log-probabilities of the option letters themselves (token_ids_logprob),
so no letter can fall outside a top-k list. The argmax over the letters equals the argmax of their logits, the rule of
model.choose.

Input embeddings in SGLang require the radix cache off (--disable-radix-cache), and are sent as nested float lists,
so requests are sent in chunks (--chunk).

RoPE: --rope-bf16 (default on) rounds the rotary frequencies to bf16 as in training, through rope_bf16_site/
(a sitecustomize put on PYTHONPATH, because SGLang builds the model in spawned worker processes). This also works with
tensor parallel (--tp).
"""
import argparse
import importlib.util
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def enable_rope_bf16():
    site = os.path.join(HERE, "rope_bf16_site")
    os.environ["VJLM_ROPE_BF16"] = "1"
    os.environ["PYTHONPATH"] = site + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
    spec = importlib.util.spec_from_file_location("vjlm_rope_bf16", os.path.join(site, "sitecustomize.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)      # installs the import hook in this process too
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True, help="folder written by export_llm.py")
    ap.add_argument("--embeds", help="file written by make_embeds.py")
    ap.add_argument("--model", help="released model (HF id or folder), to compute the embeddings in this process")
    ap.add_argument("--input", help="questions jsonl (with --model)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--mem-fraction-static", type=float, default=0.6)
    ap.add_argument("--context-length", type=int, default=4096)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=8, help="requests per call (embeddings travel as float lists)")
    ap.add_argument("--rope-bf16", action=argparse.BooleanOptionalAction, default=True)
    a = ap.parse_args()

    # SGLang binds its workers to a NUMA node by exec-ing a shell wrapper it writes to /tmp; on hosts where /tmp is
    # mounted noexec the worker dies at start-up without a message ("scheduler died during initialization", rc 255).
    # The binding only affects CPU placement, so it is off unless the caller sets it.
    os.environ.setdefault("SGLANG_NUMA_BIND_V2", "0")
    if a.rope_bf16:
        enable_rope_bf16()            # before torch / sglang are imported, and inherited by the workers
    import torch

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

    import sglang as sgl
    from sglang.srt.managers.io_struct import GenerateReqInput
    t0 = time.time()
    engine = sgl.Engine(model_path=a.llm, dtype="bfloat16", disable_radix_cache=True, tp_size=a.tp,
                        mem_fraction_static=a.mem_fraction_static, context_length=a.context_length, log_level="error")
    t_load = time.time() - t0

    import asyncio
    loop = getattr(engine, "loop", None) or asyncio.get_event_loop()

    def run(items, sampling_params, **kw):
        outs = []
        for i in range(0, len(items), a.chunk):
            part = items[i:i + a.chunk]
            extra = {k: (v[i:i + a.chunk] if isinstance(v, list) and len(v) == len(items) else v)
                     for k, v in kw.items()}
            obj = GenerateReqInput(input_embeds=[it["embeds"].float().tolist() for it in part],
                                   sampling_params=sampling_params, **extra)
            res = loop.run_until_complete(engine.tokenizer_manager.generate_request(obj, None).__anext__())
            outs.extend(res if isinstance(res, list) else [res])
        return outs

    items = data["items"]
    mc = [it for it in items if it["kind"] == "mc"]
    ch = [it for it in items if it["kind"] == "chat"]
    rows, missing = {}, 0
    t0 = time.time()
    if mc:
        letters = [data["letter_ids"][:it["n_options"]] for it in mc]
        outs = run(mc, {"max_new_tokens": 1, "temperature": 0.0}, return_logprob=True, token_ids_logprob=letters)
        for it, ids, o in zip(mc, letters, outs):
            got = {int(tid): float(lp) for lp, tid, *_ in o["meta_info"]["output_token_ids_logprobs"][0]}
            sc = []
            for tid in ids:
                if tid in got:
                    sc.append(got[tid])
                else:
                    sc.append(float("-inf"))
                    missing += 1
            rows[it["id"]] = {"id": it["id"], "kind": "mc", "answer": int(max(range(len(sc)), key=sc.__getitem__)),
                              "scores": sc, "scores_are": "logprobs"}
    t_mc = time.time() - t0
    t0 = time.time()
    if ch:
        sp = {"max_new_tokens": a.max_new_tokens, "temperature": 0.0, "stop_token_ids": list(data["stop_ids"]),
              "skip_special_tokens": True}
        for it, o in zip(ch, run(ch, sp)):
            rows[it["id"]] = {"id": it["id"], "kind": "chat", "answer": o["text"]}
    t_ch = time.time() - t0
    engine.shutdown()
    with open(a.output, "w") as f:
        for it in items:
            f.write(json.dumps(rows[it["id"]], ensure_ascii=False) + "\n")
    print(json.dumps({"engine": "sglang", "rope_bf16": a.rope_bf16, "embed_s": round(t_embed, 2),
                      "load_s": round(t_load, 2), "mc_items": len(mc), "mc_s": round(t_mc, 2),
                      "letters_missing": missing, "chat_items": len(ch), "chat_s": round(t_ch, 2)}))


if __name__ == "__main__":       # required: SGLang starts its workers with the spawn method
    main()
