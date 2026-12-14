"""Run a released Llama-V-JEPA-LM model on TokenSpeed. Same inputs and outputs as vllm_run.py / sglang_run.py.

TokenSpeed refuses raw input embeddings, so the language model is served through a small plugin
(tokenspeed_plugin/, install once with `pip install -e tokenspeed_plugin`): a request carries the prompt token ids and
one VIDEO multimodal item whose feature is the bridge output at the video positions; the plugin's identity encoder
hands it to TokenSpeed's own embedder, which scatters it into the token embeddings (the released model's
masked_scatter). The text tokens are embedded by TokenSpeed itself.

  python make_embeds.py --model kkt94/Llama-V-JEPA-LM-Qwen3-4B --input questions.jsonl --output embeds.pt   # model env
  python tokenspeed_run.py --llm ./llm_qwen3_4b --embeds embeds.pt --output out_tokenspeed.jsonl              # TokenSpeed env

The requests go through TokenSpeed's Python wire driver (no HTTP gateway): no detokenizer there, so the output text
is decoded here with the exported tokenizer. Multiple choice: one token with the top-20 log-probabilities (TokenSpeed's
limit); an option letter outside the top 20 gets -inf (reported).

RoPE: --rope-bf16 (default on) uses rope_bf16_site/ (sitecustomize on PYTHONPATH, inherited by the engine process) to
round the rotary frequencies and the cos/sin table to bf16 as in training.
"""
import argparse
import asyncio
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
    spec.loader.exec_module(importlib.util.module_from_spec(spec))


def plugin_model_dir(llm):
    """a sibling folder of the exported model whose config names the plugin architecture (weights are symlinked)"""
    sys.path.insert(0, os.path.join(HERE, "tokenspeed_plugin"))
    from vjlm_tokenspeed import FROM_STOCK
    out = os.path.abspath(llm).rstrip("/") + "_tokenspeed"
    os.makedirs(out, exist_ok=True)
    for fn in os.listdir(llm):
        dst = os.path.join(out, fn)
        if fn != "config.json" and not os.path.lexists(dst):
            os.symlink(os.path.abspath(os.path.join(llm, fn)), dst)
    cfg = json.load(open(os.path.join(llm, "config.json")))
    cfg["architectures"] = [FROM_STOCK[cfg["architectures"][0]]]
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)
    return out


def runs(mask):
    """inclusive (start, end) of each run of True"""
    out, start = [], None
    for i, v in enumerate(list(mask) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i - 1))
            start = None
    return out


def is_abort(finish):
    """finish_reason is a string in the wire driver ("stop" / "length" / "abort"); tolerate a dict form too"""
    reason = finish[0]
    if isinstance(reason, dict):
        reason = reason.get("type") or reason.get("reason")
    return reason == "abort"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True, help="folder written by export_llm.py")
    ap.add_argument("--embeds", required=True, help="file written by make_embeds.py (with input_ids / vis_mask)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--eager", action="store_true", help="--enforce-eager --disable-prefill-graph (for debugging)")
    ap.add_argument("--rope-bf16", action=argparse.BooleanOptionalAction, default=True)
    a = ap.parse_args()

    # DeepEP's import-time check counts every loaded "libnccl*" as an NCCL runtime, so an NCCL network plugin (e.g.
    # HPC-X's libnccl-net.so) reads as a duplicate runtime and the engine dies at start-up.
    os.environ.setdefault("EP_SUPPRESS_NCCL_CHECK", "1")
    if a.rope_bf16:
        enable_rope_bf16()
    import torch
    from transformers import AutoTokenizer
    from tokenspeed.runtime.entrypoints.wire_driver import WireDriver, generate_request
    from tokenspeed.runtime.multimodal.embedder import pad_input_tokens
    from tokenspeed.runtime.multimodal.inputs import Modality, MultimodalDataItem, MultimodalInputs

    data = torch.load(a.embeds, weights_only=False)
    items = data["items"]
    if "input_ids" not in items[0]:
        raise SystemExit("this embeddings file has no input_ids / vis_mask: rerun make_embeds.py")
    model_dir = plugin_model_dir(a.llm)
    tok = AutoTokenizer.from_pretrained(a.llm)
    stops = set(int(t) for t in data["stop_ids"])

    args = ["--model", model_dir, "--dtype", "bfloat16", "--enable-output-logprobs", "--disable-prefix-caching",
            "--disable-kvstore",   # KVStore (host L2 cache, on by default) refuses to run with prefix caching off
            "--gpu-memory-utilization", str(a.gpu_memory_utilization), "--max-model-len", str(a.max_model_len),
            "--tp", str(a.tp)]
    if a.eager:
        args += ["--enforce-eager", "--disable-prefill-graph"]
    t0 = time.time()
    driver = WireDriver(args, num_engines=1, routing="round_robin", startup_timeout_s=3600, env=dict(os.environ))
    t_load = time.time() - t0

    def request(it, sampling, **fields):
        emb, ids, vis = it["embeds"], list(it["input_ids"]), it["vis_mask"]
        idx = torch.tensor([i for i, v in enumerate(vis) if v])
        item = MultimodalDataItem(modality=Modality.VIDEO, offsets=runs(vis), feature=emb[idx].contiguous())
        mm = MultimodalInputs(mm_items=[item])
        mm.ensure_pad_values()
        return generate_request(pad_input_tokens(ids, mm), sampling, multimodal_inputs=mm, input_ids_unpadded=ids,
                                **fields)

    async def collect(requests):
        """like WireDriver.generate, but keeps the top log-probabilities its Completion drops"""
        got = {r.rid: {"ids": [], "top": None, "finish": None} for r in requests}
        for r in requests:
            await driver.frontend.generate([bytes(f) for f in driver._encoder.encode(r)])
        left = set(got)
        while left:
            for rid, chunk in await driver.frontend.next_outputs():
                if rid not in got:
                    continue
                if isinstance(chunk, Exception):
                    raise chunk
                g = got[rid]
                g["ids"].extend(chunk["output_ids"])
                if g["top"] is None and chunk.get("output_top_logprobs"):
                    g["top"] = chunk["output_top_logprobs"]
                if chunk["finish_reason"] is not None:
                    g["finish"] = (chunk["finish_reason"], chunk.get("finish_details"))
                    left.discard(rid)
        return [got[r.rid] for r in requests]

    mc = [it for it in items if it["kind"] == "mc"]
    ch = [it for it in items if it["kind"] == "chat"]
    rows, missing, aborted = {}, 0, 0
    t0 = time.time()
    if mc:
        reqs = [request(it, {"temperature": 0.0, "max_new_tokens": 1}, return_logprob=True, top_logprobs_num=20)
                for it in mc]
        for it, g in zip(mc, asyncio.run(collect(reqs))):
            if is_abort(g["finish"]):
                aborted += 1
                print(f"[{it['id']}] aborted: {g['finish'][1]}", file=sys.stderr)
                continue
            vals, idxs = g["top"]
            lp = {int(t): float(v) for t, v in zip(idxs[0], vals[0])}
            sc = []
            for tid in data["letter_ids"][:it["n_options"]]:
                sc.append(lp.get(int(tid), float("-inf")))
                missing += int(tid) not in lp
            rows[it["id"]] = {"id": it["id"], "kind": "mc", "answer": int(max(range(len(sc)), key=sc.__getitem__)),
                              "scores": sc, "scores_are": "logprobs"}
    t_mc = time.time() - t0
    t0 = time.time()
    if ch:
        reqs = [request(it, {"temperature": 0.0, "max_new_tokens": a.max_new_tokens, "stop_token_ids": sorted(stops)})
                for it in ch]
        for it, g in zip(ch, asyncio.run(collect(reqs))):
            if is_abort(g["finish"]):
                aborted += 1
                print(f"[{it['id']}] aborted: {g['finish'][1]}", file=sys.stderr)
                continue
            ids = [t for t in g["ids"] if t not in stops]
            rows[it["id"]] = {"id": it["id"], "kind": "chat", "answer": tok.decode(ids, skip_special_tokens=True)}
    t_ch = time.time() - t0
    driver.shutdown()
    with open(a.output, "w") as f:
        for it in items:
            if it["id"] in rows:
                f.write(json.dumps(rows[it["id"]], ensure_ascii=False) + "\n")
    print(json.dumps({"engine": "tokenspeed", "rope_bf16": a.rope_bf16, "load_s": round(t_load, 2),
                      "mc_items": len(mc), "mc_s": round(t_mc, 2), "letters_outside_top20": missing,
                      "chat_items": len(ch), "chat_s": round(t_ch, 2), "aborted": aborted}))


if __name__ == "__main__":
    main()
