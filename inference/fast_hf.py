"""Faster Hugging Face inference for the released Llama-V-JEPA-LM models, without editing the released model code.

- FlashAttention 2 (or any other transformers attention backend) for the language model
- parallel video decoding and batched video encoding
- batched multiple choice (same scoring rule as model.choose) and batched generation through generate() (same prompt
  and stop tokens as model.chat)

Works with all seven released models: prompts are built with the functions of the model's own processing module.

    from fast_hf import load, encode, choose_batch, chat_batch
    model = load("kkt94/Llama-V-JEPA-LM-Qwen3-4B", attn="flash_attention_2")
    ev = encode(model, ["a.mp4", "b.mp4"])
    choose_batch(model, ev, ["What does the person do?"] * 2, [["opens a door", "closes a door"]] * 2)
    chat_batch(model, ev, ["Describe what happens."] * 2)

CLI (jsonl in, jsonl out; one line per question, see README.md):
    python fast_hf.py --model kkt94/Llama-V-JEPA-LM-Qwen3-4B --input questions.jsonl --output out_fast.jsonl
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from transformers import AutoModel


def proc(model):
    """the model's own module namespace (build_generation_prompt, build_scoring_example, mc_prompt, letter_ids, VIS, IGNORE)"""
    return sys.modules[type(model).__module__]


def load(path, attn="flash_attention_2", device="cuda", dtype=torch.bfloat16):
    model = AutoModel.from_pretrained(path, trust_remote_code=True, dtype=dtype).to(device).eval()
    set_attention(model, attn)
    model._prepare_rope()
    return model


def set_attention(model, attn):
    """switch the language model's attention backend ("sdpa", "flash_attention_2", "eager", ...). The video encoder
    already calls torch scaled_dot_product_attention, which picks the flash kernel on its own."""
    lm = model.language_model
    if hasattr(lm, "set_attn_implementation"):
        lm.set_attn_implementation(attn)
    else:
        lm.config._attn_implementation = attn
    return lm.config._attn_implementation


def stop_token_ids(model):
    """the same stop set as model.chat"""
    tok = model.tokenizer
    return sorted({tok.eos_token_id, *(tok.convert_tokens_to_ids(t) for t in ("<|im_end|>",) if t in tok.get_vocab())})


# ---- video -> evidence ----------------------------------------------------------------------------------------------
@torch.no_grad()
def encode(model, videos, spans=None, batch_size=4, workers=8):
    """videos: list of paths or (frames, frame_times) -> list of evidence tensors [1024, H] (on the model's device).
    spans: optional list of (start_sec, end_sec)."""
    spans = spans or [(None, None)] * len(videos)

    def _load(i):
        v = videos[i]
        return model.load_video(v, *spans[i]) if isinstance(v, str) else v

    out = []
    with ThreadPoolExecutor(workers) as ex:
        loaded = ex.map(_load, range(len(videos)))
        buf = []
        for item in loaded:
            buf.append(item)
            if len(buf) == batch_size:
                out.extend(_encode_chunk(model, buf))
                buf = []
        if buf:
            out.extend(_encode_chunk(model, buf))
    return out


def _encode_chunk(model, items):
    frames = torch.stack([f for f, _ in items])
    times = torch.stack([t for _, t in items])
    return list(model.encode_video(frames, times).unbind(0))


# ---- multiple choice ------------------------------------------------------------------------------------------------
@torch.no_grad()
def choose_batch(model, evidences, questions, options_list, batch_size=8):
    """-> list of (index, scores): scores are the logits of the option letters at the first answer position, the rule
    of model.choose. Right padding, so every real position sees exactly the tokens it sees without padding."""
    m, tok, dev = proc(model), model.tokenizer, model.device
    model._prepare_rope()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    res = []
    for s in range(0, len(questions), batch_size):
        evs = evidences[s:s + batch_size]
        exs = [m.build_scoring_example(tok, f"{m.VIS}\n{m.mc_prompt(q, o)}", ev.shape[0])
               for ev, q, o in zip(evs, questions[s:s + batch_size], options_list[s:s + batch_size])]
        L = max(len(e["input_ids"]) for e in exs)
        ids = torch.full((len(exs), L), pad, dtype=torch.long)
        vis = torch.zeros((len(exs), L), dtype=torch.bool)
        att = torch.zeros((len(exs), L), dtype=torch.long)
        first = []
        for b, e in enumerate(exs):
            n = len(e["input_ids"])
            ids[b, :n] = torch.tensor(e["input_ids"])
            vis[b, :n] = torch.tensor(e["vis_mask"]).bool()
            att[b, :n] = 1
            lab = torch.tensor(e["labels"])
            first.append(int((lab[1:] != m.IGNORE).nonzero()[0]))   # position whose logits predict the first label
        ids, vis, att = ids.to(dev), vis.to(dev), att.to(dev)
        emb = model._embed(ids, vis, torch.stack([ev.to(dev) for ev in evs]))
        last = model.language_model.model(inputs_embeds=emb, attention_mask=att, use_cache=False).last_hidden_state
        h = last[torch.arange(len(exs), device=dev), torch.tensor(first, device=dev)]
        logits = model.language_model.lm_head(h).float()
        for b, o in enumerate(options_list[s:s + batch_size]):
            sc = logits[b, m.letter_ids(tok, len(o))]
            res.append((int(sc.argmax()), sc.tolist()))
    return res


# ---- generation -----------------------------------------------------------------------------------------------------
@torch.no_grad()
def chat_batch(model, evidences, questions, max_new_tokens=256, batch_size=8, **gen_kwargs):
    """greedy by default (as model.chat); pass do_sample=True, temperature=... for sampling. Left padding."""
    m, tok, dev = proc(model), model.tokenizer, model.device
    model._prepare_rope()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    stops = stop_token_ids(model)
    gen_kwargs = {"do_sample": False, **gen_kwargs}
    if not gen_kwargs["do_sample"]:
        gen_kwargs.update(temperature=None, top_p=None, top_k=None)
    res = []
    for s in range(0, len(questions), batch_size):
        evs = evidences[s:s + batch_size]
        ps = [m.build_generation_prompt(tok, f"{m.VIS}\n{q}", ev.shape[0]) for ev, q in zip(evs, questions[s:s + batch_size])]
        L = max(len(p["input_ids"]) for p in ps)
        ids = torch.full((len(ps), L), pad, dtype=torch.long)
        vis = torch.zeros((len(ps), L), dtype=torch.bool)
        att = torch.zeros((len(ps), L), dtype=torch.long)
        for b, p in enumerate(ps):
            n = len(p["input_ids"])
            ids[b, L - n:] = torch.tensor(p["input_ids"])
            vis[b, L - n:] = torch.tensor(p["vis_mask"]).bool()
            att[b, L - n:] = 1
        ids, vis, att = ids.to(dev), vis.to(dev), att.to(dev)
        emb = model._embed(ids, vis, torch.stack([ev.to(dev) for ev in evs]))
        out = model.language_model.generate(input_ids=ids, inputs_embeds=emb, attention_mask=att,
                                            max_new_tokens=max_new_tokens, eos_token_id=stops, pad_token_id=pad,
                                            **gen_kwargs)
        # transformers returns the prompt ids in front when input_ids are given; strip them if present
        if out.shape[1] >= L and torch.equal(out[:, :L], ids):
            out = out[:, L:]
        for row in out.tolist():
            cut = [t for t in _until_stop(row, stops)]
            res.append(tok.decode(cut, skip_special_tokens=True))
    return res


def _until_stop(row, stops):
    for t in row:
        if t in stops:
            return
        yield t


# ---- prompt embeddings (for vLLM / SGLang) ---------------------------------------------------------------------------
@torch.no_grad()
def prompt_embeds(model, evidence, question, options=None, with_ids=False):
    """the exact input embeddings of model.chat (options None) or of the multiple-choice prompt of model.choose,
    without the answer: [L, H] bf16 on the CPU. The next-token logits at the last position are the option scores.
    with_ids: also return the prompt's token ids and video-position mask (lists), for engines that embed text tokens
    themselves (TokenSpeed)."""
    m, tok, dev = proc(model), model.tokenizer, model.device
    model._prepare_rope()
    content = f"{m.VIS}\n{question}" if options is None else f"{m.VIS}\n{m.mc_prompt(question, options)}"
    p = m.build_generation_prompt(tok, content, evidence.shape[0])
    if options is not None:   # the scoring prompt must equal the generation prompt up to the answer
        ex = m.build_scoring_example(tok, content, evidence.shape[0])
        first = int((torch.tensor(ex["labels"])[1:] != m.IGNORE).nonzero()[0]) + 1
        assert ex["input_ids"][:first] == p["input_ids"], "scoring prompt and generation prompt differ"
    ids = torch.tensor([p["input_ids"]], device=dev)
    vis = torch.tensor([p["vis_mask"]], device=dev).bool()
    emb = model._embed(ids, vis, evidence.unsqueeze(0).to(dev))[0].to(torch.bfloat16).cpu()
    return (emb, list(p["input_ids"]), [bool(v) for v in p["vis_mask"]]) if with_ids else emb


# ---- jsonl CLI ------------------------------------------------------------------------------------------------------
def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_items(model, items, batch_size=8, enc_batch=4, max_new_tokens=256):
    """items: dicts with id, video, question, optional options / start_sec / end_sec -> result dicts"""
    keys = sorted({(it["video"], it.get("start_sec"), it.get("end_sec")) for it in items}, key=str)
    t0 = time.time()
    evs = encode(model, [k[0] for k in keys], [(k[1], k[2]) for k in keys], batch_size=enc_batch)
    torch.cuda.synchronize()
    t_enc = time.time() - t0
    ev_of = dict(zip(keys, evs))
    get = lambda it: ev_of[(it["video"], it.get("start_sec"), it.get("end_sec"))]
    mc = [it for it in items if it.get("options")]
    gen = [it for it in items if not it.get("options")]
    out = {}
    t0 = time.time()
    if mc:
        for it, (k, sc) in zip(mc, choose_batch(model, [get(it) for it in mc], [it["question"] for it in mc],
                                                [it["options"] for it in mc], batch_size)):
            out[it["id"]] = {"id": it["id"], "kind": "mc", "answer": k, "scores": sc}
    torch.cuda.synchronize()
    t_mc = time.time() - t0
    t0 = time.time()
    if gen:
        for it, txt in zip(gen, chat_batch(model, [get(it) for it in gen], [it["question"] for it in gen],
                                           max_new_tokens=max_new_tokens, batch_size=batch_size)):
            out[it["id"]] = {"id": it["id"], "kind": "chat", "answer": txt}
    torch.cuda.synchronize()
    t_gen = time.time() - t0
    timing = {"videos": len(keys), "encode_s": round(t_enc, 2), "mc_items": len(mc), "mc_s": round(t_mc, 2),
              "chat_items": len(gen), "chat_s": round(t_gen, 2)}
    return [out[it["id"]] for it in items], timing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF repo id or local folder of a released model")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--attn", default="flash_attention_2")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--enc-batch", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    a = ap.parse_args()
    model = load(a.model, a.attn)
    rows, timing = run_items(model, read_jsonl(a.input), a.batch, a.enc_batch, a.max_new_tokens)
    write_jsonl(a.output, rows)
    print(json.dumps({"attn": a.attn, **timing}))


if __name__ == "__main__":
    main()
