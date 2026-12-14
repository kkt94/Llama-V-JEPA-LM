# Fast inference

Faster ways to run the released Llama-V-JEPA-LM models, for all seven checkpoints (Qwen3, Llama and the 30B
mixture-of-experts model). The released model code is used as is; the prompts are built with each model's own
processing functions.

| Backend | File | What it gives |
|---|---|---|
| Hugging Face + FlashAttention 2 | `fast_hf.py` | FlashAttention 2 for the language model, parallel video decoding, batched video encoding, batched multiple choice and batched generation |
| vLLM | `vllm_run.py` | the language model served by vLLM from prompt embeddings |
| SGLang | `sglang_run.py` | the language model served by SGLang from input embeddings |
| TokenSpeed | `tokenspeed_run.py`, `tokenspeed_plugin/` | the language model served by TokenSpeed through a model plugin (video features passed as a multimodal item) |

Every path gives the same interface as the model: multiple choice scored by the option letters (the rule of
`model.choose`) and greedy generation with the prompt and stop tokens of `model.chat`.

## Hugging Face (batched, FlashAttention 2)

```bash
pip install flash-attn
```

```python
from fast_hf import load, encode, choose_batch, chat_batch

model = load("kkt94/Llama-V-JEPA-LM-Qwen3-4B", attn="flash_attention_2")
ev = encode(model, ["a.mp4", "b.mp4"])            # encode each video once, reuse it for several questions
choose_batch(model, ev, ["What does the person do?"] * 2, [["opens a door", "closes a door"]] * 2)
chat_batch(model, ev, ["Describe what happens."] * 2)
```

Or from the command line, one question per line:

```bash
python fast_hf.py --model kkt94/Llama-V-JEPA-LM-Qwen3-4B --input questions.jsonl --output answers.jsonl
```

```json
{"id": "q1", "video": "/abs/a.mp4", "question": "Which way does the ball roll?", "options": ["left", "right"], "start_sec": 0, "end_sec": 10}
```

Without `options` the line is answered by generation; `start_sec` / `end_sec` are optional.

## Serving engines (vLLM, SGLang, TokenSpeed)

The video encoder and the bridge run in PyTorch; the engine serves the language model.

1. Export the language model once in the standard Hugging Face format (`Qwen3ForCausalLM`, `LlamaForCausalLM` or
   `Qwen3MoeForCausalLM`, with per-expert weights for the 30B model):

   ```bash
   python export_llm.py --model kkt94/Llama-V-JEPA-LM-Qwen3-4B --out ./llm_qwen3_4b
   ```

2. Compute the prompt embeddings in the model's environment (this keeps the engine's environment independent of the
   model's `transformers` version):

   ```bash
   python make_embeds.py --model kkt94/Llama-V-JEPA-LM-Qwen3-4B --input questions.jsonl --output embeds.pt
   ```

3. Run an engine:

   ```bash
   python vllm_run.py       --llm ./llm_qwen3_4b --embeds embeds.pt --output answers.jsonl
   python sglang_run.py     --llm ./llm_qwen3_4b --embeds embeds.pt --output answers.jsonl
   python tokenspeed_run.py --llm ./llm_qwen3_4b --embeds embeds.pt --output answers.jsonl
   ```

   `vllm_run.py` and `sglang_run.py` also take `--model` and `--input` instead of `--embeds` to do everything in one
   process when the engine's environment can import the released model code.

Built with vLLM 0.33, SGLang 1.0 and TokenSpeed 0.1.1.

### Rotary embeddings

The models were trained with the rotary frequencies rounded to bf16 (`rope_inv_freq_bf16` in the config). The engine
scripts apply the same rounding by default (`--rope-bf16`; `--no-rope-bf16` turns it off). For SGLang and TokenSpeed this
is done by `rope_bf16_site/`, a `sitecustomize` the scripts put on `PYTHONPATH`, so it also reaches the engine's worker
processes.

### Engine notes

- **vLLM:** the rotary patch lives in the launching process, so the engine runs in-process with tensor parallel 1.
  Multiple choice reads the option letters from the top-20 log-probabilities.
- **SGLang:** input embeddings require the radix cache off (set by the script) and travel as float lists, so requests
  are sent in chunks (`--chunk`). Multiple choice asks for the log-probabilities of the option letters directly.
  `--tp` sets tensor parallel.
- **TokenSpeed:** TokenSpeed does not take raw input embeddings, so the language model is served through a plugin.
  Install it once in the TokenSpeed environment:

  ```bash
  pip install --upgrade tokenspeed --extra-index-url https://lightseek.org/whl/nightly
  pip install -e tokenspeed_plugin transformers
  ```

  The plugin registers `VJepaQwen3ForCausalLM`, `VJepaLlamaForCausalLM` and `VJepaQwen3MoeForCausalLM`; the script
  writes a sibling folder `<llm>_tokenspeed` (weights linked, only the architecture name changed) and serves it.
  Requests carry the prompt token ids and the video features as one multimodal item. `--tp` sets tensor parallel.
