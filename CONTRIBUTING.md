# Contributing

Contributions are welcome: bug reports, fixes, new inference backends, examples, evaluation scripts and documentation.

## Workflow

1. **Fork** this repository on GitHub (button at the top right).
2. Clone your fork and create a branch:
   ```bash
   git clone git@github.com:<your-account>/Llama-V-JEPA-LM.git
   cd Llama-V-JEPA-LM
   git remote add upstream https://github.com/kkt94/Llama-V-JEPA-LM.git
   git checkout -b fix-short-description
   ```
3. Make your change and commit it with a short message in English.
4. Keep your branch up to date: `git fetch upstream && git rebase upstream/main`.
5. Push the branch to your fork and open a **pull request** against `main`. Describe what changed and how you ran it.

One topic per pull request keeps reviews short.

## What to check before opening a pull request

- **Model code (`llama_vjepa_lm/`):** the same files are loaded by the Hugging Face repositories through
  `trust_remote_code=True`, so a change must keep all seven models loading. Run `model.chat` and `model.choose` on one
  video with at least one Qwen3 and one Llama model.
- **Inference (`inference/`):** run the script you changed on a few questions and compare its answers with
  `model.choose` / `model.chat`.
- **Training (`training/`):** see [`training/README.md`](training/README.md) for the configs and the evaluation harness.

## Ideas

- More backends: llama.cpp / Ollama, Unsloth, a vLLM model plugin for tensor parallel
- Examples on natural videos, notebooks, a Gradio app
- Evaluation on further video benchmarks

## Issues

Use the issue templates for bug reports and feature requests. For a bug, include the model, the package versions
(`torch`, `transformers`, engine) and the smallest input that shows it.
