"""Round the rotary inverse frequencies of an inference engine to bf16, in every process it starts.

The released models were trained and evaluated with the rotary frequencies rounded to bf16 (config
rope_inv_freq_bf16). Engines such as SGLang (and vLLM with multiprocessing or tensor parallel) build their rotary
modules in spawned worker processes, where a patch applied in the launching process does not exist. Python imports
`sitecustomize` at start-up from sys.path, so putting this folder on PYTHONPATH with VJLM_ROPE_BF16=1 installs the
patch in the launcher and in every worker:

    VJLM_ROPE_BF16=1 PYTHONPATH=/path/to/rope_bf16_site:$PYTHONPATH python sglang_run.py ...

The patch wraps `_compute_inv_freq` and `_compute_cos_sin_cache` of every class defined in the engine's rotary-embedding
modules, as they are imported, and rounds their results to bf16 values (keeping the dtype):
- inverse frequencies: only the outermost call is rounded. Scaled variants (e.g. Llama 3's) call the base method
  through super() and must scale the fp32 base frequencies first, as the released code rounds the final frequencies.
- cos/sin table: the released model computes cos/sin in fp32 and casts them to bf16. Engines that keep the table in
  fp32 (TokenSpeed; SGLang on some CUDA paths) get the reference values this way; for a bf16 table it changes nothing.
Whether the GPU kernels actually read these tables (and not cos/sin computed from rope_theta inside a fused kernel)
is checked end to end by running with and without the patch (--no-rope-bf16): the outputs must differ.

Note: this file shadows any other `sitecustomize` on the path; it chains to the next one it finds.
"""
import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys
import threading

PREFIXES = (
    "vllm.model_executor.layers.rotary_embedding",
    "sglang.srt.layers.rotary_embedding",
    "tokenspeed.runtime.layers.rotary_embedding",
)
METHODS = ("_compute_inv_freq", "_compute_cos_sin_cache")
_tls = threading.local()
_patched = []


def _wrap(fn, method):
    def wrapped(self, *args, **kwargs):
        key = "depth_" + method
        depth = getattr(_tls, key, 0)
        setattr(_tls, key, depth + 1)
        try:
            out = fn(self, *args, **kwargs)
        finally:
            setattr(_tls, key, depth)
        if depth == 0:
            import torch
            if isinstance(out, torch.Tensor) and out.is_floating_point():
                out = out.to(torch.bfloat16).to(out.dtype)
        return out
    wrapped.__name__ = method
    wrapped._vjlm_rope_bf16 = True
    return wrapped


def patch_module(mod):
    for name, cls in list(vars(mod).items()):
        if not isinstance(cls, type) or cls.__module__ != mod.__name__:
            continue
        for method in METHODS:
            fn = cls.__dict__.get(method)
            if fn is None or getattr(fn, "_vjlm_rope_bf16", False) or isinstance(fn, (staticmethod, classmethod)):
                continue
            setattr(cls, method, _wrap(fn, method))
            _patched.append(f"{mod.__name__}.{name}.{method}")
            if os.environ.get("VJLM_ROPE_BF16_VERBOSE", "1") == "1":
                print(f"[rope_bf16 pid {os.getpid()}] patched {mod.__name__}.{name}.{method}", file=sys.stderr)


class _Loader(importlib.abc.Loader):
    def __init__(self, inner):
        self.inner = inner

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        patch_module(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if not fullname.startswith(PREFIXES):
            return None
        for finder in sys.meta_path:
            if finder is self:
                continue
            spec = getattr(finder, "find_spec", lambda *a: None)(fullname, path, target)
            if spec is not None:
                if spec.loader is not None and not isinstance(spec.loader, _Loader):
                    spec.loader = _Loader(spec.loader)
                return spec
        return None


def install():
    """idempotent; also patches rotary modules that are already imported"""
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
    for name, mod in list(sys.modules.items()):
        if mod is not None and name.startswith(PREFIXES):
            patch_module(mod)
    return _patched


def _chain_next_sitecustomize():
    here = os.path.dirname(os.path.abspath(__file__))
    for entry in sys.path:
        if not entry or os.path.abspath(entry) == here:
            continue
        spec = importlib.machinery.PathFinder.find_spec("sitecustomize", [entry])
        if spec is not None and spec.origin and os.path.dirname(os.path.abspath(spec.origin)) != here:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return


if os.environ.get("VJLM_ROPE_BF16") == "1":
    install()
if __name__ == "sitecustomize":   # at interpreter start-up only; *_run.py load this file under another name and the
    try:                          # real sitecustomize has already run in that process
        _chain_next_sitecustomize()
    except Exception as e:  # never break interpreter start-up
        print(f"[rope_bf16] could not run the next sitecustomize: {e}", file=sys.stderr)
