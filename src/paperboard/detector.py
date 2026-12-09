"""Optional style marker: Wizard Boxer's neural text classifier, run on each abstract.

Wizard Boxer (https://github.com/benjamin-recht/wizard-boxer, MIT; Benjamin Recht)
fine-tunes all of ModernBERT-base (Answer.AI and LightOn, Apache-2.0) plus a linear
head to tell pre-Nov-2022 human text (12 domains, plus peS2o econ/social-science
abstracts) from text written by open-weights language models. This is release
v0.2.0: a full 298 MB fp16 checkpoint from its GitHub release, hash-checked and
cached under .cache/; only the base model's config and tokenizer are fetched, at a
pinned revision. The preprocessing and model code follow v0.2.0's
standalone/predict.py (NFKC, digit masking, 300-word windows with the k2 rule).

The score is shown as a small marker with neutral wording and is not part of the
ranking. Needs the `detector` extra (torch, transformers, safetensors); without it,
or if anything fails, the run goes on without markers.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
import urllib.request

import numpy as np

from .paths import ROOT

CACHE = ROOT / ".cache" / "detector"
BASE = "answerdotai/ModernBERT-base"
BASE_REVISION = "8949b909ec900327062f0ebf497f51aef5e6f0c8"
RELEASE_URL = "https://github.com/benjamin-recht/wizard-boxer/releases/download/v0.2.0/"
FILES = {
    "v2_r2_ft.safetensors": "a484f5aa9edda43c17921c9fd5df3982d89bde11a5f44f0b241ad15cd4b951aa",
    "v2_r2_ft_meta.json": "e29b9a0ed005e7ff799cae24b66d4d47c2dba3347f95a5fd6ab0104ccc2aaf15",
}
_DIGITS = re.compile(r"\d+(?:[.,]\d+)*")
_RUNON = re.compile(r"([a-z])\.([A-Z][a-z])")


def available() -> bool:
    try:
        import safetensors  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


def normalize(text: str, mask_digits: bool = False) -> str:
    """Wizard Boxer v0.2.0's training-time cleanup (abstracts have their lines unwrapped first)."""
    text = unicodedata.normalize("NFKC", re.sub(r"\s+", " ", text))
    text = _RUNON.sub(r"\1. \2", text)
    text = text.replace("``", '"').replace("''", '"')
    text = text.replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"')
    if mask_digits:
        text = _DIGITS.sub("0", text)
    return text.strip()


def _windows(text: str, size: int = 300, stride: int = 250, min_tail: int = 80) -> list[str]:
    """Wizard Boxer's overlapping word windows for texts over ~380 words (rare for abstracts)."""
    words = text.split()
    if len(words) <= size + min_tail:
        return [text]
    out: list[str] = []
    for start in range(0, len(words), stride):
        chunk = words[start:start + size]
        if out and len(chunk) < min_tail:
            break
        out.append(" ".join(chunk))
        if start + size >= len(words):
            break
    return out


def _fetch() -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, sha in FILES.items():
        path = CACHE / name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            data = urllib.request.urlopen(RELEASE_URL + name, timeout=300).read()
            if hashlib.sha256(data).hexdigest() != sha:
                raise RuntimeError(f"checksum mismatch for {name}")
            path.write_bytes(data)
    return json.loads((CACHE / "v2_r2_ft_meta.json").read_text())


def score(texts: list[str], batch_size: int = 16, log=print) -> np.ndarray:
    """Probability, per text, that the classifier assigns to the machine-generated class."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    import torch.nn as nn
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
    meta = _fetch()
    torch.set_num_threads(os.cpu_count() or 1)
    hub = dict(revision=BASE_REVISION, cache_dir=str(CACHE / "hub"))

    class Detector(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # The checkpoint holds every weight; only the base model's config is needed.
            self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(BASE, **hub))
            self.head = nn.Linear(self.encoder.config.hidden_size, 1)

        def forward(self, input_ids, attention_mask):
            h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            m = attention_mask.unsqueeze(-1).type_as(h)
            return self.head((h * m).sum(1) / m.sum(1).clamp(min=1e-6)).squeeze(-1)

    tok = AutoTokenizer.from_pretrained(BASE, **hub)
    model = Detector()
    weights = {k: v.float() for k, v in load_file(str(CACHE / "v2_r2_ft.safetensors")).items()}
    model.load_state_dict(weights, strict=True)
    model.eval()

    mask = bool(meta.get("mask_digits", False))
    wins = [_windows(normalize(t)) for t in texts]
    flat = [normalize(w, mask_digits=mask) for ws in wins for w in ws]
    probs = np.zeros(len(flat))
    order = sorted(range(len(flat)), key=lambda i: len(flat[i]))   # less padding per batch
    with torch.no_grad():
        for b in range(0, len(order), batch_size):
            idx = order[b:b + batch_size]
            enc = tok([flat[i] for i in idx], padding=True, truncation=True,
                      max_length=int(meta.get("max_length", 512)), return_tensors="pt")
            probs[idx] = torch.sigmoid(model(enc["input_ids"], enc["attention_mask"])).numpy()
    # One score per text; for multi-window texts, the second-highest window (Wizard Boxer's k2 rule).
    out, k = np.zeros(len(texts)), 0
    for i, ws in enumerate(wins):
        s = sorted(probs[k:k + len(ws)], reverse=True)
        out[i] = s[1] if len(s) > 1 else s[0]
        k += len(ws)
    return out


def annotate(papers: list[dict], cfg: dict, log=print) -> None:
    """Set p["style_score"] and p["style_mark"] on every paper, or leave them unset."""
    dc = cfg.get("detector") or {}
    if not dc.get("enabled"):
        return
    if not available():
        log("detector: torch/transformers not installed (uv sync --extra detector); no style markers")
        return
    try:
        s = score([p["abstract"] for p in papers], log=log)
    except Exception as e:  # a marker is never worth failing the nightly run for
        log(f"detector failed, no style markers: {e!r}")
        return
    thr = float(dc.get("threshold", 0.5))
    for p, v in zip(papers, s):
        words = len(p["abstract"].split())
        p["style_score"] = round(float(v), 4)
        # The classifier was trained on passages of 50+ words.
        p["style_mark"] = bool(v >= thr and words >= 50)
    n = sum(p["style_mark"] for p in papers)
    log(f"detector: {n} of {len(papers)} abstracts at or above {thr}")
