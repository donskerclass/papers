"""Optional style marker: Wizard Boxer's neural text classifier, run on each abstract.

Wizard Boxer (https://github.com/benjamin-recht/wizard-boxer, MIT; Benjamin Recht)
fine-tunes the top four blocks of ModernBERT-base (Answer.AI and LightOn,
Apache-2.0) plus a linear head to tell pre-2022 human text from text written by
open-weights language models. Pre-2022 arXiv abstracts were one of its training
domains. The fine-tuned weights are a 40 MB delta over the public base model; both
are downloaded at a pinned revision and checked, then cached under .cache/.
The model code below follows Wizard Boxer's standalone/predict.py.

The score is shown as a small marker with neutral wording and is not part of the
ranking. Needs the `detector` extra (torch, transformers, safetensors); without it,
or if anything fails, the run goes on without markers.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request

import numpy as np

from .paths import ROOT

CACHE = ROOT / ".cache" / "detector"
BASE = "answerdotai/ModernBERT-base"
BASE_REVISION = "8949b909ec900327062f0ebf497f51aef5e6f0c8"
DELTA_COMMIT = "35d19fb15b2a8f99520cadf7dff30ceeac83a990"
DELTA_URL = f"https://raw.githubusercontent.com/benjamin-recht/wizard-boxer/{DELTA_COMMIT}/standalone/model/"
FILES = {
    "r1_ft_delta.safetensors": "cc787dccc4feec4330a68452d61c8b6a8cd15f0f2acf7553ee5c1574cb8ee2cc",
    "r1_ft_meta.json": "aa3b3729bdc3067703e4b314bdec36104dbd85df8896c5b85a0b56a827cad79d",
}


def available() -> bool:
    try:
        import safetensors  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


def normalize(text: str) -> str:
    """Wizard Boxer's training-time cleanup, plus unwrapping lines as it did for arXiv."""
    text = text.replace("``", '"').replace("''", '"')
    text = text.replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip()


def _fetch() -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, sha in FILES.items():
        path = CACHE / name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            data = urllib.request.urlopen(DELTA_URL + name, timeout=120).read()
            if hashlib.sha256(data).hexdigest() != sha:
                raise RuntimeError(f"checksum mismatch for {name}")
            path.write_bytes(data)
    return json.loads((CACHE / "r1_ft_meta.json").read_text())


def score(texts: list[str], batch_size: int = 16, log=print) -> np.ndarray:
    """Probability, per text, that the classifier assigns to the machine-generated class."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    import torch.nn as nn
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
    meta = _fetch()
    torch.set_num_threads(os.cpu_count() or 1)
    hub = dict(revision=BASE_REVISION, cache_dir=str(CACHE / "hub"))

    class Detector(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = AutoModel.from_pretrained(BASE, **hub)
            self.head = nn.Linear(self.encoder.config.hidden_size, 1)

        def forward(self, input_ids, attention_mask):
            h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            m = attention_mask.unsqueeze(-1).type_as(h)
            return self.head((h * m).sum(1) / m.sum(1).clamp(min=1e-6)).squeeze(-1)

    tok = AutoTokenizer.from_pretrained(BASE, **hub)
    model = Detector()
    delta = {k: v.float() for k, v in load_file(str(CACHE / "r1_ft_delta.safetensors")).items()}
    _, unexpected = model.load_state_dict(delta, strict=False)
    if unexpected:
        raise RuntimeError(f"unexpected tensors in the delta checkpoint: {unexpected}")
    model.eval()

    out = np.zeros(len(texts))
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))   # less padding per batch
    with torch.no_grad():
        for b in range(0, len(order), batch_size):
            idx = order[b:b + batch_size]
            enc = tok([texts[i] for i in idx], padding=True, truncation=True,
                      max_length=int(meta.get("max_length", 512)), return_tensors="pt")
            out[idx] = torch.sigmoid(model(enc["input_ids"], enc["attention_mask"])).numpy()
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
        s = score([normalize(p["abstract"]) for p in papers], log=log)
    except Exception as e:  # a marker is never worth failing the nightly run for
        log(f"detector failed, no style markers: {e!r}")
        return
    thr = float(dc.get("threshold", 0.6728))
    for p, v in zip(papers, s):
        words = len(p["abstract"].split())
        p["style_score"] = round(float(v), 4)
        # The classifier was trained on passages of 50+ words.
        p["style_mark"] = bool(v >= thr and words >= 50)
    n = sum(p["style_mark"] for p in papers)
    log(f"detector: {n} of {len(papers)} abstracts at or above {thr}")
