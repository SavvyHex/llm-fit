"""Infer model parameters and quantisation from a GGUF filename.

Only the filename is read, never the file itself, so this works on a path that
does not exist yet and costs nothing. Everything it derives is overridable on
the command line, because filename conventions are not a standard.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Optional

# llama.cpp quant names, longest first so Q4_K_M wins over Q4_K.
QUANTS = (
    "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q5_0", "Q4_K_M", "Q4_K_S", "Q4_0",
    "Q3_K_M", "Q3_K_S", "Q3_K_L", "Q2_K", "IQ4_XS", "IQ3_XS", "IQ2_XS",
    "F16", "BF16", "F32",
)

_PARAMS = re.compile(r"(\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z])")
_QUANT = re.compile(
    r"(?<![A-Za-z0-9])(" + "|".join(re.escape(q) for q in QUANTS) + r")(?![A-Za-z0-9])"
)


@dataclass
class ModelMeta:
    name: str
    params_b: Optional[float]
    quant: str

    def to_dict(self) -> dict:
        return {"name": self.name, "params_b": self.params_b, "quant": self.quant}


def infer(path: str, params_b: Optional[float] = None, quant: Optional[str] = None) -> ModelMeta:
    """Work out name, parameter count and quantisation for a model file."""
    base = os.path.basename(path)
    name = re.sub(r"\.gguf$", "", base, flags=re.IGNORECASE)

    found_params = None
    for match in _PARAMS.finditer(name):
        value = float(match.group(1))
        if 0.1 <= value <= 1000:
            found_params = value
    found_quant = _QUANT.search(name)

    return ModelMeta(
        name=name,
        params_b=params_b if params_b is not None else found_params,
        quant=(quant or (found_quant.group(1) if found_quant else "unknown")).upper(),
    )
