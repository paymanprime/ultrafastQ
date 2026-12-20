# SPDX-License-Identifier: MIT
"""Array-API backends and batching: the NumPy reference is always available; accelerated backends are opt-in and
equal to it within a stated tolerance (rule G19), and nondeterministic ones are barred from certification."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np

_STATE = {"backend": "numpy", "device": None}


@dataclass(frozen=True)
class BackendInfo:
    name: str
    available: bool
    default: bool
    float64: bool
    deterministic: bool
    note: str = ""


def _available(name: str) -> bool:
    try:
        importlib.import_module(name)
        return True
    except Exception:
        return False


def backend_report() -> list:
    return [BackendInfo("numpy", True, _STATE["backend"] == "numpy", True, True, "the reference implementation, always available"),
            BackendInfo("jax", _available("jax"), _STATE["backend"] == "jax", True, False,
                        "float64 only with jax_enable_x64; reductions are not bitwise deterministic on accelerators"),
            BackendInfo("torch", _available("torch"), _STATE["backend"] == "torch", True, False,
                        "deterministic algorithms must be requested explicitly")]


def set_backend(name: str, *, device: Optional[str] = None) -> str:
    if name not in ("numpy", "jax", "torch"):
        raise ValueError("backend must be 'numpy', 'jax' or 'torch'")
    if name != "numpy" and not _available(name):
        raise ImportError(f"backend {name!r} is not installed; the NumPy reference stays active")
    _STATE["backend"] = name
    _STATE["device"] = device
    return name


def current_backend() -> str:
    return _STATE["backend"]


def xp() -> Any:
    """The array module of the current backend (jax.numpy or torch are opt-in; numpy otherwise)."""
    if _STATE["backend"] == "jax":
        import jax.numpy as jnp
        return jnp
    if _STATE["backend"] == "torch":
        import torch
        return torch
    return np


def certification_allowed() -> bool:
    """Certification-producing calls run only on deterministic float64 backends."""
    info = {b.name: b for b in backend_report()}[_STATE["backend"]]
    return bool(info.deterministic and info.float64)


def batched(fn: Callable, items: Sequence[Any], *, chunk: Optional[int] = None) -> list:
    """Evaluate ``fn`` on items in chunks; the result equals the element-wise loop for any chunk size."""
    items = list(items)
    if chunk is None or chunk >= len(items):
        return [fn(x) for x in items]
    out = []
    for k in range(0, len(items), int(chunk)):
        out.extend(fn(x) for x in items[k:k + int(chunk)])
    return out


def contract_order2(kernel: np.ndarray, weights: np.ndarray, phases: np.ndarray, *, backend: Optional[str] = None) -> np.ndarray:
    """The order-2 contraction Σ_kj w_k e*_k K_kj w_j e_j on the requested backend (reference: numpy)."""
    name = backend or _STATE["backend"]
    K = np.asarray(kernel, dtype=complex)
    Ew = np.asarray(phases, dtype=complex) * np.asarray(weights, float)[None, :]
    if name == "jax" and _available("jax"):
        import jax
        import jax.numpy as jnp
        jax.config.update("jax_enable_x64", True)
        return np.asarray(jnp.conj(jnp.asarray(Ew)) @ jnp.asarray(K) @ jnp.asarray(Ew).T)
    if name == "torch" and _available("torch"):
        import torch
        Kt, Et = torch.as_tensor(K), torch.as_tensor(Ew)
        return (torch.conj(Et) @ Kt @ Et.T).numpy()
    return np.conj(Ew) @ K @ Ew.T


__all__ = ["BackendInfo", "backend_report", "set_backend", "current_backend", "xp", "certification_allowed", "batched",
           "contract_order2"]
