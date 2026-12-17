"""
Checkpoints that describe themselves.

New checkpoints are dicts:
    {"format": "scorer-ckpt-v1", "kind": "encoder" | "context_mlp" | "gru" | "linear_probe" | ...,
     "state_dict": {...}, "meta": {...}}
meta always carries what is needed to use the weights correctly: architecture, sample_rate,
win_len, low-pass / clip used in preprocessing, label scheme + class names and, for heads,
the encoder they were trained on (path + content hash).

Loading is STRICT: missing or unexpected keys raise, so a wrong file can never run as a
randomly initialised model. Old raw state dicts still load through ``scorer.legacy.checkpoints``,
which infers their settings (window length from the Hann buffer, the low-pass the old code
actually applied) and logs every assumption.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import logging
import pickle
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from scorer.legacy.cnns import DualStreamSleepCNN, EphysSleepCNN, SleepCNN
from scorer.models.encoders import SCDSSleepCNN

log = logging.getLogger(__name__)

FORMAT = "scorer-ckpt-v1"
RF_FORMAT = "scorer-rf-v1"

ENCODERS = {
    "SCDSSleepCNN": SCDSSleepCNN,
    "SleepCNN": SleepCNN,
    "EphysSleepCNN": EphysSleepCNN,
    "DualStreamSleepCNN": DualStreamSleepCNN,
}
BUILTIN_ENCODERS = tuple(ENCODERS)


def register_encoder(name: str):
    """Class decorator that makes an encoder architecture buildable by name.

    The class must provide ``from_meta(meta) -> nn.Module`` (meta as written by
    ``encoder_meta``), an ``embedding_dim`` attribute and ``get_features`` or ``forward``
    returning [B, embedding_dim]. Used by plugins named in ``[encoder] plugin``.
    """
    def wrap(cls):
        if not hasattr(cls, "from_meta"):
            raise TypeError(f"{cls.__name__} needs a from_meta(meta) classmethod to be registered")
        ENCODERS[name] = cls
        return cls
    return wrap


def _import_plugin(meta: dict) -> None:
    """Import the module named in ``meta['plugin']`` (it registers its architectures)."""
    plugin = meta.get("plugin")
    if plugin:
        import importlib

        importlib.import_module(plugin)


# buffers that are deterministic and may be absent from old checkpoints
_OPTIONAL_KEYS = ("hann_window",)


def file_digest(path: str | Path) -> str:
    """Return a 16-character SHA-1 of a file's bytes; ties heads to the exact encoder file."""
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def now() -> str:
    """Return the local time as an ISO string (seconds)."""
    return _dt.datetime.now().isoformat(timespec="seconds")


def save_checkpoint(path: str | Path, model: nn.Module | dict, kind: str, meta: dict) -> Path:
    """Save weights with their metadata in the self-describing format.

    Args:
        path: Output file; parent folders are created.
        model: Module or state dict; tensors are moved to the CPU.
        kind: "encoder", "context_mlp", "gru", "linear_probe", ...
        meta: Everything needed to use the weights (see the module docstring); a
            "saved" timestamp is added.

    Returns:
        ``path``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = model.state_dict() if isinstance(model, nn.Module) else model
    state = {k: v.detach().cpu() for k, v in state.items()}
    meta = {**meta, "saved": now()}
    torch.save({"format": FORMAT, "kind": kind, "state_dict": state, "meta": meta}, path)
    return path


def read_checkpoint(path: str | Path) -> tuple[dict, dict, str | None, bool]:
    """Read a checkpoint in either format.

    Returns:
        ``(state_dict, meta, kind, is_legacy)``. Old raw state dicts give empty meta,
        ``kind=None`` and ``is_legacy=True``.

    Raises:
        FileNotFoundError: If the file does not exist.
        RuntimeError: For a pickled module (with the one-line conversion to run) or any
            other unrecognised content.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:  # whole pickled nn.Module (old linear_train_eval saved those)
        raise RuntimeError(
            f"{path} is not a plain state dict (probably a pickled nn.Module from torch.save(model)). "
            f"Convert it once with: torch.save(torch.load(p, weights_only=False).state_dict(), p_new)"
        ) from e
    if isinstance(obj, dict) and obj.get("format") == FORMAT:
        return obj["state_dict"], dict(obj["meta"]), obj.get("kind"), False
    if isinstance(obj, dict) and all(torch.is_tensor(v) for v in obj.values()):
        return obj, {}, None, True
    raise RuntimeError(f"{path}: unrecognised checkpoint content ({type(obj)})")


def strict_load(model: nn.Module, state: dict, ignore_unexpected: tuple[str, ...] = (), source: str = "") -> None:
    """Load ``state`` into ``model`` and fail on any key mismatch.

    Args:
        model: Target module.
        state: State dict to load.
        ignore_unexpected: Key prefixes that may be present but unused, e.g.
            "projection_head.".
        source: File name for the error message.

    Raises:
        RuntimeError: If keys are missing (other than deterministic buffers such as
            ``hann_window``) or unexpected.
    """
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.endswith(_OPTIONAL_KEYS)]
    unexpected = [k for k in unexpected if not k.startswith(ignore_unexpected)]
    if missing or unexpected:
        raise RuntimeError(
            f"checkpoint {source} does not match {type(model).__name__}: "
            f"{len(missing)} missing (e.g. {missing[:5]}), {len(unexpected)} unexpected (e.g. {unexpected[:5]})"
        )


def build_encoder(meta: dict) -> nn.Module:
    """Create an untrained encoder from checkpoint metadata ("arch", "sample_rate", "win_len", ...).

    Architectures registered by a plugin (``meta['plugin']``) are built with their
    ``from_meta``.

    Raises:
        KeyError: For an unknown architecture.
    """
    _import_plugin(meta)
    arch = meta.get("arch", "SCDSSleepCNN")
    n_classes = len(meta.get("class_names", ("Wake", "NREM", "REM")))
    if arch == "SCDSSleepCNN":
        return SCDSSleepCNN(num_classes=n_classes, sampling_rate=meta["sample_rate"], win_len=meta["win_len"])
    if arch == "EphysSleepCNN":
        return EphysSleepCNN(num_classes=n_classes, win_len=meta["win_len"])
    if arch == "SleepCNN":
        return SleepCNN(num_classes=n_classes, in_channels=meta.get("in_channels", 7))
    if arch == "DualStreamSleepCNN":
        return DualStreamSleepCNN(num_classes=n_classes)
    if arch in ENCODERS and arch not in BUILTIN_ENCODERS:
        return ENCODERS[arch].from_meta(meta)
    raise KeyError(f"unknown encoder architecture {arch!r}; known: {sorted(ENCODERS)}")


def encoder_meta(cfg_signal: Any, scheme, arch: str = "SCDSSleepCNN", **extra) -> dict:
    """Build the metadata for a new encoder from the ``[signal]`` config section and the
    label scheme; extra keyword arguments are added as is.
    """
    return {
        "arch": arch,
        "sample_rate": float(cfg_signal.sample_rate),
        "win_len": int(cfg_signal.win_len),
        "channels": list(cfg_signal.channels),
        "lowpass_hz": cfg_signal.lowpass_hz,
        "clip": float(cfg_signal.clip),
        "label_scheme": scheme.name,
        "class_names": list(scheme.class_names),
        **extra,
    }


def load_encoder(path: str | Path, device: str | torch.device = "cpu", expect: dict | None = None,
                 legacy_meta: dict | None = None) -> tuple[nn.Module, dict]:
    """Load an encoder checkpoint (new or old format) in eval mode.

    Args:
        path: Checkpoint file. Wrapper checkpoints (SupCon, old context models) are
            accepted; only their ``encoder.*`` part is used.
        device: Device to move the model to.
        expect: Values the checkpoint must agree with, e.g.
            ``{"sample_rate": 128, "win_len": 512}``.
        legacy_meta: Facts about old raw state dicts that cannot be inferred
            (arch, sample_rate, lowpass_hz). Without it, old checkpoints get the window
            length from the Hann buffer and the low-pass the old code really applied.

    Returns:
        ``(model, meta)``; meta also carries the file path and digest.

    Raises:
        RuntimeError: If the file is a head checkpoint, disagrees with ``expect``, or
            does not match the architecture.
    """
    state, meta, kind, legacy = read_checkpoint(path)
    if kind not in (None, "encoder"):
        raise RuntimeError(f"{path} is a {kind!r} checkpoint, not an encoder")
    if legacy:
        from scorer.legacy.checkpoints import legacy_encoder

        state, meta = legacy_encoder(state, legacy_meta, str(path))
    for key, value in (expect or {}).items():
        if key in meta and meta[key] is not None and value is not None and float(meta[key]) != float(value):
            raise RuntimeError(f"{path}: checkpoint {key}={meta[key]} but expected {value}")
    model = build_encoder(meta)
    strict_load(model, state, ignore_unexpected=("projection_head.",), source=str(path))
    meta["path"] = str(path)
    meta["digest"] = file_digest(path)
    return model.to(device).eval(), meta


def save_rf_bundle(path: str | Path, model, meta: dict) -> Path:
    """Pickle a random-forest head together with its metadata; returns ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"format": RF_FORMAT, "kind": "context_rf", "model": model, "meta": {**meta, "saved": now()}}, f,
                    protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load_rf_bundle(path: str | Path, legacy_meta: dict | None = None) -> tuple[Any, dict]:
    """Load a random-forest head and its metadata.

    Old bare pickles are accepted with assumed metadata (context k=1, 3-state scheme).
    Pickle files can run code when loaded: only load bundles you created.

    Returns:
        ``(model, meta)``.
    """
    with open(path, "rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, dict) and obj.get("format") == RF_FORMAT:
        return obj["model"], dict(obj["meta"])
    from scorer.legacy.checkpoints import legacy_rf_meta

    return obj, legacy_rf_meta(obj, legacy_meta, str(path))
