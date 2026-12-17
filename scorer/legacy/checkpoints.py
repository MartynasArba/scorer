"""
Reading checkpoints written before the self-describing format (``scorer-ckpt-v1``).

Old files are raw state dicts (or bare pickles for random forests) with no record of the
settings they were trained with. The functions here recognise them by their keys and fill in
the settings the old code actually used; ``scorer.models.checkpoints`` and
``scorer.inference.scoring`` call them only when a file turns out to be old. Every assumption
is logged, and ``legacy_meta`` arguments override it.
"""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)

LEGACY_FS = 250.0
THREE_STATE_META = {"label_scheme": "3state", "class_names": ["Wake", "NREM", "REM"]}


def legacy_equivalent_lowpass(fs: float, nominal_hz: float = 49.0) -> float:
    """Return the cut-off the old code actually applied to data sampled at ``fs``.

    The old normalisation assumed 250 Hz, so its nominal 49 Hz filter cut at 49 * fs / 250 on
    other rates (25.1 Hz at 128 Hz). Use this to reproduce old inputs exactly.
    """
    return min(nominal_hz, LEGACY_FS / 2.0 - 1.0) * fs / LEGACY_FS


def legacy_encoder(state: dict, legacy_meta: dict | None = None, source: str = "") -> tuple[dict, dict]:
    """Prepare an old raw encoder state dict for loading.

    Wrapper checkpoints (``SupConSleepCNN``: ``encoder.*`` + ``projection_head.*``; the old
    ``ContextAwareSleepScorer``: ``encoder.*`` + ``rnn.*`` + ``classifier.*``) are reduced to
    their encoder part. The window length comes from the Hann buffer (sample rate = window / 4 s),
    and the low-pass is the one the old code really applied.

    Args:
        state: The raw state dict.
        legacy_meta: Facts that cannot be inferred (arch, sample_rate, win_len, lowpass_hz).
        source: File name for messages.

    Returns:
        ``(encoder_state, meta)``.

    Raises:
        RuntimeError: If neither the Hann buffer nor ``legacy_meta`` gives the sample rate and
            window length.
    """
    if any(k.startswith("encoder.") for k in state):
        state = {k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")}
    meta = {"arch": "SCDSSleepCNN", **THREE_STATE_META, "legacy_checkpoint": True}
    if "hann_window" in state:
        meta["win_len"] = int(state["hann_window"].shape[0])
        meta["sample_rate"] = meta["win_len"] / 4.0
    meta.update(legacy_meta or {})
    if "sample_rate" not in meta or "win_len" not in meta:
        raise RuntimeError(f"{source}: old checkpoint without Hann buffer; pass legacy_meta with sample_rate and win_len")
    meta.setdefault("lowpass_hz", legacy_equivalent_lowpass(meta["sample_rate"]))
    meta.setdefault("clip", 4.0)
    log.warning("%s: old-format checkpoint, assuming %s", source,
                {k: meta[k] for k in ("arch", "sample_rate", "win_len", "lowpass_hz")})
    return state, meta


def load_legacy_gru_state(state_dict: dict) -> tuple[dict, dict]:
    """Split an old ``ContextAwareSleepScorer`` state dict into its two parts.

    Returns:
        ``(encoder_state, head_state)``: the ``encoder.*`` keys with the prefix removed,
        and every other key, ready for ``SCDSSleepCNN`` and ``GRUSequenceHead``.
    """
    enc = {k[len("encoder."):]: v for k, v in state_dict.items() if k.startswith("encoder.")}
    head = {k: v for k, v in state_dict.items() if not k.startswith("encoder.")}
    return enc, head


def legacy_head(state: dict, legacy_meta: dict | None = None, source: str = "") -> tuple[dict, dict, str]:
    """Recognise an old raw head state dict and give it metadata.

    An old ``ContextAwareSleepScorer`` (encoder + GRU in one file) becomes a ``gru`` head with
    sequences of 10; old ``ContextResMLP`` weights become a ``context_mlp`` head whose input size
    gives the context width (512-d embeddings assumed).

    Args:
        state: The raw state dict.
        legacy_meta: Overrides for the assumed metadata.
        source: File name for messages.

    Returns:
        ``(head_state, meta, kind)``.

    Raises:
        RuntimeError: If the keys match neither old head.
    """
    if any(k.startswith("rnn.") for k in state):
        _, state = load_legacy_gru_state(state)
        kind = "gru"
        meta = {"arch": {"embedding_dim": 512, "hidden_dim": 64, "num_classes": 3, "num_layers": 2},
                "seq_len": 10, **THREE_STATE_META, **(legacy_meta or {})}
    elif any(k.startswith("input_proj.") for k in state):
        kind = "context_mlp"
        in_dim = int(state["input_proj.0.weight"].shape[1])
        hidden = int(state["input_proj.0.weight"].shape[0])
        n_blocks = len({k.split(".")[1] for k in state if k.startswith("blocks.")})
        meta = {"arch": {"input_dim": in_dim, "hidden_dim": hidden, "num_classes": 3, "num_blocks": n_blocks,
                         "dropout": 0.2},
                "context_k": (in_dim // 512 - 1) // 2, **THREE_STATE_META, **(legacy_meta or {})}
    else:
        raise RuntimeError(f"{source}: cannot tell which head this old checkpoint belongs to")
    log.warning("%s: old-format %s checkpoint, assuming %s", source, kind, {k: meta[k] for k in meta if k != "arch"})
    return state, meta, kind


def legacy_rf_meta(model, legacy_meta: dict | None = None, source: str = "") -> dict:
    """Return the metadata assumed for a bare random-forest pickle (context k=1, 3-state scheme)."""
    log.warning("%s: old-format RF pickle; assuming context k=1 and the 3-state scheme", source)
    return {"context_k": 1, **THREE_STATE_META,
            "classes_": [int(c) for c in getattr(model, "classes_", [0, 1, 2])], **(legacy_meta or {})}
