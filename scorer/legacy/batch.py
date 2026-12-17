"""
Old CSV-driven batch scoring (port of ``score_multiple_signals``).

It relies on the old project layout: a CSV with ``proj_dir`` and ``channel_selected`` columns,
and in each project a ``processed/`` folder whose newest sub-folder is found by a fixed slice of
its path. New scripts can loop over folders with ``SleepScorer.score_folder`` and
``save_states`` instead.
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np

from scorer.inference.scoring import SleepScorer, save_states

log = logging.getLogger(__name__)


def _legacy_folder_key(p: Path) -> str:
    """Sort key of the old batch scorer: a fixed slice of the path that holds the folder's timestamp."""
    return str(p)[-44:-22]


def score_from_table(meta_csv: str | Path, scorer: SleepScorer, out_dir: str | Path, tag: str = "",
                     overwrite: bool = False, folder_key=_legacy_folder_key, **score_kwargs) -> list[dict]:
    """Score every project listed in a metadata CSV (port of ``score_multiple_signals``).

    CSV columns: "proj_dir", "channel_selected" ("f" = channel 0, "p" = channel 1) and an
    optional "state_file" with an earlier scoring; if present, Cohen's kappa against it is
    reported. In each project the ``processed/`` folder with the largest ``folder_key`` is
    scored.

    Args:
        meta_csv: The CSV.
        scorer: Loaded scorer.
        out_dir: Folder for ``<project>[_tag]_states.pkl``.
        tag: Optional suffix for output names.
        overwrite: Re-score projects whose output exists.
        folder_key: Sort key choosing the folder to score.
        **score_kwargs: Passed to ``score_folder``.

    Returns:
        One dict per scored project (windows, output path, optional kappa).
    """
    import pandas as pd
    from sklearn.metrics import cohen_kappa_score

    out_dir = Path(out_dir)
    rows = []
    df = pd.read_csv(meta_csv)
    for _, row in df.iterrows():
        proj = Path(row["proj_dir"])
        ch = {"f": 0, "p": 1}.get(str(row["channel_selected"]).strip().lower())
        if ch is None:
            log.error("%s: cannot parse channel_selected=%r", proj, row["channel_selected"])
            continue
        out_path = out_dir / f"{proj.name}{('_' + tag) if tag else ''}_states.pkl"
        if out_path.exists() and not overwrite:
            log.info("%s exists, skipping", out_path)
            continue
        processed = sorted((p for p in (proj / "processed").iterdir() if p.is_dir()), key=folder_key)
        if not processed:
            log.error("%s: no processed folders", proj)
            continue
        result = scorer.score_folder(processed[-1], channel=ch, **score_kwargs)
        save_states(result, out_path)
        entry = {"recording": proj.name, "windows": len(result.classes), "out": str(out_path)}
        old = row.get("state_file")
        if isinstance(old, str) and Path(old).is_file():
            with open(old, "rb") as f:
                old_states = np.asarray(pickle.load(f))
            n = min(len(old_states), len(result.gui_codes))
            entry["kappa_vs_previous"] = float(cohen_kappa_score(old_states[:n], result.gui_codes[:n]))
        rows.append(entry)
        log.info("scored %s", entry)
    kappas = [r["kappa_vs_previous"] for r in rows if "kappa_vs_previous" in r]
    if kappas:
        log.info("mean kappa vs previous scoring: %.3f over %d recordings", float(np.mean(kappas)), len(kappas))
    return rows
