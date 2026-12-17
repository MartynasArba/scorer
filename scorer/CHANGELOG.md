# Changelog

## 1.0.0 (2026-12-16)

First tagged release. The pipeline, scoring API and GUI are those of the refactored package used
for the v2 study; this release removes code nothing used, moves pre-1.0 compatibility code into
`scorer.legacy`, adds rec-norm heads and makes the 250 Hz pipeline a first-class template.

### Added
- **Rec-norm heads**: `embedding_norm = "recording"` in `[context_mlp]`, `[context_rf]` and
  `[linear_probe]` z-scores every embedding dimension within each recording before the head. The
  setting is stored with the head; `evaluate`, `SleepScorer` and the GUI apply it. This is the
  best head of the v2 study (`MLP_RZ`); the templates now use it for `context_mlp`.
- `SleepScorer` and the GUI score heads trained by `scorer_study.headlab` with variant `rz`
  correctly (before 1.0 they ran without the per-recording z-score and gave wrong states without
  any error). Study heads that also need spectral features are refused with a clear message.
- The GUI's automatic-scoring tab lists `context_mlp_rz` / `context_rf_rz` heads found next to a
  run's heads.
- `pipeline_250hz.toml` has the same sections and settings as `pipeline_128hz.toml`; only the
  sample rate, window length, cache and dataset paths and the SimCLR shuffle buffer differ.
- GUI preprocessing: a "windows for the 250 Hz models" preset next to the 128 Hz one.
- `python -m scorer.data.external_dataset_conversions --raw-root <folder> --sample-rate 128|250`.
- `python -m scorer.scripts.smoke_test --sample-rate 250`; the smoke test also checks that
  `SleepScorer` reproduces the evaluate stage, that data at the other rate is resampled, and that
  pre-1.0 checkpoints still load.
- `pyproject.toml` (`pip install -e .[all]`, commands `scorer-pipeline` and `scorer-gui`),
  `scorer.__version__`, `.gitignore`.

### Changed
- `scorer.legacy` now holds the pre-1.0 support code: the multi-channel encoders (`cnns.py`, was
  `models/legacy_cnns.py`), recognition of old checkpoints (`checkpoints.py`, was inside
  `models/checkpoints.py` and `inference/scoring.py`; also `legacy_equivalent_lowpass`, was in
  `data/signal.py`, and `load_legacy_gru_state`, was in `models/heads.py`) and the CSV batch
  scorer (`batch.score_from_table`, was in `inference/scoring.py`). Old checkpoints load as before.
- Config templates use neutral relative paths (`runs`, `data/...`). The v2 study's own config is
  `scorer_study/configs/pipeline_128hz_study.toml`.
- `README_pipeline.md` is merged into `README.md` (command reference at the end).
- `data.signal.robust_normalize` lost the unused `scale` / `scale_offset` display options.
- `data.storage.save_windowed` lost the unused `testing` option.
- `motionsensor_utils.parse_sensors` needs a folder (no personal default path).

### Fixed
- `SleepScorer.embed` called the encoder's `forward` instead of `get_features`; for the legacy
  encoders `forward` returns class logits, so their heads got the wrong inputs.
- `robust_normalize` changed the caller's array in place when no low-pass was set.
- `embed` and GRU prediction fail clearly on an empty dataset instead of with an AttributeError.

### Removed (unused anywhere in scorer, scorer_study or the GUI)
- `evaluation/diagnostics.py`, `inference/spectral.py` (the study's spectral baseline is
  `scorer_study.baselines.spectral`).
- `models.heads.TemporalConvClassifier` and the `SupConSleepCNN` alias.
- `preprocessing.ratio_signals_original`, `preprocessing.preprocess_test` and its `__main__` block.
- `storage.save_json` (a stub that raised), `storage.load_pickled_states`,
  `storage.save_windowed_for_testing` and its windowing helpers.
- `onebox_utils.OriginalChans`, `GainCorrectOBX`, `ChannelCountsOBX`, `ExtractDigital`.
- `gui.core.meta.get_int`.

## Before 1.0

The refactor from the original 19 modelling files and the GUI into this package is described in
the module docstrings (each lists what changed from the old code and why) and in the refactor
reports kept with the project.
