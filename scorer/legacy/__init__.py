"""Support for files made by the pre-1.0 code.

Nothing in the current pipeline, GUI or scoring API depends on this package, except to read old
files. It holds:

- ``cnns``: the earlier multi-channel 250 Hz encoders (``SleepCNN``, ``EphysSleepCNN``,
  ``DualStreamSleepCNN``), so checkpoints that name them still load.
- ``checkpoints``: how old raw state dicts, old GRU and MLP heads and bare random-forest pickles
  are recognised, and which settings are assumed for them.
- ``batch``: the old CSV-driven batch scoring (``score_from_table``), which relies on the old
  project-folder naming.

New code should not import from here.
"""
