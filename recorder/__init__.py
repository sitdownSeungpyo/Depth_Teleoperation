"""Demonstration recorder (docs/EXTENSION_SPEC.md WP1): live raw episode store.

* :mod:`recorder.episode` -- episode boundaries from the safety state (pure).
* :mod:`recorder.raw_store` -- the recorder: lock-free bounded hand-off on the
  control path, all encoding and disk I/O on a writer thread.
* :mod:`recorder.session` -- main-loop integration (app/main.py ``--record``).

The offline LeRobot exporter is ``tools/dataset/export_lerobot.py`` (separate
environment; it reads the raw files only and imports nothing from here).
Recordings contain the operator's camera image: they stay on this machine
(default root ``recordings/``, gitignored); nothing here uploads anything.
"""
