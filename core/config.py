"""Config loader with file includes — keeps settings split by purpose.

``config/ubp.yaml`` is a thin orchestrator that lists ``include:`` (paths
relative to itself); each included file holds one purpose (tracker, retarget,
robot, filter, joint_limit, publisher, safety, runtime). They are deep-merged in
listed order, then the including file's own top-level keys are merged on top so
the main file can still override any value.

Merge rule: nested dicts merge recursively; scalars and lists replace. So
``joint_limit.yaml`` can add ``robot.joint_limits`` and ``filter.mechanical_limits``
into the ``robot``/``filter`` sections defined in their own files.

Includes may themselves include (resolved recursively). A plain config file with
no ``include:`` key loads exactly as before — backward compatible.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _load_merged(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        return raw
    includes = raw.pop("include", None) or []
    merged: dict[str, Any] = {}
    for inc in includes:
        merged = _deep_merge(merged, _load_merged(path.parent / inc))
    return _deep_merge(merged, raw)


def _canonical(joint: str) -> str:
    return joint[:-6] if joint.endswith("_joint") else joint


def apply_joint_limit_policy(cfg: dict[str, Any]) -> dict[str, Any]:
    """One source of truth for joint limits (config/joint_limit.yaml).

    ``filter.mechanical_limits`` x ``filter.joint_limits_factor``, intersected
    with ``filter.mechanical_limits`` (build_filter), are the soft limits the
    output filter clamps every command to. When the config has a
    ``robot`` section, the numerical IK's ``robot.joint_limits`` become those
    same soft limits, intersected with any IK-only tightening already listed
    there (e.g. shoulder_yaw ±1.57) — so the IK never returns an angle the
    filter would clamp (before: IK elbow 0..2.79 vs filter 0..2.51). Keys are
    canonical joint names. An empty intersection raises ValueError. Applied by
    :func:`load_config` to the fully merged config (mirrored by C++ load_config).
    """
    robot = cfg.get("robot")
    filt = cfg.get("filter")
    if not isinstance(robot, dict) or not isinstance(filt, dict):
        return cfg
    mech = filt.get("mechanical_limits") or {}
    if not mech:
        return cfg
    f = filt.get("joint_limits_factor")
    factor = 1.0 if f is None else float(f)
    # Same rule as build_filter (hw-safety re-review #9 F1): a NaN factor wrote
    # NaN IK limits, a factor > 1 IK limits past the mechanical range.
    if not (math.isfinite(factor) and 0.0 < factor <= 1.0):
        raise ValueError(f"filter.joint_limits_factor must be finite and in (0, 1], got {factor!r}")

    def _pair(where: str, joint: Any, v: Any) -> tuple[float, float]:
        if not isinstance(v, (list, tuple)) or len(v) != 2:
            raise ValueError(f"{where}.{joint} must be [lo, hi], got {v!r}")
        lo, hi = float(v[0]), float(v[1])
        if lo > hi:
            raise ValueError(f"{where}.{joint}: lo > hi ({lo} > {hi})")
        # Non-finite bounds are no limit at all (hw-safety re-review #8 F2);
        # NaN also fails every comparison above.
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise ValueError(f"{where}.{joint} must be finite, got [{lo!r}, {hi!r}]")
        return lo, hi

    ik = {_canonical(str(k)): _pair("robot.joint_limits", k, v)
          for k, v in (robot.get("joint_limits") or {}).items()}
    out: dict[str, list[float]] = {k: [lo, hi] for k, (lo, hi) in ik.items()}
    for joint, v in mech.items():
        lo, hi = _pair("filter.mechanical_limits", joint, v)
        # Soft limit = mechanical x factor intersected with the mechanical range
        # (same as build_filter): never wider than the configured mechanical range.
        soft = (max(lo * factor, lo), min(hi * factor, hi))
        if not soft[0] < soft[1]:
            raise ValueError(
                f"filter.mechanical_limits.{joint} x joint_limits_factor {factor!r} leaves "
                f"an empty soft range [{soft[0]!r}, {soft[1]!r}]"
            )
        if joint in ik:
            soft = (max(ik[joint][0], soft[0]), min(ik[joint][1], soft[1]))
        if soft[0] > soft[1]:
            raise ValueError(f"joint limits for {joint!r}: IK and filter ranges do not overlap")
        out[str(joint)] = [soft[0], soft[1]]
    robot["joint_limits"] = out
    return cfg


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config, resolving and deep-merging any ``include:`` files,
    then applying :func:`apply_joint_limit_policy`."""
    cfg = _load_merged(Path(path))
    return apply_joint_limit_policy(cfg) if isinstance(cfg, dict) else cfg
