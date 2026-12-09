"""Check config/robots.yaml against the files on disk (docs/EXTENSION_SPEC.md WP0, R0-3 / R0-4).

    python tools/robots/check_registry.py [--root REPO] [--registry PATH]

Exit 0 when every check passes, 1 on any mismatch (each one printed as ``ERROR [robot] ...``).

Checks, per robot: required keys / types, no unknown keys, paths repo-relative (no absolute
path, no '..'); model_path exists and its stem is the robot name; the merged profile
(core.config.load_config) points ``profile_model_keys`` at model_path; collision path matches
config/self_collision.yaml ``self_collision.models`` and the JSON's ``robot`` /
``source.model`` / ``source.sha256_lf`` (sha256 of the model file with CRLF -> LF);
``collision: none`` needs a non-empty ``collision_reason`` (R0-4); the eval config exists, its
include chain reaches the profile and its merged config also points ``profile_model_keys`` at
model_path; generator / tests exist; license_dir holds LICENSE and contains model_path;
license_dir null is refused when a LICENSE sits beside the model or the model is in a
subfolder of models/; license_note is non-empty.
Repository-wide: robots.yaml and self_collision.yaml have no duplicate keys; every
self_collision.models entry, models/collision/*.json, MJCF model under models/ (recursive,
``assets`` folders excluded) and tools/eval_video/eval*.yaml is registered; golden membership
equals cpp/tools/golden/gen_golden.py SC_ROBOTS and cpp/tests/golden/data/self_collision.json
"robots"; the only ``sim_only: false`` robot is the hardware model pinned in code
(core/teleop_step.py HARDWARE_ROBOT_MODEL and cpp kHardwareRobotModel, which must agree). Each
pin must be read unambiguously: Python through ``ast`` (exactly one binding, a module-level
string constant), C++ with comments stripped (exactly one definition, in the form
``inline constexpr const char* kHardwareRobotModel = "...";``); anything else is an error.

Tool-only: nothing in core/ reads the registry, and the registry cannot change the hardware pin.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import sys
from pathlib import Path, PureWindowsPath
from typing import Any

import yaml

THIS_ROOT = Path(__file__).resolve().parents[2]
if str(THIS_ROOT) not in sys.path:
    sys.path.insert(0, str(THIS_ROOT))

from core.config import load_config  # noqa: E402

REGISTRY = "config/robots.yaml"
SELF_COLLISION_CFG = "config/self_collision.yaml"
PY_PIN_FILE = "core/teleop_step.py"
CPP_PIN_FILE = "cpp/include/itu/control_pipeline.hpp"
GOLDEN_GEN = "cpp/tools/golden/gen_golden.py"
GOLDEN_DATA = "cpp/tests/golden/data/self_collision.json"
EVAL_DIR = "tools/eval_video"
ASSET_DIR = "assets"  # models/**/assets/ hold meshes; .xml files there are not robot models

REQUIRED: dict[str, tuple[type, ...]] = {
    "profile": (str,),
    "profile_model_keys": (list,),
    "model_path": (str,),
    "collision": (str,),
    "eval_config": (str,),
    "sim_only": (bool,),
    "golden": (bool,),
    "generator": (str, type(None)),
    "tests": (list,),
    "license_dir": (str, type(None)),
    "license_note": (str,),
}
OPTIONAL: dict[str, tuple[type, ...]] = {"collision_reason": (str,), "notes": (str,)}


def _norm(p: str) -> str:
    """Repo-relative path in one spelling ('./models\\x.xml' -> 'models/x.xml')."""
    return os.path.normpath(str(p)).replace("\\", "/")


def _dig(cfg: dict[str, Any], dotted: str) -> Any:
    cur: Any = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


PATH_KEYS = ("profile", "model_path", "collision", "eval_config", "generator", "license_dir")


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that rejects a mapping with the same key twice (yaml.safe_load keeps the last)."""

    def construct_mapping(self, node, deep=False):
        seen: set[Any] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    None, None, f"duplicate key {key!r}", key_node.start_mark)
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def _load_yaml_unique(path: Path) -> Any:
    return yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)


def _bad_path(p: str) -> bool:
    """True for an absolute path (any OS spelling) or one with a '..' component."""
    return (p.startswith(("/", "\\")) or bool(PureWindowsPath(p).drive)
            or ".." in re.split(r"[/\\]", p))


def _sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _include_chain(path: Path, seen: set[Path] | None = None) -> set[Path]:
    """Every file reached through ``include`` from ``path`` (resolved, path itself included)."""
    seen = set() if seen is None else seen
    path = path.resolve()
    if path in seen or not path.is_file():
        return seen
    seen.add(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for inc in (raw.get("include") or []) if isinstance(raw, dict) else []:
        _include_chain(path.parent / str(inc), seen)
    return seen


PY_PIN_NAME = "HARDWARE_ROBOT_MODEL"
CPP_PIN_NAME = "kHardwareRobotModel"
# The declaration form used in cpp/include/itu/control_pipeline.hpp.
CPP_PIN_DECL = re.compile(
    r'\binline\s+constexpr\s+const\s+char\s*\*\s*kHardwareRobotModel\s*=\s*"([^"\\\n]*)"\s*;')
CPP_PIN_ANY_DEF = re.compile(r"\bkHardwareRobotModel\s*(?:=(?!=)|\{)")
_CPP_TOKENS = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*.*?(?:\*/|\Z)',
                         re.DOTALL)


def _strip_cpp_comments(text: str) -> str:
    """Remove // and /* */ comments; string and char literals are kept as they are."""
    return _CPP_TOKENS.sub(lambda m: m.group(0) if m.group(0)[0] in "\"'" else " ", text)


def _py_pin(text: str) -> tuple[str | None, str | None]:
    """(pin, None) when HARDWARE_ROBOT_MODEL is bound exactly once, by a module-level assignment
    of a string constant; (None, reason) otherwise. Every binding anywhere in the module counts
    (reassignment, augmented assignment, unpacking, loop target, ``global`` in a function)."""
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        return None, f"cannot parse: {exc}"
    bindings = [n for n in ast.walk(tree)
                if isinstance(n, ast.Name) and n.id == PY_PIN_NAME and isinstance(n.ctx, ast.Store)]
    if not bindings:
        return None, f"no assignment to {PY_PIN_NAME}"
    if len(bindings) > 1:
        lines = ", ".join(str(n.lineno) for n in bindings)
        return None, f"{PY_PIN_NAME} is assigned {len(bindings)} times (lines {lines}); exactly one is allowed"
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(t is bindings[0] for t in node.targets):
            value = node.value
        elif isinstance(node, ast.AnnAssign) and node.target is bindings[0]:
            value = node.value
        else:
            continue
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            return value.value, None
        return None, f"{PY_PIN_NAME} (line {node.lineno}) is not assigned a string constant"
    return None, (f"{PY_PIN_NAME} (line {bindings[0].lineno}) is not a module-level "
                  f"'{PY_PIN_NAME} = \"...\"' assignment")


def _cpp_pin(text: str) -> tuple[str | None, str | None]:
    """(pin, None) when, outside comments, kHardwareRobotModel is defined exactly once and in the
    form ``inline constexpr const char* kHardwareRobotModel = "...";``; (None, reason) otherwise."""
    code = _strip_cpp_comments(text)
    defs = CPP_PIN_ANY_DEF.findall(code)
    decls = CPP_PIN_DECL.findall(code)
    if not defs:
        return None, f"no definition of {CPP_PIN_NAME} outside comments"
    if len(defs) > 1:
        return None, f"{CPP_PIN_NAME} is assigned {len(defs)} times outside comments; exactly one is allowed"
    if len(decls) != 1:
        return None, (f"{CPP_PIN_NAME} is not defined as "
                      f"'inline constexpr const char* {CPP_PIN_NAME} = \"...\";'")
    return decls[0], None


def _golden_gen_robots(path: Path) -> tuple[str, ...] | None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "SC_ROBOTS"):
            value = ast.literal_eval(node.value)
            if not isinstance(value, (tuple, list)) or not all(isinstance(v, str) for v in value):
                raise ValueError(f"SC_ROBOTS must be a tuple/list of strings, got {value!r}")
            return tuple(value)
    return None


def _check_entry(root: Path, name: str, e: Any, sc_models: dict[str, Any], err) -> None:
    if not isinstance(e, dict):
        err(name, f"entry must be a mapping, got {type(e).__name__}")
        return
    for key, types in REQUIRED.items():
        if key not in e:
            err(name, f"missing required key '{key}'")
        elif not isinstance(e[key], types):
            err(name, f"'{key}' has type {type(e[key]).__name__}, expected "
                      + " or ".join("null" if t is type(None) else t.__name__ for t in types))
    for key in e:
        if key not in REQUIRED and key not in OPTIONAL:
            err(name, f"unknown key '{key}'")
    for key, types in OPTIONAL.items():
        if key in e and not isinstance(e[key], types):
            err(name, f"'{key}' must be a string")
    if any(k not in e or not isinstance(e[k], REQUIRED[k]) for k in REQUIRED):
        return  # the checks below need well-typed values
    bad = [(k, e[k]) for k in PATH_KEYS if isinstance(e[k], str) and _bad_path(e[k])]
    bad += [("tests", t) for t in e["tests"] if isinstance(t, str) and _bad_path(t)]
    for key, p in bad:
        err(name, f"{key} {p} must be a repo-relative path (not absolute, no '..')")
    if bad:
        return  # never resolve a path outside the repository

    model_rel = _norm(e["model_path"])
    model = root / model_rel
    if not model.is_file():
        err(name, f"model_path {model_rel} does not exist")
    if Path(model_rel).stem != name:
        err(name, f"model_path stem '{Path(model_rel).stem}' is not the robot name")

    # Profile: exists, loads, and points the listed keys at model_path.
    profile = root / _norm(e["profile"])
    if not profile.is_file():
        err(name, f"profile {e['profile']} does not exist")
    else:
        try:
            cfg = load_config(profile)
        except Exception as exc:  # report any loader failure as a registry mismatch
            err(name, f"profile {e['profile']} does not load: {exc}")
            cfg = None
        if cfg is not None:
            if not e["profile_model_keys"]:
                err(name, "profile_model_keys is empty")
            for key in e["profile_model_keys"]:
                val = _dig(cfg, str(key))
                if val is None:
                    err(name, f"profile {e['profile']} has no key {key}")
                elif _norm(val) != model_rel:
                    err(name, f"profile {e['profile']} {key} = {val}, registry model_path = {model_rel}")

    # Collision model (R0-3) or explicit none with a reason (R0-4).
    coll = e["collision"]
    reason = e.get("collision_reason")
    if coll == "none":
        if not (isinstance(reason, str) and reason.strip()):
            err(name, "collision is 'none' but collision_reason is missing or empty")
        if name in sc_models:
            err(name, f"collision is 'none' but {SELF_COLLISION_CFG} self_collision.models "
                      f"has {name}: {sc_models[name]}")
    else:
        coll_rel = _norm(coll)
        if reason is not None:
            err(name, "collision_reason is only allowed with collision: none")
        if name not in sc_models:
            err(name, f"{SELF_COLLISION_CFG} self_collision.models has no entry for {name}")
        elif _norm(sc_models[name]) != coll_rel:
            err(name, f"{SELF_COLLISION_CFG} self_collision.models.{name} = {sc_models[name]}, "
                      f"registry collision = {coll_rel}")
        cpath = root / coll_rel
        if not cpath.is_file():
            err(name, f"collision model {coll_rel} does not exist")
        else:
            try:
                data = json.loads(cpath.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                err(name, f"collision model {coll_rel} is not readable JSON: {exc}")
                data = None
            if isinstance(data, dict):
                if data.get("robot") != name:
                    err(name, f"collision model {coll_rel} field robot = {data.get('robot')!r}")
                src = data.get("source")
                if not isinstance(src, dict):
                    err(name, f"collision model {coll_rel} field source is not an object "
                              f"(got {type(src).__name__})")
                elif _norm(str(src.get("model"))) != model_rel:
                    err(name, f"collision model {coll_rel} source.model = {src.get('model')!r}, "
                              f"registry model_path = {model_rel}")
                elif not isinstance(src.get("sha256_lf"), str):
                    err(name, f"collision model {coll_rel} records no source.sha256_lf")
                elif model.is_file() and src.get("sha256_lf") != _sha256_lf(model):
                    err(name, f"collision model {coll_rel} source.sha256_lf does not match "
                              f"{model_rel} (model changed since export)")
            elif data is not None:
                err(name, f"collision model {coll_rel} is not a JSON object")

    # Eval config: exists, includes the profile (directly or through other includes), and its
    # merged result still points profile_model_keys at model_path (no override to another model).
    ev = root / _norm(e["eval_config"])
    if not ev.is_file():
        err(name, f"eval_config {e['eval_config']} does not exist")
    else:
        try:
            chain = _include_chain(ev)
            ev_cfg = load_config(ev)
        except Exception as exc:  # report any loader failure as a registry mismatch
            err(name, f"eval_config {e['eval_config']} does not load: {exc}")
        else:
            if profile.is_file() and profile.resolve() not in chain:
                err(name, f"eval_config {e['eval_config']} does not include profile {e['profile']}")
            for key in e["profile_model_keys"]:
                val = _dig(ev_cfg, str(key))
                if val is None:
                    err(name, f"eval_config {e['eval_config']} has no key {key}")
                elif _norm(val) != model_rel:
                    err(name, f"eval_config {e['eval_config']} {key} = {val}, "
                              f"registry model_path = {model_rel}")

    if e["generator"] is not None and not (root / _norm(e["generator"])).is_file():
        err(name, f"generator {e['generator']} does not exist")
    for t in e["tests"]:
        if not isinstance(t, str) or not (root / _norm(t)).is_file():
            err(name, f"test file {t} does not exist")

    if not e["license_note"].strip():
        err(name, "license_note is empty")
    if e["license_dir"] is not None:
        ldir_rel = _norm(e["license_dir"])
        if not (root / ldir_rel / "LICENSE").is_file():
            err(name, f"license_dir {ldir_rel} has no LICENSE file")
        if not model_rel.startswith(ldir_rel + "/"):
            err(name, f"model_path {model_rel} is not inside license_dir {ldir_rel}")
    else:
        # null means project-original; a LICENSE beside the model or a vendor subfolder of
        # models/ says the model is third-party and its licence must be recorded.
        model_dir = Path(model_rel).parent.as_posix()
        if (root / model_dir / "LICENSE").is_file():
            err(name, f"license_dir is null but {model_dir}/LICENSE exists (third-party model)")
        if len(Path(model_rel).parts) > 2 and Path(model_rel).parts[0] == "models":
            err(name, f"license_dir is null but model_path {model_rel} is in a subdirectory of models/")


def check(root: Path, registry: Path | None = None) -> list[str]:
    """All mismatches between the registry and the repository at ``root`` (empty = OK)."""
    root = Path(root)
    registry = root / REGISTRY if registry is None else Path(registry)
    errors: list[str] = []

    def err(robot: str, msg: str) -> None:
        errors.append(f"[{robot}] {msg}")

    try:
        reg = _load_yaml_unique(registry)
    except (OSError, yaml.YAMLError) as exc:
        return [f"[registry] cannot read {registry}: {exc}"]
    robots = reg.get("robots") if isinstance(reg, dict) else None
    if not isinstance(robots, dict) or not robots:
        return [f"[registry] {registry} has no non-empty 'robots' mapping"]

    sc_models: dict[str, Any] = {}
    try:
        sc_cfg = _load_yaml_unique(root / SELF_COLLISION_CFG)
    except (OSError, yaml.YAMLError) as exc:
        err("repo", f"cannot read {SELF_COLLISION_CFG}: {exc}")
    else:
        models_cfg = _dig(sc_cfg, "self_collision.models") if isinstance(sc_cfg, dict) else None
        if not isinstance(models_cfg, dict):
            err("repo", f"{SELF_COLLISION_CFG} has no self_collision.models mapping "
                        f"(got {type(models_cfg).__name__}); every collision check below is against nothing")
        else:
            sc_models = {str(k): v for k, v in models_cfg.items()}

    for name, entry in robots.items():
        _check_entry(root, str(name), entry, sc_models, err)

    # Reverse direction: nothing on disk / in config is left unregistered.
    for name in sc_models:
        if name not in robots:
            err(name, f"in {SELF_COLLISION_CFG} self_collision.models but not in the registry")
    reg_collision = {_norm(e["collision"]) for e in robots.values()
                     if isinstance(e, dict) and isinstance(e.get("collision"), str)}
    for f in sorted((root / "models" / "collision").glob("*.json")):
        rel = f.relative_to(root).as_posix()
        if rel not in reg_collision:
            err("repo", f"{rel} is not any robot's collision model")
    reg_models = {_norm(e["model_path"]) for e in robots.values()
                  if isinstance(e, dict) and isinstance(e.get("model_path"), str)}
    for f in sorted((root / "models").rglob("*.xml")):
        rel = f.relative_to(root).as_posix()
        if ASSET_DIR in f.relative_to(root / "models").parts[:-1]:
            continue  # mesh / texture folders, not robot models
        if rel not in reg_models:
            err("repo", f"MJCF model {rel} is not registered")
    reg_evals = {_norm(e["eval_config"]) for e in robots.values()
                 if isinstance(e, dict) and isinstance(e.get("eval_config"), str)}
    for f in sorted((root / EVAL_DIR).glob("eval*.yaml")):
        rel = f.relative_to(root).as_posix()
        if rel not in reg_evals:
            err("repo", f"eval config {rel} is not registered")

    # Golden membership.
    reg_golden = {n for n, e in robots.items() if isinstance(e, dict) and e.get("golden") is True}
    try:
        gen = _golden_gen_robots(root / GOLDEN_GEN)
    except (OSError, SyntaxError, ValueError) as exc:
        err("repo", f"cannot read SC_ROBOTS from {GOLDEN_GEN}: {exc}")
    else:
        if gen is None:
            err("repo", f"{GOLDEN_GEN} defines no SC_ROBOTS")
        elif set(gen) != reg_golden:
            err("repo", f"{GOLDEN_GEN} SC_ROBOTS {sorted(gen)} != registry golden {sorted(reg_golden)}")
    try:
        gdata = json.loads((root / GOLDEN_DATA).read_text(encoding="utf-8"))
        gkeys = set((gdata.get("robots") or {}).keys())
    except (OSError, ValueError, AttributeError) as exc:
        err("repo", f"cannot read robots from {GOLDEN_DATA}: {exc}")
    else:
        if gkeys != reg_golden:
            err("repo", f"{GOLDEN_DATA} robots {sorted(gkeys)} != registry golden {sorted(reg_golden)}")

    # Hardware pin: code is the truth; the registry may only record it.
    # Both pins must be read unambiguously; any doubt is an error (no comparison on a guess).
    pins: list[str] = []
    for rel, reader in ((PY_PIN_FILE, _py_pin), (CPP_PIN_FILE, _cpp_pin)):
        try:
            pin, why = reader((root / rel).read_text(encoding="utf-8"))
        except OSError as exc:
            err("repo", f"cannot read hardware pin from {rel}: {exc}")
            continue
        if pin is None:
            err("repo", f"hardware pin not read from {rel}: {why}")
        else:
            pins.append(pin)
    if len(pins) == 2 and pins[0] != pins[1]:
        err("repo", f"hardware pins disagree: {PY_PIN_FILE} / {CPP_PIN_FILE} = {pins}")
    hw = {n for n, e in robots.items() if isinstance(e, dict) and e.get("sim_only") is False}
    if len(pins) == 2 and pins[0] == pins[1]:
        pin = pins[0]
        for n in sorted(hw - {pin}):
            err(n, f"sim_only is false, but hardware is pinned in code to '{pin}' "
                   "(the registry cannot make a robot hardware-capable)")
        if pin not in robots:
            err(pin, "hardware-pinned robot is not in the registry")
        elif pin not in hw:
            err(pin, "hardware-pinned robot must be recorded with sim_only: false")
        elif robots[pin].get("collision") == "none":
            err(pin, "hardware-pinned robot must have a collision model")
    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=THIS_ROOT, help="repository root (default: this repo)")
    ap.add_argument("--registry", type=Path, default=None, help=f"registry file (default: ROOT/{REGISTRY})")
    args = ap.parse_args(argv)
    errors = check(args.root, args.registry)
    for line in errors:
        print(f"ERROR {line}")
    if errors:
        print(f"FAILED: {len(errors)} registry mismatch(es)")
        return 1
    reg = yaml.safe_load(((args.registry or args.root / REGISTRY)).read_text(encoding="utf-8"))
    print(f"OK: {len(reg['robots'])} robots consistent ({', '.join(reg['robots'])})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
