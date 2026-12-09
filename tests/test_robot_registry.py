"""Robot registry (config/robots.yaml) and its checker (tools/robots/check_registry.py), WP0.

The checker must pass on this repository and fail, with a message naming the problem, on
copies where one fact was broken (file removed, field changed, registry edited). Copies hold
only the files the checker reads (model meshes under models/*/assets are not copied).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from tools.robots.check_registry import check

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "tools" / "robots" / "check_registry.py"
ROBOTS = ("ubp", "upperbody_sim", "g1_upperbody", "apollo_upperbody", "booster_t1_upperbody",
          "talos_upperbody", "talos_upperbody_gripper")
SINGLE_FILES = (
    "core/teleop_step.py",
    "cpp/include/itu/control_pipeline.hpp",
    "cpp/tools/golden/gen_golden.py",
    "cpp/tests/golden/data/self_collision.json",
)


def _copy_repo(dst: Path) -> Path:
    shutil.copytree(ROOT / "config", dst / "config", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "models", dst / "models", ignore=shutil.ignore_patterns("assets", "__pycache__"))
    (dst / "tools" / "eval_video").mkdir(parents=True)
    for f in (ROOT / "tools" / "eval_video").glob("eval*.yaml"):
        shutil.copy2(f, dst / "tools" / "eval_video" / f.name)
    (dst / "tools" / "models").mkdir(parents=True)
    for f in (ROOT / "tools" / "models").glob("make_*.py"):
        shutil.copy2(f, dst / "tools" / "models" / f.name)
    (dst / "tests").mkdir()
    for f in ROOT.glob("tests/test_*_profile.py"):
        shutil.copy2(f, dst / "tests" / f.name)
    for rel in SINGLE_FILES:
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst / rel)
    return dst


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    return _copy_repo(tmp_path / "repo")


def _edit_registry(root: Path, fn: Callable[[dict], None]) -> None:
    path = root / "config" / "robots.yaml"
    reg = yaml.safe_load(path.read_text(encoding="utf-8"))
    fn(reg["robots"])
    path.write_text(yaml.safe_dump(reg, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _edit_json(path: Path, fn: Callable[[dict], None]) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    fn(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def _assert_fails(root: Path, *fragments: str) -> list[str]:
    errors = check(root)
    assert errors, "checker passed a broken repository"
    text = "\n".join(errors)
    for frag in fragments:
        assert frag in text, f"expected {frag!r} in:\n{text}"
    return errors


# ---------------------------------------------------------------------------
# The real repository
# ---------------------------------------------------------------------------

def test_registry_lists_the_current_robots():
    reg = yaml.safe_load((ROOT / "config" / "robots.yaml").read_text(encoding="utf-8"))
    assert tuple(reg["robots"]) == ROBOTS


def test_real_repo_passes():
    assert check(ROOT) == []


def test_cli_exit_zero_on_real_repo_from_other_cwd(tmp_path: Path):
    r = subprocess.run([sys.executable, str(CHECKER)], cwd=tmp_path, capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.startswith(f"OK: {len(ROBOTS)} robots consistent")


def test_only_the_code_pinned_model_is_not_sim_only():
    reg = yaml.safe_load((ROOT / "config" / "robots.yaml").read_text(encoding="utf-8"))
    assert [n for n, e in reg["robots"].items() if e["sim_only"] is False] == ["ubp"]
    assert reg["robots"]["talos_upperbody"]["collision"] == "none"
    assert reg["robots"]["talos_upperbody"]["collision_reason"].strip()


def test_unmodified_copy_passes(repo: Path):
    assert check(repo) == []


# ---------------------------------------------------------------------------
# Broken copies: files on disk
# ---------------------------------------------------------------------------

def test_missing_model_file_fails(repo: Path):
    (repo / "models" / "g1" / "g1_upperbody.xml").unlink()
    _assert_fails(repo, "[g1_upperbody] model_path models/g1/g1_upperbody.xml does not exist")


def test_missing_collision_model_fails(repo: Path):
    (repo / "models" / "collision" / "apollo_upperbody.json").unlink()
    _assert_fails(repo, "[apollo_upperbody] collision model models/collision/apollo_upperbody.json does not exist")


def test_missing_eval_config_fails(repo: Path):
    (repo / "tools" / "eval_video" / "eval_talos.yaml").unlink()
    _assert_fails(repo, "[talos_upperbody] eval_config tools/eval_video/eval_talos.yaml does not exist")


def test_eval_config_not_including_profile_fails(repo: Path):
    p = repo / "tools" / "eval_video" / "eval_g1.yaml"
    p.write_text(p.read_text(encoding="utf-8").replace("../../config/g1.yaml", "../../config/apollo.yaml"),
                 encoding="utf-8")
    _assert_fails(repo, "[g1_upperbody] eval_config tools/eval_video/eval_g1.yaml does not include profile")


def test_missing_license_fails(repo: Path):
    (repo / "models" / "booster_t1" / "LICENSE").unlink()
    _assert_fails(repo, "[booster_t1_upperbody] license_dir models/booster_t1 has no LICENSE file")


def test_missing_generator_and_test_file_fail(repo: Path):
    (repo / "tools" / "models" / "make_talos_upperbody.py").unlink()
    (repo / "tests" / "test_talos_profile.py").unlink()
    _assert_fails(repo, "generator tools/models/make_talos_upperbody.py does not exist",
                  "test file tests/test_talos_profile.py does not exist")


def test_model_changed_since_collision_export_fails(repo: Path):
    p = repo / "models" / "upperbody_sim.xml"
    p.write_bytes(p.read_bytes() + b"\n<!-- edited -->\n")
    _assert_fails(repo, "[upperbody_sim] collision model models/collision/upperbody_sim.json "
                        "source.sha256_lf does not match")


def test_collision_json_wrong_robot_field_fails(repo: Path):
    _edit_json(repo / "models" / "collision" / "g1_upperbody.json", lambda d: d.update(robot="ubp"))
    _assert_fails(repo, "[g1_upperbody] collision model models/collision/g1_upperbody.json field robot = 'ubp'")


def test_self_collision_models_entry_removed_fails(repo: Path):
    p = repo / "config" / "self_collision.yaml"
    lines = p.read_text(encoding="utf-8").splitlines(keepends=True)
    kept = [ln for ln in lines if not ln.lstrip().startswith("booster_t1_upperbody:")]
    assert len(kept) == len(lines) - 1
    p.write_text("".join(kept), encoding="utf-8")
    _assert_fails(repo, "[booster_t1_upperbody] config/self_collision.yaml self_collision.models "
                        "has no entry for booster_t1_upperbody")


def test_self_collision_model_for_none_robot_fails(repo: Path):
    p = repo / "config" / "self_collision.yaml"
    text = p.read_text(encoding="utf-8")
    anchor = "    ubp: models/collision/ubp.json\n"
    assert anchor in text
    p.write_text(text.replace(anchor, anchor + "    talos_upperbody: models/collision/ubp.json\n"),
                 encoding="utf-8")
    _assert_fails(repo, "[talos_upperbody] collision is 'none' but config/self_collision.yaml")


def test_unregistered_collision_model_file_fails(repo: Path):
    shutil.copy2(repo / "models" / "collision" / "ubp.json", repo / "models" / "collision" / "extra.json")
    _assert_fails(repo, "[repo] models/collision/extra.json is not any robot's collision model")


def test_unregistered_model_and_eval_config_fail(repo: Path):
    shutil.copy2(repo / "models" / "upperbody_sim.xml", repo / "models" / "new_robot.xml")
    shutil.copy2(repo / "tools" / "eval_video" / "eval_g1.yaml", repo / "tools" / "eval_video" / "eval_new.yaml")
    _assert_fails(repo, "[repo] MJCF model models/new_robot.xml is not registered",
                  "[repo] eval config tools/eval_video/eval_new.yaml is not registered")


def test_golden_data_missing_a_robot_fails(repo: Path):
    _edit_json(repo / "cpp" / "tests" / "golden" / "data" / "self_collision.json",
               lambda d: d["robots"].pop("apollo_upperbody"))
    _assert_fails(repo, "[repo] cpp/tests/golden/data/self_collision.json robots")


def test_hardware_pins_disagree_fails(repo: Path):
    p = repo / "cpp" / "include" / "itu" / "control_pipeline.hpp"
    text = p.read_text(encoding="utf-8")
    assert 'kHardwareRobotModel = "ubp"' in text
    p.write_text(text.replace('kHardwareRobotModel = "ubp"', 'kHardwareRobotModel = "g1_upperbody"'),
                 encoding="utf-8")
    _assert_fails(repo, "[repo] hardware pins disagree")


# ---------------------------------------------------------------------------
# Broken copies: registry edits
# ---------------------------------------------------------------------------

def _set(robot: str, key: str, value) -> Callable[[dict], None]:
    return lambda robots: robots[robot].__setitem__(key, value)


REGISTRY_CASES = [
    pytest.param(_set("talos_upperbody", "collision_reason", "  "),
                 "[talos_upperbody] collision is 'none' but collision_reason is missing or empty",
                 id="none-empty-reason"),
    pytest.param(lambda r: r["talos_upperbody"].pop("collision_reason"),
                 "[talos_upperbody] collision is 'none' but collision_reason is missing or empty",
                 id="none-no-reason"),
    pytest.param(_set("g1_upperbody", "collision_reason", "x"),
                 "[g1_upperbody] collision_reason is only allowed with collision: none",
                 id="reason-with-model"),
    pytest.param(_set("g1_upperbody", "sim_only", False),
                 "[g1_upperbody] sim_only is false, but hardware is pinned in code to 'ubp'",
                 id="registry-cannot-grant-hardware"),
    pytest.param(_set("ubp", "sim_only", True),
                 "[ubp] hardware-pinned robot must be recorded with sim_only: false",
                 id="pinned-robot-sim-only"),
    pytest.param(lambda r: r.pop("ubp"),
                 "[ubp] in config/self_collision.yaml self_collision.models but not in the registry",
                 id="robot-removed"),
    pytest.param(_set("talos_upperbody", "golden", True),
                 "[repo] cpp/tools/golden/gen_golden.py SC_ROBOTS",
                 id="golden-flag-wrong"),
    pytest.param(_set("g1_upperbody", "profile", "config/apollo.yaml"),
                 "[g1_upperbody] profile config/apollo.yaml robot.model_path = ./models/apollo/apollo_upperbody.xml",
                 id="profile-wrong"),
    pytest.param(_set("apollo_upperbody", "collision", "models/collision/g1_upperbody.json"),
                 "[apollo_upperbody] config/self_collision.yaml self_collision.models.apollo_upperbody",
                 id="collision-path-wrong"),
    pytest.param(_set("apollo_upperbody", "license_dir", "models/g1"),
                 "[apollo_upperbody] model_path models/apollo/apollo_upperbody.xml is not inside license_dir models/g1",
                 id="license-dir-wrong"),
    pytest.param(_set("upperbody_sim", "license_note", ""),
                 "[upperbody_sim] license_note is empty", id="license-note-empty"),
    pytest.param(lambda r: r["g1_upperbody"].pop("eval_config"),
                 "[g1_upperbody] missing required key 'eval_config'", id="missing-key"),
    pytest.param(_set("g1_upperbody", "hardware", True),
                 "[g1_upperbody] unknown key 'hardware'", id="unknown-key"),
    pytest.param(_set("g1_upperbody", "sim_only", "yes"),
                 "[g1_upperbody] 'sim_only' has type str, expected bool", id="wrong-type"),
    pytest.param(_set("booster_t1_upperbody", "profile_model_keys", ["robot.no_such_key"]),
                 "[booster_t1_upperbody] profile config/booster_t1.yaml has no key robot.no_such_key",
                 id="profile-key-missing"),
    pytest.param(_set("g1_upperbody", "license_dir", None),
                 "[g1_upperbody] license_dir is null but models/g1/LICENSE exists (third-party model)",
                 id="license-dir-null-with-license"),
    pytest.param(_set("g1_upperbody", "model_path", "models/../models/g1/g1_upperbody.xml"),
                 "[g1_upperbody] model_path models/../models/g1/g1_upperbody.xml must be a repo-relative "
                 "path (not absolute, no '..')", id="path-dotdot"),
    pytest.param(_set("g1_upperbody", "eval_config", "C:/repo/tools/eval_video/eval_g1.yaml"),
                 "[g1_upperbody] eval_config C:/repo/tools/eval_video/eval_g1.yaml must be a repo-relative path",
                 id="path-absolute-drive"),
    pytest.param(_set("g1_upperbody", "profile", "/config/g1.yaml"),
                 "[g1_upperbody] profile /config/g1.yaml must be a repo-relative path", id="path-absolute-root"),
    pytest.param(_set("g1_upperbody", "tests", ["tests\\..\\..\\outside.py"]),
                 "[g1_upperbody] tests tests\\..\\..\\outside.py must be a repo-relative path",
                 id="path-dotdot-test-file"),
]


@pytest.mark.parametrize(("edit", "fragment"), REGISTRY_CASES)
def test_registry_edit_fails(repo: Path, edit: Callable[[dict], None], fragment: str):
    _edit_registry(repo, edit)
    _assert_fails(repo, fragment)


def test_cli_exit_one_on_broken_copy(repo: Path):
    (repo / "models" / "talos" / "talos_upperbody.xml").unlink()
    r = subprocess.run([sys.executable, str(CHECKER), "--root", str(repo)], capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "ERROR [talos_upperbody] model_path models/talos/talos_upperbody.xml does not exist" in r.stdout
    assert "FAILED:" in r.stdout


def test_unreadable_registry_fails(repo: Path):
    (repo / "config" / "robots.yaml").write_text("robots: [unclosed\n", encoding="utf-8")
    errors = check(repo)
    assert len(errors) == 1 and errors[0].startswith("[registry] cannot read")


def test_duplicate_robot_key_in_registry_fails(repo: Path):
    p = repo / "config" / "robots.yaml"
    text = p.read_text(encoding="utf-8")
    assert "\n  talos_upperbody:\n" in text
    p.write_text(text.replace("\n  talos_upperbody:\n", "\n  g1_upperbody:\n"), encoding="utf-8")
    errors = check(repo)
    assert len(errors) == 1 and errors[0].startswith("[registry] cannot read"), errors
    assert "duplicate key 'g1_upperbody'" in errors[0]


def test_duplicate_key_in_self_collision_models_fails(repo: Path):
    p = repo / "config" / "self_collision.yaml"
    text = p.read_text(encoding="utf-8")
    anchor = "    ubp: models/collision/ubp.json\n"
    assert anchor in text
    p.write_text(text.replace(anchor, anchor + "    ubp: models/collision/g1_upperbody.json\n"), encoding="utf-8")
    _assert_fails(repo, "[repo] cannot read config/self_collision.yaml", "duplicate key 'ubp'")


# ---------------------------------------------------------------------------
# Hardware pin parsing (code is the truth; it must be read without doubt)
# ---------------------------------------------------------------------------

PY_PIN = 'HARDWARE_ROBOT_MODEL = "ubp"'
CPP_PIN = 'inline constexpr const char* kHardwareRobotModel = "ubp";'


def _edit_text(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1, f"{old!r} not exactly once in {path}"
    path.write_text(text.replace(old, new), encoding="utf-8")


def _py_pin_file(root: Path) -> Path:
    return root / "core" / "teleop_step.py"


def _cpp_pin_file(root: Path) -> Path:
    return root / "cpp" / "include" / "itu" / "control_pipeline.hpp"


def test_cpp_pin_line_comment_decoy_fails(repo: Path):
    # The real definition changed; a comment still shows the old value.
    _edit_text(_cpp_pin_file(repo), CPP_PIN,
               '// was: kHardwareRobotModel = "ubp";\n'
               'inline constexpr const char* kHardwareRobotModel = "g1_upperbody";')
    _assert_fails(repo, "[repo] hardware pins disagree: core/teleop_step.py / "
                        "cpp/include/itu/control_pipeline.hpp = ['ubp', 'g1_upperbody']")


def test_cpp_pin_block_comment_decoy_fails(repo: Path):
    _edit_text(_cpp_pin_file(repo), CPP_PIN,
               '/* inline constexpr const char* kHardwareRobotModel = "ubp"; */\n'
               'inline constexpr const char* kHardwareRobotModel = "g1_upperbody";')
    _assert_fails(repo, "[repo] hardware pins disagree")


def test_cpp_pin_only_in_comment_fails(repo: Path):
    _edit_text(_cpp_pin_file(repo), CPP_PIN, "// " + CPP_PIN)
    _assert_fails(repo, "[repo] hardware pin not read from cpp/include/itu/control_pipeline.hpp: "
                        "no definition of kHardwareRobotModel outside comments")


def test_cpp_pin_second_definition_fails(repo: Path):
    _edit_text(_cpp_pin_file(repo), CPP_PIN,
               CPP_PIN + '\nconstexpr const char* kHardwareRobotModel = "g1_upperbody";')
    _assert_fails(repo, "[repo] hardware pin not read from cpp/include/itu/control_pipeline.hpp: "
                        "kHardwareRobotModel is assigned 2 times outside comments")


@pytest.mark.parametrize("decl", [
    "inline constexpr const char* kHardwareRobotModel = kUbpModelName;",
    'constexpr auto kHardwareRobotModel = "ubp";',
], ids=["value-not-literal", "other-declaration-form"])
def test_cpp_pin_not_parseable_fails(repo: Path, decl: str):
    _edit_text(_cpp_pin_file(repo), CPP_PIN, decl)
    _assert_fails(repo, "[repo] hardware pin not read from cpp/include/itu/control_pipeline.hpp: "
                        "kHardwareRobotModel is not defined as "
                        "'inline constexpr const char* kHardwareRobotModel = \"...\";'")


def test_python_pin_changed_fails(repo: Path):
    _edit_text(_py_pin_file(repo), PY_PIN, 'HARDWARE_ROBOT_MODEL = "g1_upperbody"')
    _assert_fails(repo, "[repo] hardware pins disagree: core/teleop_step.py / "
                        "cpp/include/itu/control_pipeline.hpp = ['g1_upperbody', 'ubp']")


@pytest.mark.parametrize("extra", [
    'HARDWARE_ROBOT_MODEL = "g1_upperbody"',
    'HARDWARE_ROBOT_MODEL += "_v2"',
    'if True:\n    HARDWARE_ROBOT_MODEL = "g1_upperbody"',
    'def _f():\n    global HARDWARE_ROBOT_MODEL\n    HARDWARE_ROBOT_MODEL = "g1_upperbody"',
], ids=["reassigned", "augmented", "conditional", "global-in-function"])
def test_python_pin_second_assignment_fails(repo: Path, extra: str):
    p = _py_pin_file(repo)
    p.write_text(p.read_text(encoding="utf-8") + "\n" + extra + "\n", encoding="utf-8")
    _assert_fails(repo, "[repo] hardware pin not read from core/teleop_step.py: "
                        "HARDWARE_ROBOT_MODEL is assigned 2 times")


def test_python_pin_from_environment_fails(repo: Path):
    _edit_text(_py_pin_file(repo), PY_PIN, 'HARDWARE_ROBOT_MODEL = os.environ.get("HW_MODEL", "ubp")')
    _assert_fails(repo, "[repo] hardware pin not read from core/teleop_step.py: HARDWARE_ROBOT_MODEL "
                        "(line ", ") is not assigned a string constant")


def test_python_pin_by_unpacking_fails(repo: Path):
    _edit_text(_py_pin_file(repo), PY_PIN, 'HARDWARE_ROBOT_MODEL, _UNUSED = "ubp", 0')
    _assert_fails(repo, "[repo] hardware pin not read from core/teleop_step.py: HARDWARE_ROBOT_MODEL "
                        "(line ", "is not a module-level 'HARDWARE_ROBOT_MODEL = \"...\"' assignment")


def test_python_pin_missing_fails(repo: Path):
    _edit_text(_py_pin_file(repo), PY_PIN, '# HARDWARE_ROBOT_MODEL = "ubp"\n_PIN = "ubp"')
    _assert_fails(repo, "[repo] hardware pin not read from core/teleop_step.py: "
                        "no assignment to HARDWARE_ROBOT_MODEL")


def test_python_pin_file_not_parseable_fails(repo: Path):
    p = _py_pin_file(repo)
    p.write_text(p.read_text(encoding="utf-8") + "\ndef broken(:\n", encoding="utf-8")
    _assert_fails(repo, "[repo] hardware pin not read from core/teleop_step.py: cannot parse:")


def test_python_pin_annotated_assignment_passes(repo: Path):
    _edit_text(_py_pin_file(repo), PY_PIN, 'HARDWARE_ROBOT_MODEL: str = "ubp"')
    assert check(repo) == []


# ---------------------------------------------------------------------------
# Licence, eval override, line endings, golden generator, malformed input
# ---------------------------------------------------------------------------

def test_license_dir_null_for_vendor_subfolder_without_license_fails(repo: Path):
    (repo / "models" / "talos" / "LICENSE").unlink()
    _edit_registry(repo, _set("talos_upperbody", "license_dir", None))
    errors = _assert_fails(repo, "[talos_upperbody] license_dir is null but model_path "
                                 "models/talos/talos_upperbody.xml is in a subdirectory of models/")
    assert not any("LICENSE exists" in e for e in errors), errors


def test_license_dir_null_beside_license_file_fails(repo: Path):
    (repo / "models" / "LICENSE").write_text("Vendor licence\n", encoding="utf-8")
    _assert_fails(repo, "[ubp] license_dir is null but models/LICENSE exists (third-party model)",
                  "[upperbody_sim] license_dir is null but models/LICENSE exists (third-party model)")


def test_eval_config_overriding_model_path_fails(repo: Path):
    p = repo / "tools" / "eval_video" / "eval_g1.yaml"
    text = p.read_text(encoding="utf-8")
    assert "\nrobot:" not in text
    p.write_text(text + "\nrobot:\n  model_path: ./models/apollo/apollo_upperbody.xml\n", encoding="utf-8")
    _assert_fails(repo, "[g1_upperbody] eval_config tools/eval_video/eval_g1.yaml robot.model_path = "
                        "./models/apollo/apollo_upperbody.xml, registry model_path = models/g1/g1_upperbody.xml")


@pytest.mark.parametrize("eol", [b"\n", b"\r\n"], ids=["lf", "crlf"])
def test_model_line_endings_converted_still_pass(repo: Path, eol: bytes):
    p = repo / "models" / "g1" / "g1_upperbody.xml"
    lf = p.read_bytes().replace(b"\r\n", b"\n")
    p.write_bytes(lf.replace(b"\n", eol))
    assert check(repo) == []


def test_sc_robots_changed_on_generator_side_fails(repo: Path):
    _edit_text(repo / "cpp" / "tools" / "golden" / "gen_golden.py",
               'SC_ROBOTS = ("ubp", "upperbody_sim", "g1_upperbody", "booster_t1_upperbody", "apollo_upperbody")',
               'SC_ROBOTS = ("ubp", "upperbody_sim", "g1_upperbody", "booster_t1_upperbody")')
    _assert_fails(repo, "[repo] cpp/tools/golden/gen_golden.py SC_ROBOTS ['booster_t1_upperbody', "
                        "'g1_upperbody', 'ubp', 'upperbody_sim'] != registry golden")


@pytest.mark.parametrize(("value", "fragment"), [
    ('"ubp"', "SC_ROBOTS must be a tuple/list of strings, got 'ubp'"),
    ('("ubp", 3)', "SC_ROBOTS must be a tuple/list of strings, got ('ubp', 3)"),
    ("tuple(ROBOTS)", "cannot read SC_ROBOTS from cpp/tools/golden/gen_golden.py"),
], ids=["string", "non-string-item", "not-a-literal"])
def test_malformed_sc_robots_reported(repo: Path, value: str, fragment: str):
    p = repo / "cpp" / "tools" / "golden" / "gen_golden.py"
    text = p.read_text(encoding="utf-8")
    line = next(ln for ln in text.splitlines() if ln.startswith("SC_ROBOTS = "))
    _edit_text(p, line, f"SC_ROBOTS = {value}")
    _assert_fails(repo, "[repo] cannot read SC_ROBOTS from cpp/tools/golden/gen_golden.py", fragment)


def test_collision_json_source_not_object_reported(repo: Path):
    _edit_json(repo / "models" / "collision" / "g1_upperbody.json", lambda d: d.update(source="models/g1"))
    _assert_fails(repo, "[g1_upperbody] collision model models/collision/g1_upperbody.json field source "
                        "is not an object (got str)")


def test_collision_json_without_sha256_reported(repo: Path):
    _edit_json(repo / "models" / "collision" / "g1_upperbody.json", lambda d: d["source"].pop("sha256_lf"))
    errors = _assert_fails(repo, "[g1_upperbody] collision model models/collision/g1_upperbody.json "
                                 "records no source.sha256_lf")
    assert not any("does not match" in e for e in errors), errors


def test_self_collision_models_key_renamed_reported(repo: Path):
    _edit_text(repo / "config" / "self_collision.yaml", "\n  models:\n", "\n  model_files:\n")
    _assert_fails(repo, "[repo] config/self_collision.yaml has no self_collision.models mapping (got NoneType)")


def test_nested_mjcf_model_unregistered_fails_and_assets_skipped(repo: Path):
    nested = repo / "models" / "g1" / "variants" / "g1_upperbody_v2.xml"
    nested.parent.mkdir()
    shutil.copy2(repo / "models" / "g1" / "g1_upperbody.xml", nested)
    asset = repo / "models" / "g1" / "assets" / "material.xml"
    asset.parent.mkdir(exist_ok=True)
    asset.write_text("<material/>\n", encoding="utf-8")
    errors = _assert_fails(repo, "[repo] MJCF model models/g1/variants/g1_upperbody_v2.xml is not registered")
    assert not any("assets" in e for e in errors), errors
