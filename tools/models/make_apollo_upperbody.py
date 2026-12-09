"""Build models/apollo/apollo_upperbody.xml (fixed-base Apptronik Apollo upper body,
sim only) from mujoco_menagerie's apptronik_apollo/apptronik_apollo.xml.

Reproducible derivation (see models/apollo/README.md for the source commit):

    python tools/models/make_apollo_upperbody.py --src <menagerie>/apptronik_apollo --out models/apollo

Changes to apptronik_apollo.xml (geometry, inertias, collision / visual geoms untouched):
* fixed base: the base_link free joint (floating_base) is removed (base_link welded
  to the world at its model position);
* legs removed (both *_hip_ie_link subtrees); torso yaw / roll / pitch and neck yaw /
  roll / pitch joints removed, i.e. held at 0 (torso / neck / head geoms kept);
* arm joints renamed to the pipeline's canonical names (core/types.py). Apollo's
  shoulder chain is aa -> ie -> fe (base -> tip); it keeps that order and its axes:
      <p>_shoulder_aa  (ab/adduction, axis x = forward)    -> <p>_shoulder_roll_joint
      <p>_shoulder_ie  (int./ext. rotation, axis z = along the upper arm at 0)
                                                           -> <p>_shoulder_yaw_joint
      <p>_shoulder_fe  (flexion/extension, axis ~y = lateral, tilted 15 deg about z)
                                                           -> <p>_shoulder_pitch_joint
      <p>_elbow_fe                                         -> <p>_elbow_joint (re-parameterised, below)
      <p>_wrist_roll   (axis along the forearm = forearm twist)
                                                           -> <p>_wrist_yaw_joint
      <p>_wrist_pitch                                      -> <p>_wrist_pitch_joint
      <p>_wrist_yaw                                        -> removed (held at 0; no canonical joint)
* elbow: the repo convention is 0 = straight arm, + = flexion (core/robot_model.py
  seeds the elbow with the operator's flex angle). Apollo's elbow_fe is straight at 0
  and flexes with -q, so only the hinge axis is negated: canonical = -q_apollo,
  range [-hi, -lo] (hinge(-y, c) == hinge(+y, -c): every body is placed exactly as
  Apollo at q = -canonical); the elbow actuator's ctrlrange is negated the same way;
* actuators: Apollo's position actuators kept for the 12 remaining arm joints
  (publisher/mujoco_publisher.py drives data.ctrl); others, sensors and the `stand`
  keyframe (wrong qpos size now) removed; one directional light added;
* only the meshes still referenced are copied to <out>/assets (same relative paths).

Reads the source XML as data (no code from the source tree is run).
"""

from __future__ import annotations

import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

SIDES = ("r", "l")
# Apollo joint suffix -> canonical suffix (None = remove the joint).
ARM_JOINTS = {
    "shoulder_aa": "shoulder_roll_joint",
    "shoulder_ie": "shoulder_yaw_joint",
    "shoulder_fe": "shoulder_pitch_joint",
    "elbow_fe": "elbow_joint",
    "wrist_roll": "wrist_yaw_joint",
    "wrist_pitch": "wrist_pitch_joint",
    "wrist_yaw": None,
}
REMOVE_BODIES = ("l_hip_ie_link", "r_hip_ie_link")
REMOVE_JOINTS = ("torso_yaw", "torso_roll", "torso_pitch", "neck_yaw", "neck_roll", "neck_pitch")


def _fmt(x: float) -> str:
    return repr(float(x))


def _parent_map(root: ET.Element) -> dict[ET.Element, ET.Element]:
    return {c: p for p in root.iter() for c in p}


def _rename(name: str) -> str | None:
    """Apollo arm joint name -> canonical (None: remove); other names unchanged."""
    for p in SIDES:
        for src, canon in ARM_JOINTS.items():
            if name == f"{p}_{src}":
                return None if canon is None else f"{p}_{canon}"
    return name


def _negated_range(r: str) -> tuple[float, float]:
    lo, hi = (float(v) for v in r.split())
    return -hi, -lo


def build(src_xml: Path) -> tuple[ET.ElementTree, dict[str, tuple[float, float]], set[str]]:
    tree = ET.parse(src_xml)
    root = tree.getroot()
    root.set("model", "apollo_upperbody")
    parents = _parent_map(root)
    world = root.find("worldbody")
    assert world is not None

    base = world.find("body[@name='base_link']")
    assert base is not None, "no base_link body"
    fj = base.find("joint[@name='floating_base']")
    assert fj is not None and fj.get("type") == "free", "base_link has no free joint"
    base.remove(fj)

    for name in REMOVE_BODIES:
        b = root.find(f".//body[@name='{name}']")
        assert b is not None, f"no body {name}"
        parents[b].remove(b)

    ranges: dict[str, tuple[float, float]] = {}
    for j in list(world.iter("joint")):
        name = j.get("name", "")
        if name in REMOVE_JOINTS:
            parents[j].remove(j)
            continue
        new = _rename(name)
        if new is None:
            parents[j].remove(j)
            continue
        if new == name:
            raise ValueError(f"unexpected joint left in the upper body: {name}")
        lo, hi = (float(v) for v in j.get("range", "").split())
        if new.endswith("_elbow_joint"):
            # hinge(-y, c) == hinge(+y, -c): no body rotation needed (0 = straight).
            if j.get("axis") != "0 1 0" or j.get("ref"):
                raise ValueError(f"{name}: expected axis '0 1 0', no ref")
            j.set("axis", "0 -1 0")
            lo, hi = -hi, -lo
            j.set("range", f"{_fmt(lo)} {_fmt(hi)}")
        j.set("name", new)
        ranges[new] = (lo, hi)

    # Actuators: keep the kept arm joints' position actuators, renamed.
    act = root.find("actuator")
    assert act is not None
    for a in list(act):
        new = _rename(a.get("joint", ""))
        if new is None or new == a.get("joint") or new not in ranges:
            act.remove(a)
            continue
        if new.endswith("_elbow_joint"):
            lo, hi = _negated_range(a.get("ctrlrange", ""))
            a.set("ctrlrange", f"{_fmt(lo)} {_fmt(hi)}")
        a.set("joint", new)
        a.set("name", new[: -len("_joint")] + "_act")
    for tag in ("sensor", "keyframe"):
        el = root.find(tag)
        if el is not None:
            root.remove(el)

    # A light for offscreen renders (menagerie keeps lights in scene.xml).
    light = ET.Element("light", {"name": "key", "pos": "1.5 -0.5 2.5", "dir": "-0.5 0.2 -1",
                                 "directional": "true", "diffuse": "0.7 0.7 0.7"})
    world.insert(0, light)

    # Meshes still referenced by a geom.
    used = {g.get("mesh") for g in root.iter("geom") if g.get("mesh")}
    asset = root.find("asset")
    assert asset is not None
    files: set[str] = set()
    for m in list(asset.findall("mesh")):
        mname = m.get("name") or Path(m.get("file", "")).stem
        if mname not in used:
            asset.remove(m)
        else:
            files.add(m.get("file", ""))
    return tree, ranges, files


HEADER = (
    " Generated by tools/models/make_apollo_upperbody.py from mujoco_menagerie"
    " apptronik_apollo/apptronik_apollo.xml (Apache-2.0, Apptronik; see LICENSE and README.md"
    " here). Do not edit by hand. Fixed base, legs removed, torso and neck joints removed,"
    " arm joints renamed to canonical names (shoulder aa -> roll, ie -> yaw, fe -> pitch;"
    " Apollo's kinematic order and axes kept), elbow re-parameterised (axis -y:"
    " canonical = -q_apollo), Apollo wrist_roll -> wrist_yaw (forearm twist), Apollo"
    " wrist_yaw removed. "
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, required=True, help="menagerie apptronik_apollo directory")
    ap.add_argument("--out", type=Path, default=Path("models/apollo"))
    args = ap.parse_args(argv)

    tree, ranges, files = build(args.src / "apptronik_apollo.xml")
    out_assets = args.out / "assets"
    for f in sorted(files):
        (out_assets / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.src / "assets" / f, out_assets / f)
    shutil.copyfile(args.src / "LICENSE", args.out / "LICENSE")
    ET.indent(tree, space="  ")
    body = ET.tostring(tree.getroot(), encoding="unicode")
    (args.out / "apollo_upperbody.xml").write_text(f"<!--{HEADER}-->\n{body}\n", encoding="utf-8")

    size = sum((out_assets / f).stat().st_size for f in files)
    print(f"wrote {args.out / 'apollo_upperbody.xml'}; {len(files)} meshes, {size / 1e6:.2f} MB")
    for n, (lo, hi) in sorted(ranges.items()):
        print(f"  {n:24s} [{lo:+.6f}, {hi:+.6f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
