"""Build models/g1/g1_upperbody.xml (fixed-base Unitree G1 upper body, sim only)
from mujoco_menagerie's unitree_g1/g1.xml.

Reproducible derivation (see models/g1/README.md for the source commit):

    python tools/models/make_g1_upperbody.py --src <menagerie>/unitree_g1 --out models/g1

Changes to g1.xml (geometry, inertias, collision / visual geoms untouched):
* fixed base: the pelvis free joint is removed (pelvis welded to the world);
* legs removed (both hip_pitch subtrees); waist yaw/roll/pitch joints removed,
  i.e. the waist and torso are held at 0 (torso / head / pelvis geoms kept);
* arm joints renamed to the pipeline's canonical names (core/types.py):
      <side>_shoulder_{pitch,roll,yaw}_joint -> {r,l}_shoulder_{pitch,roll,yaw}_joint
      <side>_elbow_joint                     -> {r,l}_elbow_joint (re-parameterised, below)
      <side>_wrist_roll_joint  (axis along the forearm = forearm twist)
                                             -> {r,l}_wrist_yaw_joint
      <side>_wrist_pitch_joint               -> {r,l}_wrist_pitch_joint
      <side>_wrist_yaw_joint                 -> removed (held at 0; no canonical joint)
* elbow: the repo convention is 0 = straight arm, + = flexion (the numerical
  IK seeds the elbow with the operator's flex angle, core/robot_model.py). G1's
  elbow has its forearm ~90 deg flexed at 0 and straightens with +q, so the
  elbow body gets a fixed R_y(pi/2) and the hinge axis is negated:
  canonical = pi/2 - q_G1, range [pi/2 - hi_G1, pi/2 - lo_G1]; every body /
  geom is placed exactly as G1 at q_G1 = pi/2 - canonical. qpos0 = 0 is G1's
  q = pi/2 (arm straight down);
* actuators: G1's position actuators kept for the 12 remaining arm joints
  (publisher/mujoco_publisher.py drives data.ctrl); others, sensors and the
  keyframe (wrong qpos size now) removed;
* only the meshes still referenced are copied to <out>/assets.

Reads the source XML as data (no code from the source tree is run).
"""

from __future__ import annotations

import argparse
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

SIDES = {"right": "r", "left": "l"}
# G1 joint suffix -> canonical suffix (None = remove the joint).
ARM_JOINTS = {
    "shoulder_pitch_joint": "shoulder_pitch_joint",
    "shoulder_roll_joint": "shoulder_roll_joint",
    "shoulder_yaw_joint": "shoulder_yaw_joint",
    "elbow_joint": "elbow_joint",
    "wrist_roll_joint": "wrist_yaw_joint",
    "wrist_pitch_joint": "wrist_pitch_joint",
    "wrist_yaw_joint": None,
}
REMOVE_BODIES = ("left_hip_pitch_link", "right_hip_pitch_link")
REMOVE_JOINTS = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
ELBOW_REF = math.pi / 2


def _fmt(x: float) -> str:
    return repr(float(x))


def _parent_map(root: ET.Element) -> dict[ET.Element, ET.Element]:
    return {c: p for p in root.iter() for c in p}


def _rename(name: str) -> str | None:
    """G1 arm joint name -> canonical (None: remove); other names unchanged."""
    for side, p in SIDES.items():
        for g1, canon in ARM_JOINTS.items():
            if name == f"{side}_{g1}":
                return None if canon is None else f"{p}_{canon}"
    return name


def build(src_xml: Path) -> tuple[ET.ElementTree, dict[str, tuple[float, float]], set[str]]:
    tree = ET.parse(src_xml)
    root = tree.getroot()
    root.set("model", "g1_upperbody")
    parents = _parent_map(root)
    world = root.find("worldbody")
    assert world is not None

    pelvis = world.find("body[@name='pelvis']")
    assert pelvis is not None, "no pelvis body"
    fj = pelvis.find("freejoint")
    assert fj is not None, "pelvis has no free joint"
    pelvis.remove(fj)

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
            # body R_y(pi/2) * hinge(-y, c) == hinge(+y, pi/2 - c): the elbow body
            # (and everything below it) is placed exactly as G1 at q = pi/2 - c.
            body = parents[j]
            if j.get("axis") != "0 1 0" or body.get("quat") or body.get("euler") or j.get("ref"):
                raise ValueError(f"{name}: expected axis '0 1 0', no body rotation, no ref")
            h = ELBOW_REF / 2
            body.set("quat", f"{_fmt(math.cos(h))} 0 {_fmt(math.sin(h))} 0")
            j.set("axis", "0 -1 0")
            lo, hi = ELBOW_REF - hi, ELBOW_REF - lo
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
        a.set("joint", new)
        a.set("name", new[: -len("_joint")] + "_act")
    for tag in ("sensor", "keyframe"):
        el = root.find(tag)
        if el is not None:
            root.remove(el)

    # A light for offscreen renders (menagerie moved lights to scene.xml).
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
    " Generated by tools/models/make_g1_upperbody.py from mujoco_menagerie unitree_g1/g1.xml"
    " (BSD-3-Clause, Unitree Robotics; see LICENSE and README.md here). Do not edit by hand."
    " Fixed base, legs and waist joints removed, arm joints renamed to canonical names,"
    " elbow re-parameterised (body R_y(pi/2), axis -y: canonical = pi/2 - q_G1),"
    " G1 wrist_roll -> wrist_yaw (forearm twist), G1 wrist_yaw removed. "
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, required=True, help="menagerie unitree_g1 directory")
    ap.add_argument("--out", type=Path, default=Path("models/g1"))
    args = ap.parse_args(argv)

    tree, ranges, files = build(args.src / "g1.xml")
    out_assets = args.out / "assets"
    out_assets.mkdir(parents=True, exist_ok=True)
    for f in sorted(files):
        shutil.copyfile(args.src / "assets" / f, out_assets / f)
    shutil.copyfile(args.src / "LICENSE", args.out / "LICENSE")
    ET.indent(tree, space="  ")
    body = ET.tostring(tree.getroot(), encoding="unicode")
    (args.out / "g1_upperbody.xml").write_text(f"<!--{HEADER}-->\n{body}\n", encoding="utf-8")

    size = sum((out_assets / f).stat().st_size for f in files)
    print(f"wrote {args.out / 'g1_upperbody.xml'}; {len(files)} meshes, {size / 1e6:.2f} MB")
    for n, (lo, hi) in sorted(ranges.items()):
        print(f"  {n:24s} [{lo:+.6f}, {hi:+.6f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
