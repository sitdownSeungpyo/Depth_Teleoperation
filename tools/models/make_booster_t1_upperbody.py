"""Build models/booster_t1/booster_t1_upperbody.xml (fixed-base Booster Robotics T1 upper
body, sim only) from mujoco_menagerie's booster_t1/t1.xml.

Reproducible derivation (see models/booster_t1/README.md for the source commit):

    python tools/models/make_booster_t1_upperbody.py --src <menagerie>/booster_t1 --out models/booster_t1

Changes to t1.xml (geometry, inertias, collision / visual geoms untouched):
* fixed base: the Trunk free joint is removed (Trunk welded to the world at its model
  position, z = 0.7 m);
* legs removed (both Hip_Pitch_* subtrees); the Waist joint and the head joints
  (AAHead_yaw, Head_pitch) removed, i.e. held at 0 (Waist / head meshes kept);
* arm joints renamed to the pipeline's canonical names (core/types.py). T1 has four arm
  joints per side and points its arms sideways (+-y) at the zero pose (T-pose), so the
  joint T1 calls Elbow_Pitch (axis y = along the upper arm) is the upper-arm twist and
  Elbow_Yaw (axis z, across the arm) is the elbow; T1's order and axes are kept:
      <Side>_Shoulder_Pitch (axis y)                     -> <p>_shoulder_pitch_joint
      <Side>_Shoulder_Roll  (axis x)                     -> <p>_shoulder_roll_joint
      <Side>_Elbow_Pitch    (axis y = along the upper arm, twist)
                                                         -> <p>_shoulder_yaw_joint
      <Side>_Elbow_Yaw      (axis z, elbow)              -> <p>_elbow_joint
  T1 has no wrist joints (the hand is rigid on the forearm link);
* elbow: the repo convention is 0 = straight arm, + = flexion (core/robot_model.py seeds
  the elbow with the operator's flex angle). Both T1 elbows are straight at 0; the right
  one flexes (forearm forward) with +q and is kept as is, the left one flexes with -q, so
  only its hinge axis is negated: canonical = -q_T1, range [-hi, -lo] (hinge(-z, c) ==
  hinge(+z, -c): every body is placed exactly as T1 at q = -canonical). The actuators
  take their ctrlrange from the joint range (inheritrange="1"), so it follows;
* wrist point: the IK needs a body at the end of the forearm (robot.arms.*.wrist_body)
  and the forearm / hand link's origin is the elbow. A geom-less, massless marker body
  <side>_hand_tip is added on the forearm axis at the distal end of the hand mesh
  (|y| = 0.24646 m in the hand link frame, measured). It has no joint, geom or inertia;
* actuators: the arm position actuators of t1.xml are kept (8; renamed <joint>_act, used
  by publisher/mujoco_publisher.py), head / waist / leg actuators removed; the `home`
  keyframe is not taken (wrong qpos size); one directional light added;
* only the meshes still referenced are copied to <out>/assets.

Reads the source XML as data (no code from the source tree is run).
"""

from __future__ import annotations

import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

SIDES = {"Right": "r", "Left": "l"}
# T1 arm joint suffix -> canonical suffix.
ARM_JOINTS = {
    "Shoulder_Pitch": "shoulder_pitch_joint",
    "Shoulder_Roll": "shoulder_roll_joint",
    "Elbow_Pitch": "shoulder_yaw_joint",
    "Elbow_Yaw": "elbow_joint",
}
REMOVE_BODIES = ("Hip_Pitch_Left", "Hip_Pitch_Right")
REMOVE_JOINTS = ("AAHead_yaw", "Head_pitch", "Waist")
# Distal end of the hand mesh on the forearm axis, hand link frame (measured, README).
HAND_TIP_M = 0.24646


def _fmt(x: float) -> str:
    return repr(float(x))


def _parent_map(root: ET.Element) -> dict[ET.Element, ET.Element]:
    return {c: p for p in root.iter() for c in p}


def _rename(name: str) -> str | None:
    """T1 arm joint name -> canonical; None for any other name."""
    for side, p in SIDES.items():
        for src, canon in ARM_JOINTS.items():
            if name == f"{side}_{src}":
                return f"{p}_{canon}"
    return None


def build(src_xml: Path) -> tuple[ET.ElementTree, dict[str, tuple[float, float]], set[str]]:
    tree = ET.parse(src_xml)
    root = tree.getroot()
    root.set("model", "booster_t1_upperbody")
    parents = _parent_map(root)
    world = root.find("worldbody")
    assert world is not None

    trunk = world.find("body[@name='Trunk']")
    assert trunk is not None, "no Trunk body"
    fj = trunk.find("freejoint")
    assert fj is not None, "Trunk has no free joint"
    trunk.remove(fj)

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
            raise ValueError(f"unexpected joint left in the upper body: {name}")
        lo, hi = (float(v) for v in j.get("range", "").split())
        if new == "l_elbow_joint":
            # hinge(-z, c) == hinge(+z, -c): no body rotation needed (0 = straight).
            if j.get("axis") != "0 0 1" or j.get("ref"):
                raise ValueError(f"{name}: expected axis '0 0 1', no ref")
            j.set("axis", "0 0 -1")
            lo, hi = -hi + 0.0, -lo  # + 0.0: -0.0 -> 0.0
            j.set("range", f"{_fmt(lo)} {_fmt(hi)}")
        j.set("name", new)
        ranges[new] = (lo, hi)
    if len(ranges) != 8:
        raise ValueError(f"expected 8 arm joints, found {sorted(ranges)}")

    # Wrist-point markers (no joint / geom / inertia) at the distal end of the hand mesh.
    for side, sign in (("left", 1.0), ("right", -1.0)):
        hand = root.find(f".//body[@name='{side}_hand_link']")
        assert hand is not None, f"no {side}_hand_link"
        ET.SubElement(hand, "body", {"name": f"{side}_hand_tip", "pos": f"0 {_fmt(sign * HAND_TIP_M)} 0"})

    # Actuators: the arm position actuators (ctrlrange from the joint range, inheritrange).
    act = root.find("actuator")
    assert act is not None
    for a in list(act):
        new = _rename(a.get("joint", ""))
        if new is None:
            act.remove(a)
            continue
        if a.get("ctrlrange") is not None:
            raise ValueError(f"{a.get('name')}: explicit ctrlrange not expected")
        a.set("joint", new)
        a.set("name", new[: -len("_joint")] + "_act")
    if len(act) != len(ranges):
        raise ValueError(f"{len(act)} actuators for {len(ranges)} arm joints")

    kf = root.find("keyframe")
    if kf is not None:
        root.remove(kf)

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
    " Generated by tools/models/make_booster_t1_upperbody.py from mujoco_menagerie"
    " booster_t1/t1.xml (Apache-2.0, Booster Robotics T1 model; see LICENSE and README.md"
    " here). Do not edit by hand. Fixed base, legs removed, waist / head joints removed, arm"
    " joints renamed to canonical names (Shoulder_Pitch -> shoulder_pitch, Shoulder_Roll ->"
    " shoulder_roll, Elbow_Pitch (upper-arm twist) -> shoulder_yaw, Elbow_Yaw -> elbow; T1's"
    " kinematic order and axes kept), left elbow re-parameterised (axis -z: canonical ="
    " -q_T1), massless <side>_hand_tip marker bodies added, keyframe dropped. "
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, required=True, help="menagerie booster_t1 directory")
    ap.add_argument("--out", type=Path, default=Path("models/booster_t1"))
    args = ap.parse_args(argv)

    tree, ranges, files = build(args.src / "t1.xml")
    out_assets = args.out / "assets"
    for f in sorted(files):
        (out_assets / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.src / "assets" / f, out_assets / f)
    shutil.copyfile(args.src / "LICENSE", args.out / "LICENSE")
    ET.indent(tree, space="  ")
    body = ET.tostring(tree.getroot(), encoding="unicode")
    (args.out / "booster_t1_upperbody.xml").write_text(f"<!--{HEADER}-->\n{body}\n", encoding="utf-8")

    size = sum((out_assets / f).stat().st_size for f in files)
    print(f"wrote {args.out / 'booster_t1_upperbody.xml'}; {len(files)} meshes, {size / 1e6:.2f} MB")
    for n, (lo, hi) in sorted(ranges.items()):
        print(f"  {n:24s} [{lo:+.6f}, {hi:+.6f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
