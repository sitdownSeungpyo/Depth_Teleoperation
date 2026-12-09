"""Build models/talos/talos_upperbody.xml (fixed-base PAL Robotics TALOS upper body,
sim only) from mujoco_menagerie's pal_talos/talos.xml (+ the arm position actuators of
pal_talos/talos_position.xml).

Reproducible derivation (see models/talos/README.md for the source commit):

    python tools/models/make_talos_upperbody.py --src <menagerie>/pal_talos --out models/talos

Changes to talos.xml (geometry, inertias, collision / visual geoms untouched):
* fixed base: the base_link free joint (reference) is removed (base_link welded to the
  world at its model position);
* legs removed (both leg_*_1_link subtrees); torso_1 / torso_2 and head_1 / head_2
  joints removed, i.e. held at 0 (torso / head geoms kept); every gripper joint removed
  (gripper bodies and meshes kept, rigid at 0) together with the gripper <equality>
  couplings; <contact> excludes that name a removed (leg) body are dropped, and
  torso_2_link <-> arm_*_1_link excludes are added (the source's implicit parent /
  child filter, lost when the base is welded to the world);
* arm joints renamed to the pipeline's canonical names (core/types.py). TALOS's shoulder
  is arm_1 (axis z = vertical, at the torso) -> arm_2 (axis x = forward) -> arm_3 (axis
  z = along the hanging upper arm); it keeps that order and its axes:
      arm_<side>_1  (vertical axis through the torso-side shoulder bracket; swings the
                     arm_2 / arm_3 point on a 0.137 m circle)  -> <p>_shoulder_pitch_joint
      arm_<side>_2  (ab/adduction, axis x = forward)           -> <p>_shoulder_roll_joint
      arm_<side>_3  (int./ext. rotation, axis z = along the upper arm)
                                                               -> <p>_shoulder_yaw_joint
      arm_<side>_4  (elbow, axis y)                            -> <p>_elbow_joint (re-parameterised)
      arm_<side>_5  (axis along the forearm = forearm twist)   -> <p>_wrist_yaw_joint
      arm_<side>_6  (axis x, next to the twist)                -> <p>_wrist_pitch_joint
      arm_<side>_7  (distal wrist joint)                       -> removed (held at 0)
  roll / yaw are named as Apollo's aa / ie (same axes); arm_1 is the one shoulder joint
  left, and has no pitch axis (TALOS's shoulder is z-x-z, not pitch-roll-yaw): it takes
  the pitch name because the IK only needs four distinct names with the elbow last
  (core/numik.py), and joint_limit.yaml's IK-only +-1.57 shoulder_yaw narrowing then
  applies to the upper-arm twist (arm_3) as on G1 / Apollo. Wrist: as Apollo, the twist
  and the joint after it are kept and the distal one removed;
* elbow: the repo convention is 0 = straight arm, + = flexion (core/robot_model.py
  seeds the elbow with the operator's flex angle). TALOS's arm_4 is straight at 0 and
  flexes with -q, so only the hinge axis is negated: canonical = -q_talos, range
  [-hi, -lo] (hinge(-y, c) == hinge(+y, -c): every body is placed exactly as TALOS at
  q = -canonical); the elbow actuator's ctrlrange is negated the same way;
* actuators: talos.xml has none; the position actuators of talos_position.xml (and its
  `position` default class) are added for the 12 remaining arm joints
  (publisher/mujoco_publisher.py drives data.ctrl), renamed <joint>_act. Keyframes are
  not taken (wrong qpos size); one directional light added;
* only the meshes still referenced are copied to <out>/assets (same relative paths).

Reads the source XML as data (no code from the source tree is run).
"""

from __future__ import annotations

import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

SIDES = {"right": "r", "left": "l"}
# TALOS arm joint index -> canonical suffix (None = remove the joint).
ARM_JOINTS = {
    1: "shoulder_pitch_joint",
    2: "shoulder_roll_joint",
    3: "shoulder_yaw_joint",
    4: "elbow_joint",
    5: "wrist_yaw_joint",
    6: "wrist_pitch_joint",
    7: None,
}
REMOVE_BODIES = ("leg_left_1_link", "leg_right_1_link")
REMOVE_JOINTS = ("torso_1_joint", "torso_2_joint", "head_1_joint", "head_2_joint")


def _fmt(x: float) -> str:
    return repr(float(x))


def _parent_map(root: ET.Element) -> dict[ET.Element, ET.Element]:
    return {c: p for p in root.iter() for c in p}


def _rename(name: str) -> str | None:
    """TALOS arm joint name -> canonical (None: remove); other names unchanged."""
    for side, p in SIDES.items():
        for i, canon in ARM_JOINTS.items():
            if name == f"arm_{side}_{i}_joint":
                return None if canon is None else f"{p}_{canon}"
    return name


def _negated_range(r: str) -> tuple[float, float]:
    lo, hi = (float(v) for v in r.split())
    return -hi, -lo


def build(
    src_xml: Path, src_act_xml: Path
) -> tuple[ET.ElementTree, dict[str, tuple[float, float]], set[str]]:
    tree = ET.parse(src_xml)
    root = tree.getroot()
    root.set("model", "talos_upperbody")
    parents = _parent_map(root)
    world = root.find("worldbody")
    assert world is not None

    base = world.find("body[@name='base_link']")
    assert base is not None, "no base_link body"
    fj = base.find("freejoint[@name='reference']")
    assert fj is not None, "base_link has no free joint"
    base.remove(fj)

    for name in REMOVE_BODIES:
        b = root.find(f".//body[@name='{name}']")
        assert b is not None, f"no body {name}"
        parents[b].remove(b)

    ranges: dict[str, tuple[float, float]] = {}
    for j in list(world.iter("joint")):
        name = j.get("name", "")
        if name in REMOVE_JOINTS or name.startswith("gripper_"):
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

    # Gripper joint couplings (their joints are gone) and excludes of removed bodies.
    eq = root.find("equality")
    if eq is not None:
        root.remove(eq)
    bodies = {b.get("name") for b in root.iter("body")}
    contact = root.find("contact")
    assert contact is not None
    for ex in list(contact):
        if ex.get("body1") not in bodies or ex.get("body2") not in bodies:
            contact.remove(ex)
    # With the base free, MuJoCo filters torso_2 <-> arm_*_1 as parent / child. Welded
    # to the world, torso_2 no longer counts as a parent (filterparent skips world-welded
    # parents) and the two collision meshes overlap at every pose; keep the source's
    # behaviour with explicit excludes.
    for side in SIDES:
        ET.SubElement(contact, "exclude", {"body1": "torso_2_link", "body2": f"arm_{side}_1_link"})

    # Actuators: talos_position.xml's position actuators of the kept arm joints.
    act_root = ET.parse(src_act_xml).getroot()
    pos_default = act_root.find("default/default[@class='position']")
    src_act = act_root.find("actuator")
    assert pos_default is not None and src_act is not None
    default = root.find("default")
    assert default is not None
    default.append(pos_default)
    act = ET.SubElement(root, "actuator")
    for a in src_act:
        new = _rename(a.get("joint", ""))
        if new is None or new == a.get("joint") or new not in ranges:
            continue
        if new.endswith("_elbow_joint"):
            lo, hi = _negated_range(a.get("ctrlrange", ""))
            a.set("ctrlrange", f"{_fmt(lo)} {_fmt(hi)}")
        a.set("joint", new)
        a.set("name", new[: -len("_joint")] + "_act")
        act.append(a)
    if len(act) != len(ranges):
        raise ValueError(f"{len(act)} actuators for {len(ranges)} arm joints")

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
    " Generated by tools/models/make_talos_upperbody.py from mujoco_menagerie"
    " pal_talos/talos.xml + the arm position actuators of pal_talos/talos_position.xml"
    " (Apache-2.0, PAL Robotics model; see LICENSE and README.md here). Do not edit by hand."
    " Fixed base, legs removed, torso / head / gripper joints removed, arm joints renamed to"
    " canonical names (arm_1 -> shoulder_pitch, arm_2 -> shoulder_roll, arm_3 ->"
    " shoulder_yaw; TALOS's kinematic order and axes kept), elbow arm_4 re-parameterised"
    " (axis -y: canonical = -q_talos), arm_5 -> wrist_yaw (forearm twist), arm_6 ->"
    " wrist_pitch, arm_7 removed, torso_2 / arm_1 contact excludes added. "
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, required=True, help="menagerie pal_talos directory")
    ap.add_argument("--out", type=Path, default=Path("models/talos"))
    args = ap.parse_args(argv)

    tree, ranges, files = build(args.src / "talos.xml", args.src / "talos_position.xml")
    out_assets = args.out / "assets"
    for f in sorted(files):
        (out_assets / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.src / "assets" / f, out_assets / f)
    shutil.copyfile(args.src / "LICENSE", args.out / "LICENSE")
    ET.indent(tree, space="  ")
    body = ET.tostring(tree.getroot(), encoding="unicode")
    (args.out / "talos_upperbody.xml").write_text(f"<!--{HEADER}-->\n{body}\n", encoding="utf-8")

    size = sum((out_assets / f).stat().st_size for f in files)
    print(f"wrote {args.out / 'talos_upperbody.xml'}; {len(files)} meshes, {size / 1e6:.2f} MB")
    for n, (lo, hi) in sorted(ranges.items()):
        print(f"  {n:24s} [{lo:+.6f}, {hi:+.6f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
