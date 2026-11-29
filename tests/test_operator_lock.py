"""tracker/operator_lock.py + its use in the RTMPose / MediaPipe backends and the
sidecar pipeline: one operator kept with continuity among several people."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import numpy as np

from tests.test_detect_2d_split import fake_mediapipe_module
from tracker.body_backend import MediaPipeBodyBackend
from tracker.operator_lock import Candidate, OperatorLock, appearance_distance, torso_appearance
from tracker.rtmpose_body_backend import RTMPoseBodyBackend

W, H = 640, 480
PARTS = {  # offsets from the torso centre (px) for a person of scale 1
    "shoulder": (60.0, -80.0), "elbow": (80.0, 0.0), "wrist": (70.0, 70.0), "hip": (40.0, 80.0)}


def sig(color: int) -> np.ndarray:
    """A clothing signature: one dominant bin (16 = 12 hue + 4 grey bins)."""
    h = np.full(16, 0.02)
    h[color] = 1.0
    return h / h.sum()


def person(cx: float, cy: float = 240.0, scale: float = 1.0, score: float = 0.9,
           flip: bool = False, drop: tuple[str, ...] = (), color: int | None = 0) -> Candidate:
    kp, sc = {}, {}
    for part, (dx, dy) in PARTS.items():
        for side, sgn in (("right", -1.0), ("left", 1.0)):
            name = f"{('left' if side == 'right' else 'right') if flip else side}_{part}"
            kp[name] = (cx + sgn * dx * scale, cy + dy * scale)
            sc[name] = 0.0 if name in drop else score
    kp["head"], sc["head"] = (cx, cy - 140 * scale), score
    return Candidate(kp, sc, None if color is None else sig(color))


def test_acquires_largest_central_full_upper_body() -> None:
    lock = OperatorLock()
    cands = [person(100, scale=0.8), person(330, scale=1.0), person(560, scale=1.1)]
    assert lock.select(cands, W) == 1 and lock.reacquired and lock.last_decision == "acquire"
    # a person without wrists is never acquired, even if bigger
    lock2 = OperatorLock()
    assert lock2.select([person(320, scale=1.5, drop=("left_wrist", "right_wrist")), person(150)], W) == 1
    assert OperatorLock().select([person(320, drop=("left_elbow",))], W) is None


def test_keeps_operator_whatever_the_detector_order() -> None:
    lock = OperatorLock()
    rng = np.random.default_rng(0)
    for k in range(60):
        op, by = person(320 + 2 * np.sin(k / 5)), person(560 + 3 * k % 20, scale=1.2)  # bigger bystander
        cands = [op, by] if rng.random() < 0.5 else [by, op]
        i = lock.select(cands, W)
        assert i is not None and cands[i] is op
    assert lock.counts["acquire"] == 1


def test_label_flip_is_not_a_person_switch() -> None:
    lock = OperatorLock()
    lock.select([person(320)], W)
    assert lock.select([person(322, flip=True), person(560)], W) == 0  # L/R guard's job


def test_bystander_crossing_is_ambiguous_never_a_switch() -> None:
    lock = OperatorLock()
    lock.select([person(320), person(600)], W)
    decisions = []
    for x in range(600, 40, -40):  # bystander walks across, right in front of the operator
        cands = [person(x, scale=1.05), person(320)]
        i = lock.select(cands, W)
        decisions.append(lock.last_decision)
        assert i is None or i == 1  # the operator or nobody, never the bystander
    assert "ambiguous" in decisions and decisions[-1] == "track"


def _enrolled_lock(color: int = 0, x: float = 320) -> OperatorLock:
    lock = OperatorLock()
    for _ in range(lock.enroll_frames + 5):
        assert lock.select([person(x, color=color), person(560, color=5)], W) == 0
    assert lock.counts["acquire"] == 1 and lock._sig is not None
    return lock


def test_first_acquisition_is_flagged() -> None:
    lock = OperatorLock()
    assert lock.select([person(320)], W) == 0 and lock.reacquired and lock.last_decision == "acquire"
    assert lock.select([person(321)], W) == 0 and not lock.reacquired


def test_bystander_while_operator_absent_is_never_acquired() -> None:
    lock = _enrolled_lock()
    # operator leaves; a bystander (other clothes) is in view -- at the side, then
    # walking into the operator's spot, then standing exactly there, closer
    seq = [person(560, color=5)] * 20 + [person(x, color=5) for x in range(560, 300, -20)] + \
        [person(320, color=5)] * 20 + [person(320, scale=1.2, color=5)] * 10
    out = [lock.select([c], W) for c in seq]
    assert out == [None] * len(seq)
    assert lock.counts["reacquire"] == 0 and lock.counts["not_operator"] > 0
    # the operator comes back: re-acquired after reacq_confirm matching frames, flagged
    back = [lock.select([person(325, color=0), person(560, color=5)], W) for _ in range(lock.reacq_confirm)]
    assert back[:-1] == [None] * (lock.reacq_confirm - 1) and back[-1] == 0
    assert lock.reacquired and lock.last_decision == "reacquire"
    assert lock.select([person(326, color=0), person(560, color=5)], W) == 0 and not lock.reacquired


def test_operator_returning_elsewhere_or_resized_is_not_reacquired() -> None:
    lock = _enrolled_lock()
    for _ in range(7):
        lock.select([], W)  # gone
    # same clothes but far from where the operator was / much closer to the camera
    assert all(lock.select([person(30, color=0)], W) is None for _ in range(10))  # 1.8 torso scales away
    assert all(lock.select([person(320, scale=1.6, color=0)], W) is None for _ in range(10))
    assert lock.counts["reacquire"] == 0


def test_occluder_in_the_same_spot_is_lost_not_swapped() -> None:
    lock = _enrolled_lock()
    # another person steps in exactly in front of the operator (same image spot)
    out = [lock.select([person(320, scale=1.05, color=5)], W) for _ in range(20)]
    assert out == [None] * 20
    assert lock.counts["identity_step"] + lock.counts["identity_mismatch"] > 0
    assert lock.counts["reacquire"] == 0
    # a closer occluder in the same clothes is caught by the scale jump
    lock2 = _enrolled_lock()
    assert lock2.select([person(320, scale=1.4, color=0)], W) is None and lock2.last_decision == "scale_jump"
    # the operator reappears after the occluder left: re-acquired, flagged
    back = [lock.select([person(320, color=0)], W) for _ in range(lock.reacq_confirm)]
    assert back[-1] == 0 and lock.reacquired


def test_identity_unverifiable_is_never_reacquired() -> None:
    lock = _enrolled_lock()
    for _ in range(7):
        lock.select([], W)
    assert all(lock.select([person(320, color=None)], W) is None for _ in range(10))


def test_forget_starts_a_new_enrollment() -> None:
    lock = _enrolled_lock()
    lock.forget()
    assert lock.select([person(560, color=5)], W) == 0 and lock.last_decision == "acquire"


def test_torso_appearance_ignores_arms_and_is_deterministic() -> None:
    rgb = np.full((H, W, 3), 200, np.uint8)  # light grey background
    c = person(320)
    x0, x1 = 320 - 40, 320 + 40
    rgb[160:320, x0 - 20:x1 + 20] = (30, 60, 200)  # blue shirt (RGB)
    h1 = torso_appearance(rgb, c.keypoints_px, c.score)
    assert h1 is not None and np.isclose(h1.sum(), 1.0)
    assert np.array_equal(h1, torso_appearance(rgb.copy(), c.keypoints_px, c.score))
    # a bare forearm crossing the torso (skin colour along the right elbow -> wrist)
    kp = dict(c.keypoints_px)
    kp["right_elbow"], kp["right_wrist"] = (260.0, 240.0), (350.0, 230.0)
    sc = dict(c.score)
    arm = rgb.copy()
    for t in np.linspace(0, 1.4, 200):
        x, y = 260 + t * 90, 240 - t * 10
        arm[int(y) - 8:int(y) + 8, int(x) - 8:int(x) + 8] = (220, 170, 140)
    h2 = torso_appearance(arm, kp, sc)
    assert h2 is not None and appearance_distance(h1, h2) < 0.1
    red = rgb.copy()
    red[160:320, x0 - 20:x1 + 20] = (200, 30, 30)
    assert appearance_distance(h1, torso_appearance(red, c.keypoints_px, c.score)) > 0.9
    no_sh = dict(c.score, left_shoulder=0.1)
    assert torso_appearance(rgb, c.keypoints_px, no_sh) is None


def test_scale_uses_torso_for_side_view() -> None:
    lock = OperatorLock()
    side_on = person(320)
    for n in ("left_shoulder", "right_shoulder"):  # shoulders collapse in a side view
        x, y = side_on.keypoints_px[n]
        side_on.keypoints_px[n] = (320 + (x - 320) * 0.1, y)
    for n in ("left_elbow", "right_elbow", "left_wrist", "right_wrist"):
        side_on.score[n] = 0.9
    assert lock.select([side_on], W) == 0
    moved = person(330)
    for n in ("left_shoulder", "right_shoulder"):
        x, y = moved.keypoints_px[n]
        moved.keypoints_px[n] = (330 + (x - 330) * 0.1, y)
    assert lock.select([moved], W) == 0  # 10 px move << torso scale (160 px)


# ------------------------------------------------------------------ backends
def _coco(c: Candidate) -> tuple[np.ndarray, np.ndarray]:
    k, s = np.zeros((17, 2)), np.zeros(17)
    for i, n in RTMPoseBodyBackend._COCO_TO_NAME.items():
        k[i] = c.keypoints_px[n]
        s[i] = c.score[n]
    return k, s


def paint(rgb: np.ndarray, c: Candidate, color: tuple[int, int, int]) -> None:
    """Fill the person's shoulder-hip box with a shirt colour."""
    xs = [c.keypoints_px[n][0] for n in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")]
    ys = [c.keypoints_px[n][1] for n in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")]
    rgb[int(min(ys)):int(max(ys)), int(min(xs)):int(max(xs))] = color


def test_rtmpose_backend_tracks_operator_and_resets_on_reacquisition() -> None:
    be = RTMPoseBodyBackend(min_visibility=0.3, depth_max_m=4.0)
    op_c, by_c = person(320), person(560, scale=1.2)
    blue, red = (30, 60, 200), (200, 30, 30)
    frames = []
    for k in range(40):  # operator (blue) + bystander (red), detector order alternating
        rgb = np.full((H, W, 3), 128, np.uint8)
        paint(rgb, op_c, blue)
        paint(rgb, by_c, red)
        frames.append(([by_c, op_c] if k % 2 else [op_c, by_c], rgb))
    for _ in range(12):  # operator leaves; the bystander stays
        rgb = np.full((H, W, 3), 128, np.uint8)
        paint(rgb, by_c, red)
        frames.append(([by_c], rgb))
    for _ in range(6):  # operator returns
        rgb = np.full((H, W, 3), 128, np.uint8)
        paint(rgb, op_c, blue)
        paint(rgb, by_c, red)
        frames.append(([op_c, by_c], rgb))

    calls = iter(frames)

    def body(_bgr: Any) -> Any:
        ps = [_coco(c) for c in next(calls)[0]]
        return np.stack([p[0] for p in ps]), np.stack([p[1] for p in ps])

    be._body = body
    xs, flags, tm = [], [], []
    for k, (_, rgb) in enumerate(frames):
        raw = be.detect_2d(rgb, k)
        xs.append(None if raw is None else raw.keypoints_px["left_shoulder"][0])
        flags.append(None if raw is None else raw.reacquired)
        tm.append(be._tmedian)  # keep the objects alive: identity, not id() reuse
    assert xs[:40] == [380.0] * 40 and flags[0] is True and not any(flags[1:40])
    assert xs[40:56] == [None] * 16  # the bystander is never acquired
    assert xs[56] == 380.0 and flags[56] is True and xs[57] == 380.0 and flags[57] is False
    assert tm[56] is not tm[39]  # depth-lift temporal state rebuilt on re-acquisition
    assert all(t is tm[0] for t in tm[1:56])  # ...and kept until then


def test_mediapipe_backend_selects_operator_among_poses(monkeypatch: Any) -> None:
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mediapipe_module())

    def lms(c: Candidate) -> list:
        out = [SimpleNamespace(x=0.0, y=0.0, visibility=0.0) for _ in range(33)]
        for idx, n in MediaPipeBodyBackend._LANDMARK_TO_NAME.items():
            x, y = c.keypoints_px[n]
            out[idx] = SimpleNamespace(x=x / W, y=y / H, visibility=c.score[n])
        return out

    class Fake:
        def __init__(self) -> None:
            self.k = 0

        def detect_for_video(self, image: Any, ts: int) -> Any:
            op, by = lms(person(320)), lms(person(560, scale=1.2))
            poses = [by, op] if self.k % 2 else [op, by]
            self.k += 1
            world = [[SimpleNamespace(x=i * 0.001, y=0.0, z=0.0) for i in range(33)] for _ in poses]
            if self.k % 2 == 0:  # tag the operator's world landmarks
                world[1] = [SimpleNamespace(x=9.0, y=0.0, z=0.0)] * 33
            else:
                world[0] = [SimpleNamespace(x=9.0, y=0.0, z=0.0)] * 33
            return SimpleNamespace(pose_landmarks=poses, pose_world_landmarks=world)

    be = MediaPipeBodyBackend("unused.task", min_visibility=0.3, use_world_landmarks=True)
    be._landmarker = Fake()
    rgb = np.full((H, W, 3), 128, np.uint8)
    paint(rgb, person(320), (30, 60, 200))
    paint(rgb, person(560, scale=1.2), (200, 30, 30))
    for k in range(6):
        raw = be.detect_2d(rgb, k)
        assert raw.keypoints_px["left_shoulder"][0] == 380.0
        assert raw.world_xyz["left_shoulder"][0] == 9.0  # world landmarks of the SAME person
        assert raw.reacquired is (k == 0)
        det = be.lift(raw, None)
        assert det.reacquired is (k == 0)  # carried to BodyDetection (-> operator_reacquired)


def test_pipeline_resets_lr_guard_and_hands_on_reacquisition() -> None:
    from itu_sidecar import protocol as P
    from itu_sidecar.connection import InFrame
    from itu_sidecar.pipeline import PipelineEngine
    from tracker.body_backend import Raw2D

    class Body:
        _min_visibility = 0.5

        def __init__(self) -> None:
            self.k = 0

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def detect_2d(self, rgb: Any, ts: int) -> Any:
            c = person(320)
            self.k += 1
            return Raw2D(c.keypoints_px, c.score, (W, H), reacquired=(self.k == 3))

    class Hand:
        def __init__(self) -> None:
            self.resets = 0

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def reset(self) -> None:
            self.resets += 1

        def detect(self, rgb: Any, ts: int, wrists: dict) -> list:
            return []

    hand = Hand()
    eng = PipelineEngine(Body(), hand, body_kind="pixel2d", body_backend="fake")
    resets = []
    orig = eng.lr_guard.reset
    eng.lr_guard.reset = lambda: (resets.append(1), orig())[1]
    for k in range(5):
        eng.infer(InFrame(P.FrameHeader(k, k * 33_000_000, 8, 4, 24), bytes(8 * 4 * 3), k))
    assert eng.reacquisitions == 1 and resets == [1] and hand.resets == 1


# ------------------------------------------------------------ world3d self-consistency gate
def _w3d_case(fore3d: tuple[float, float, float], fore_px: tuple[float, float] = (0.0, 120.0)) -> tuple[Any, Any]:
    """2D: shoulders 200 px apart (= 0.4 m in 3D -> 500 px/m); left upper arm
    straight down 125 px (0.25 m); left forearm ``fore_px``; 3D left forearm ``fore3d``."""
    kp2 = {"left_shoulder": (420.0, 200.0), "right_shoulder": (220.0, 200.0),
           "left_elbow": (420.0, 325.0), "right_elbow": (220.0, 325.0)}
    kp2["left_wrist"] = (420.0 + fore_px[0], 325.0 + fore_px[1])
    kp2["right_wrist"] = (220.0, 445.0)
    kp3 = {"left_shoulder": np.array([0.2, -0.5, 0.0]), "right_shoulder": np.array([-0.2, -0.5, 0.0]),
           "left_elbow": np.array([0.2, -0.25, 0.0]), "right_elbow": np.array([-0.2, -0.25, 0.0]),
           "right_wrist": np.array([-0.2, -0.01, 0.0])}
    kp3["left_wrist"] = kp3["left_elbow"] + np.array(fore3d)
    raw = SimpleNamespace(keypoints_px=kp2)
    det = SimpleNamespace(keypoints=kp3, confidence={n: 0.9 for n in kp3})
    return raw, det


def test_world3d_consistency_gate() -> None:
    from itu_sidecar.pipeline import world3d_arm_inconsistency as gate

    raw, det = _w3d_case((0.0, 0.24, 0.0))           # consistent: 120 px <-> 0.24 m in-plane
    assert gate(raw, det) == {}
    raw, det = _w3d_case((0.0, 0.24, 0.20))          # longer in 3D (depth) is fine
    assert gate(raw, det) == {}
    raw, det = _w3d_case((0.0, 0.12, 0.0))           # 3D 0.12 m < 0.8 x 0.24 m implied by 2D
    assert "left" in gate(raw, det) and "right" not in gate(raw, det)
    raw, det = _w3d_case((0.17, 0.17, 0.0))          # 45 deg in-plane disagreement
    assert "direction" in gate(raw, det)["left"]
    raw, det = _w3d_case((0.17, 0.17, 0.0), fore_px=(0.0, 20.0))  # 2D too short to judge direction
    assert gate(raw, det) == {}
    raw, det = _w3d_case((0.0, 0.12, 0.0))
    det.confidence["left_wrist"] = 0.0               # already rejected: not judged
    assert gate(raw, det) == {}
    raw, det = _w3d_case((0.0, 0.12, 0.0))
    det.keypoints["right_shoulder"] = np.array([0.15, -0.5, 0.0])  # 3D shoulders 5 cm: side view
    assert gate(raw, det) == {}


def test_pipeline_world3d_gate_zeroes_arm_confidence() -> None:
    from itu_sidecar import adapters
    from itu_sidecar import protocol as P
    from itu_sidecar.connection import InFrame
    from itu_sidecar.pipeline import PipelineEngine
    from tracker.body_backend import BodyDetection, Raw2D

    raw0, det0 = _w3d_case((0.0, 0.12, 0.0))

    class Body:
        _min_visibility = 0.5

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def detect_2d(self, rgb: Any, ts: int) -> Any:
            return Raw2D(dict(raw0.keypoints_px), {n: 0.9 for n in raw0.keypoints_px}, (W, H))

        def lift(self, raw: Any, depth: Any) -> Any:
            return BodyDetection({k: v.copy() for k, v in det0.keypoints.items()}, dict(det0.confidence))

    for enabled, want in ((True, 0.0), (False, 0.9)):
        eng = PipelineEngine(Body(), None, body_kind="world3d_hip", body_backend="fake",
                             world3d_consistency=enabled)
        res = eng.infer(InFrame(P.FrameHeader(1, 0, 8, 4, 24), bytes(8 * 4 * 3), 1))
        adapters.validate(res)
        c = res["body"]["confidence"]
        assert c["left_elbow"] == want and c["left_wrist"] == want and c["right_wrist"] == 0.9
        assert c["left_shoulder"] == 0.9
    assert eng.world3d_rejects == {"left": 0, "right": 0}


def test_mediapipe_defaults_one_pose_with_lock() -> None:
    be = MediaPipeBodyBackend("unused.task")
    assert be._num_poses == 1 and be.operator_lock is not None
    # with one pose the lock still refuses a different person in MediaPipe's single output
    lock = be.operator_lock
    lock.select([person(320)], W)
    assert lock.select([person(560)], W) is None and lock.last_decision == "outside_gate"


# ------------------------------------------------- operator_reacquired plumbing
def test_result_body_carries_operator_reacquired() -> None:
    import pytest

    from itu_sidecar import adapters
    from itu_sidecar import protocol as P
    from tracker.body_backend import Raw2D

    c = person(320)
    for flag in (True, False):
        raw = Raw2D(c.keypoints_px, c.score, (W, H), reacquired=flag)
        res = adapters.result(1, 0, 1.0, adapters.body_pixel2d(raw))
        adapters.validate(res)
        assert res["body"]["operator_reacquired"] is flag
    assert P.PROTO_MINOR >= 1
    bad = adapters.result(1, 0, 1.0, dict(adapters.body_pixel2d(raw), operator_reacquired=1))
    with pytest.raises(P.IpcError):
        adapters.validate(bad)


def test_realsense_tracker_sets_flag_and_resets_hands() -> None:
    from tracker.body_backend import BodyDetection
    from tracker.realsense_tracker import RealSenseTracker

    class Frame:
        def __init__(self, data: np.ndarray) -> None:
            self.data = data

        def __bool__(self) -> bool:
            return True

        def get_data(self) -> np.ndarray:
            return self.data

        def get_timestamp(self) -> float:
            return 1000.0

    class FS:
        def get_color_frame(self) -> Frame:
            return Frame(np.zeros((H, W, 3), np.uint8))

        def get_depth_frame(self) -> Frame:
            return Frame(np.zeros((H, W), np.uint16))

    class Pipe:
        def wait_for_frames(self, timeout_ms: int) -> FS:
            return FS()

    class Body:
        def __init__(self) -> None:
            self.k = 0

        def detect(self, rgb: Any, ts: int, depth: Any) -> BodyDetection:
            self.k += 1
            return BodyDetection({"left_shoulder": np.zeros(3)}, {"left_shoulder": 1.0},
                                 wrist_image_xy={}, reacquired=self.k in (1, 4))

    class Hand:
        resets = 0

        def reset(self) -> None:
            Hand.resets += 1

    trk = RealSenseTracker(body_backend=Body(), hand_backend=Hand())
    trk._rs_pipeline, trk._rs_align = Pipe(), SimpleNamespace(process=lambda f: f)
    flags = [trk._process_one().operator_reacquired for _ in range(5)]
    assert flags == [True, False, False, True, False] and Hand.resets == 2


# ------------------------------------- operator_reacquired is sticky until delivered
def test_sidecar_carries_reacquired_to_the_next_body() -> None:
    from itu_sidecar import adapters
    from itu_sidecar import protocol as P
    from itu_sidecar.connection import InFrame
    from itu_sidecar.pipeline import PipelineEngine
    from tracker.body_backend import BodyDetection, Raw2D

    c = person(320)

    class Body:
        _min_visibility = 0.5

        def __init__(self) -> None:
            self.k = 0

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def detect_2d(self, rgb: Any, ts: int) -> Any:
            self.k += 1
            return Raw2D(dict(c.keypoints_px), dict(c.score), (W, H), reacquired=self.k in (1, 5))

        def lift(self, raw: Any, depth: Any) -> Any:
            if self.k == 1:
                raise RuntimeError("lift failed on the acquiring frame")
            kp = {n: np.array([x / 1000.0, y / 1000.0, 0.0]) for n, (x, y) in raw.keypoints_px.items()}
            return BodyDetection(kp, dict(raw.score), reacquired=raw.reacquired)

    eng = PipelineEngine(Body(), None, body_kind="world3d_hip", body_backend="fake")
    real_apply = eng.lr_guard.apply
    eng.lr_guard.apply = lambda raw: None if eng.body.k == 5 else real_apply(raw)  # guard rejects frame 5
    out = []
    for k in range(8):
        res = eng.infer(InFrame(P.FrameHeader(k, k * 33_000_000, 8, 4, 24), bytes(8 * 4 * 3), k))
        adapters.validate(res)
        out.append((res["status"], None if res["body"] is None else res["body"]["operator_reacquired"]))
    assert out == [("error", None), ("ok", True), ("ok", False), ("ok", False),
                   ("no_body", None), ("ok", True), ("ok", False), ("ok", False)]


def test_realsense_tracker_flag_survives_an_unread_slot() -> None:
    from core.types import SkeletonFrame
    from tracker.realsense_tracker import RealSenseTracker

    def frame(t: float, flag: bool) -> SkeletonFrame:
        f = SkeletonFrame(timestamp=t, keypoints={}, confidence={})
        f.operator_reacquired = flag
        return f

    trk = RealSenseTracker()
    trk._publish(frame(1.0, True))
    trk._publish(frame(2.0, False))  # replaced before any reader took the flagged frame
    trk._publish(frame(3.0, False))
    got = trk.latest()
    assert got.timestamp == 3.0 and got.operator_reacquired
    trk._publish(frame(4.0, False))  # delivered: no longer sticky
    assert trk.latest().operator_reacquired is False
    trk._publish(frame(5.0, True))
    assert trk.latest().operator_reacquired  # read directly
    trk._publish(frame(6.0, False))
    assert trk.latest().operator_reacquired is False
