"""Numerical task-space inverse kinematics (MuJoCo damped least squares).

Replaces the closed-form Yi-2012 analytic IK with the approach the recent
literature converges on (Ryan 2025 / OmniDP 2026 / MIRROR 2026; Jiang 2025's
joint+Cartesian blend): solve joint angles on the *actual robot model* so the
arm reaches task targets. We drive BOTH the elbow and the wrist body to target
positions — matching the operator's upper-arm AND forearm directions at once.
This removes the 3-DOF analytic IK's bent-arm ambiguity (it could not satisfy
upper-arm direction and wrist position simultaneously).

Model-agnostic: works on any MuJoCo model (MJCF or a loaded URDF) given the
arm's joint names + shoulder/elbow/wrist body names. Jacobians come from
``mujoco.mj_jacBody`` so no kinematics are hard-coded — drop in a real URDF and
it adapts.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray


class ArmPositionIK:
    """Damped-least-squares IK driving one arm's elbow + wrist bodies to targets.

    Parameters
    ----------
    model:
        A ``mujoco.MjModel``.
    joint_names:
        Arm joints to actuate for the position task, base→tip. Typically the 4
        that move the wrist: shoulder pitch/roll/yaw + elbow. (Wrist twist/pitch
        are distal to the wrist body origin and don't change its position.)
    shoulder_body / elbow_body / wrist_body:
        Body names whose origins are the shoulder, elbow, and wrist (hand) points.
    damping:
        DLS Levenberg damping λ (m). Larger = more stable near singularities,
        slower convergence.
    max_iters, pos_tol, step_clip:
        Iteration budget, convergence tolerance (m), and per-iter joint step cap.
    """

    def __init__(
        self,
        model: Any,
        joint_names: list[str],
        shoulder_body: str,
        elbow_body: str,
        wrist_body: str,
        damping: float = 0.08,
        max_iters: int = 16,
        pos_tol: float = 2e-3,
        step_clip: float = 0.35,
        joint_limits: dict[str, tuple[float, float]] | None = None,
    ) -> None:
        import mujoco

        self._mj = mujoco
        self.model = model
        jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in joint_names]
        if any(j < 0 for j in jids):
            missing = [n for n, j in zip(joint_names, jids) if j < 0]
            raise ValueError(f"joints not found in model: {missing}")
        self.joint_names = list(joint_names)
        self.qadr = np.array([model.jnt_qposadr[j] for j in jids], dtype=int)
        self.dof = np.array([model.jnt_dofadr[j] for j in jids], dtype=int)
        lo, hi = [], []
        for j in jids:
            if bool(model.jnt_limited[j]):
                lo.append(float(model.jnt_range[j, 0])); hi.append(float(model.jnt_range[j, 1]))
            else:
                lo.append(-np.inf); hi.append(np.inf)
        self.lo = np.array(lo); self.hi = np.array(hi)
        # Dedicated joint-limit config (robot.joint_limits) overrides the model's
        # jnt_range so limits track the real robot independent of placeholder
        # model dims. Matched by full ("r_elbow_joint") or canonical ("r_elbow").
        if joint_limits:
            for i, n in enumerate(self.joint_names):
                canon = n[:-6] if n.endswith("_joint") else n
                lim = joint_limits.get(n, joint_limits.get(canon))
                if lim is not None:
                    self.lo[i] = float(lim[0]); self.hi[i] = float(lim[1])
        self.sb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, shoulder_body)
        self.eb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, elbow_body)
        self.wb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, wrist_body)
        if min(self.sb, self.eb, self.wb) < 0:
            raise ValueError("shoulder/elbow/wrist body not found in model")
        self.damping = damping
        self.max_iters = max_iters
        self.pos_tol = pos_tol
        self.step_clip = step_clip
        # Outcome of the last solve(): "converged" (|e| < pos_tol), "stationary"
        # (closest reachable under the joint limits; target out of reach) or
        # "max_iters" (budget exhausted while still moving); and the number of
        # DLS iterations it took. Diagnostics only (not used by the control path).
        self.last_status = "converged"
        self.last_iters = 0

    # Stall escape (see solve): a projected elbow-task gradient |J_eᵀ e_e| below
    # STALL_GRAD (m²/rad) while |e_e| > pos_tol is a stationary point of the
    # upper arm away from its target.
    STALL_GRAD = 1e-6
    # ... and only when the elbow is really away from its target: |e_e| > STALL_ERR.
    # Below it (keypoint noise around a hanging arm, ~4 mm at 1 deg) the nudge
    # kicked every joint by 0.1 rad each frame and the redundant yaw random-
    # walked (B4b numik hanging: 8.9 / 6.6 deg excursion); 1 cm ~ 2.3 deg of a
    # 0.25 m upper arm, below the B4a 5 deg lag-tolerant error budget.
    STALL_ERR = 0.01
    STALL_NUDGE = 0.1  # rad, applied to every IK joint, at most once per solve
    # Max |Δq| (rad) of an iteration below which the solve has stopped moving:
    # last_status "stationary" = the closest reachable pose under the limits.
    STATIONARY_STEP = 1e-5

    def _shoulder_at_limit(self, q: NDArray[np.float64]) -> bool:
        """Any joint but the last (the elbow) at its lower/upper limit."""
        return bool(np.any(q[:-1] <= self.lo[:-1]) or np.any(q[:-1] >= self.hi[:-1]))

    def _stalled(self, grad: NDArray[np.float64], q: NDArray[np.float64]) -> bool:
        """|Jᵀe| ~ 0 after dropping components that push into an active limit."""
        g = np.where(((q <= self.lo) & (grad < 0.0)) | ((q >= self.hi) & (grad > 0.0)), 0.0, grad)
        return float(np.linalg.norm(g)) < self.STALL_GRAD

    def body_pos(self, data: Any, which: str) -> NDArray[np.float64]:
        bid = {"shoulder": self.sb, "elbow": self.eb, "wrist": self.wb}[which]
        return np.array(data.xpos[bid], dtype=np.float64)

    def solve(
        self,
        data: Any,
        elbow_target: NDArray[np.float64],
        wrist_target: NDArray[np.float64],
    ) -> dict[str, float]:
        """Iterate DLS from the current ``data.qpos`` (warm start) toward targets.

        Mutates ``data.qpos`` for the arm joints and returns {joint_name: angle}.
        Warm-starting from the previous frame's solution gives temporal smoothness
        and resolves redundancy implicitly (stays near the last pose).
        """
        mj = self._mj
        nv = self.model.nv
        jp = np.zeros((3, nv))
        I6 = np.eye(6)
        nudged = False
        status = "max_iters"
        iters = 0
        for _ in range(self.max_iters):
            mj.mj_forward(self.model, data)
            pe = data.xpos[self.eb]
            pw = data.xpos[self.wb]
            err = np.concatenate([elbow_target - pe, wrist_target - pw])
            if float(np.linalg.norm(err)) < self.pos_tol:
                status = "converged"
                break
            iters += 1
            mj.mj_jacBody(self.model, data, jp, None, self.eb)
            je = jp[:, self.dof].copy()
            mj.mj_jacBody(self.model, data, jp, None, self.wb)
            jw = jp[:, self.dof].copy()
            jac = np.vstack([je, jw])  # 6 x n
            q_now = data.qpos[self.qadr].copy()
            if (
                not nudged
                and float(np.linalg.norm(err[:3])) > max(self.pos_tol, self.STALL_ERR)
                and not self._shoulder_at_limit(q_now)
                and self._stalled(je.T @ err[:3], q_now)
            ):
                # The upper arm is stuck at a stationary point that is not its
                # target, e.g. hanging at q = 0 with a straight forward/back
                # target: the rotation axis that would swing it does not exist
                # there (J_elbowᵀ e_elbow = 0; the full gradient may only bend
                # the forearm into a local minimum). DLS cannot leave it; step
                # every joint by +STALL_NUDGE (clamped to its limits) once per
                # solve. Deterministic (no RNG), so replays stay reproducible.
                # Not when a shoulder joint (every joint but the last, the
                # elbow, which does not move the elbow point) sits at a limit:
                # that is a constrained optimum of an out-of-reach target (e.g.
                # overhead, roll at its limit), and nudging it every frame only
                # made the solve run out its iteration budget.
                nudged = True
                data.qpos[self.qadr] = np.clip(q_now + self.STALL_NUDGE, self.lo, self.hi)
                continue
            # dq = Jᵀ (J Jᵀ + λ²I)⁻¹ e
            dq = jac.T @ np.linalg.solve(jac @ jac.T + (self.damping ** 2) * I6, err)
            dq = np.clip(dq, -self.step_clip, self.step_clip)
            q = np.clip(q_now + dq, self.lo, self.hi)
            data.qpos[self.qadr] = q
            if float(np.max(np.abs(q - q_now))) < self.STATIONARY_STEP:
                # No joint moves any more: the closest reachable configuration
                # under the joint limits (target out of reach) -> stop.
                status = "stationary"
                break
        # Final command clamp — guarantee the returned/applied angles are within
        # [lo, hi] even if the loop converged before an update this call.
        data.qpos[self.qadr] = np.clip(data.qpos[self.qadr], self.lo, self.hi)
        mj.mj_forward(self.model, data)
        self.last_status = status
        self.last_iters = iters
        return {n: float(data.qpos[a]) for n, a in zip(self.joint_names, self.qadr)}
