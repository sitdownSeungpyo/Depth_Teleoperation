"""WP1 §2: episode boundary state machine, every event (pure, no I/O)."""

from __future__ import annotations

import dataclasses

import pytest

from recorder.episode import EpisodeStateMachine, Tick

OK = Tick(t=0.0, stage="cmd", deadman=True, estopped=False, hold_latched=None,
          collision_held=(), calibrated=True)


def at(t: float, **kw: object) -> Tick:
    return dataclasses.replace(OK, t=t, **kw)


def started(auto: bool = True, limit: float = 1.0) -> EpisodeStateMachine:
    m = EpisodeStateMachine(collision_hold_abort_s=limit, auto_arm=auto)
    if not auto:
        m.toggle()
    b = m.update(at(0.0))
    assert b is not None and b.kind == "start" and m.active
    return m


def test_not_armed_never_starts() -> None:
    m = EpisodeStateMachine(auto_arm=False)
    assert m.update(at(0.0)) is None and not m.active


@pytest.mark.parametrize("change", [
    {"stage": "calib"}, {"stage": "no_body"}, {"stage": None}, {"deadman": False},
    {"estopped": True}, {"hold_latched": "source lost"}, {"calibrated": False},
    {"reacquired": True}, {"ramping": True},
])
def test_every_start_condition_is_required(change: dict[str, object]) -> None:
    m = EpisodeStateMachine(auto_arm=True)
    assert m.update(at(0.0, **change)) is None and not m.active and m.armed
    b = m.update(at(0.1))
    assert b is not None and (b.kind, b.t, b.reason) == ("start", 0.1, "auto")


def test_key_arm_starts_once_and_needs_the_key_again() -> None:
    m = EpisodeStateMachine(auto_arm=False)
    m.toggle()
    b = m.update(at(0.0))
    assert b is not None and b.reason == "operator_key"
    m.toggle()  # stop key
    end = m.update(at(1.0))
    assert end is not None and (end.outcome, end.reason) == ("ended", "operator_stop")
    assert m.update(at(2.0)) is None and not m.armed  # needs the key again


def test_toggle_while_armed_cancels() -> None:
    m = EpisodeStateMachine(auto_arm=False)
    m.toggle()
    m.toggle()
    assert m.update(at(0.0)) is None and not m.armed


def test_auto_rearms_after_an_end() -> None:
    m = started(auto=True)
    assert m.update(at(1.0, deadman=False)) is not None
    assert m.armed
    b = m.update(at(2.0))
    assert b is not None and b.kind == "start"


@pytest.mark.parametrize(("change", "outcome", "reason"), [
    ({"deadman": False}, "ended", "deadman_released"),
    ({"estopped": True}, "aborted", "estop"),
    ({"hold_latched": "operator re-acquired"}, "aborted", "hold: operator re-acquired"),
    ({"stage": "source_lost"}, "aborted", "source_lost"),
    ({"reacquired": True, "hold_latched": "operator re-acquired"}, "aborted",
     "operator_reacquired"),
    ({"estopped": True, "deadman": False}, "aborted", "estop"),  # abort wins over end
    ({"ramping": True}, "aborted", "ramping"),
    ({"ramping": True, "deadman": False}, "aborted", "ramping"),
])
def test_end_and_abort_reasons(change: dict[str, object], outcome: str, reason: str) -> None:
    m = started()
    b = m.update(at(1.0, **change))
    assert b is not None and (b.kind, b.outcome, b.reason) == ("end", outcome, reason)
    assert not m.active


def test_stage_changes_inside_an_episode_do_not_end_it() -> None:
    m = started()
    for k, stage in enumerate(("no_body", "align_err", "nan_hold", "no_arms", None, "cmd")):
        assert m.update(at(0.1 * (k + 1), stage=stage)) is None
    assert m.active


def test_collision_hold_aborts_only_after_the_limit() -> None:
    m = started(limit=1.0)
    held = ("right",)
    assert m.update(at(1.0, collision_held=held)) is None
    assert m.update(at(1.9, collision_held=held)) is None
    assert m.update(at(2.0, collision_held=())) is None  # released: timer restarts
    assert m.update(at(2.1, collision_held=held)) is None
    assert m.update(at(3.1, collision_held=held)) is None  # exactly 1.0 s: not yet
    b = m.update(at(3.2, collision_held=held))
    assert b is not None and (b.outcome, b.reason) == ("aborted", "collision_hold")


def test_force_end() -> None:
    m = started()
    b = m.force_end(5.0, "ended", "shutdown")
    assert b is not None and (b.t, b.reason) == (5.0, "shutdown") and not m.active
    assert m.force_end(6.0, "ended", "shutdown") is None


def test_invalid_limit_refused() -> None:
    with pytest.raises(ValueError, match="collision_hold_abort_s"):
        EpisodeStateMachine(collision_hold_abort_s=0.0)
