"""Checks of the Square failure-mode rules (franka_il.failure_modes, D14).

The rule tests use synthetic traces and the frozen thresholds file, so they need no simulator.
The last test replays one demo and needs the dataset:
    apptainer exec --cleanenv --env HF_HUB_OFFLINE=1 $SIF python3 -m pytest -q tests/test_failure_modes.py
    (add --env SQUARE_RESET_DATASET=/path/to/low_dim_v15.hdf5 and bind it for the replay test)
"""

import json
import os

import numpy as np
import pytest

from franka_il.failure_modes import (
    THRESHOLDS_PATH, carried_mask, classify, episode_facts, held_mask, load_thresholds,
)

T = load_thresholds()
STEPS = 120
REST, CARRY = 0.01, 0.15  # nut centre height above the table: resting, carried


def trace(z, grasp, peg_xy, *, low=None, peg_top_w=None, axis_uv=None, contact=None, success=False):
    """A synthetic per-step trace; scalars are broadcast over all steps. Gripper contact
    defaults to the two-pad grasp."""
    full = lambda v, dtype=float: np.broadcast_to(np.asarray(v, dtype), (STEPS,)).copy()
    z = full(z)
    low = z - 0.01 if low is None else full(low)
    w = (0.13 - z) if peg_top_w is None else full(peg_top_w)
    axis_uv = full(peg_xy) if axis_uv is None else full(axis_uv)  # flat nut: axis offset = xy
    out = {
        "nut_z": z, "nut_low_z": low, "peg_xy": full(peg_xy), "tilt_deg": full(0.0),
        "yaw_err_deg": full(0.0), "eef_nut": full(0.3), "grasp": full(grasp, bool),
        "contact": full(grasp if contact is None else contact, bool),
        "success": full(False, bool),
        "peg_top": np.stack([np.zeros(STEPS), np.zeros(STEPS), w], axis=1),
        "axis_uv": np.stack([full(axis_uv), np.zeros(STEPS)], axis=1),
    }
    out["success"][-1] = success
    return out


def carried_then(final_z, final_xy, *, release_z=0.10, release_tilt=0.0, eef=0.3, **kw):
    """Carry the nut from step 10 to 59 towards the peg, then let it settle as given."""
    z = np.full(STEPS, REST)
    z[10:60] = CARRY
    z[55:60] = release_z  # lowered onto the peg before letting go
    z[60:] = final_z
    grasp = np.zeros(STEPS, bool)
    grasp[10:60] = True
    xy = np.full(STEPS, 0.3)
    xy[40:60] = 0.005
    xy[60:] = final_xy
    tr = trace(z, grasp, xy, **kw)
    tr["tilt_deg"][55:60] = release_tilt
    tr["eef_nut"][60:] = eef
    return tr


def gripper(open_from=None):
    """Gripper commands: closed throughout, or opened from step ``open_from`` on."""
    actions = np.zeros((STEPS - 1, 7))
    actions[:, -1] = 1.0
    if open_from is not None:
        actions[open_from:, -1] = -1.0
    return actions


def result(tr, actions=None):
    facts = episode_facts(tr, T, actions)
    return {**facts, **classify(facts, T)}


def test_thresholds_file_records_rules_and_dataset():
    data = json.loads(THRESHOLDS_PATH.read_text())
    assert len(data["dataset"]["sha256"]) == 64 and data["dataset"]["n_demos"] == 180
    assert all(entry["rule"] for entry in data["thresholds"].values())
    assert all(check["pass"] for check in data["checks"].values())
    assert data["demo_stats"]["release_near_peg"]["last"]["n"] == 180
    release = data["demo_stats"]["release_near_peg"]["last"]
    assert T["release_height_max"] == pytest.approx(release["height"]["p95"])
    assert T["release_tilt_max"] == pytest.approx(release["tilt_deg"]["p95"])


def short_lift():
    z = np.full(STEPS, REST)
    z[20:20 + int(T["min_hold_steps"]) - 1] = 0.06
    return trace(z, z > REST, 0.3)


def test_short_lift_is_grasp_stage_and_slip_needs_closed_gripper():
    tr = short_lift()
    assert not held_mask(tr, T).any()
    assert result(tr)["stage"] == "grasp" and result(tr)["slip"] is None  # no actions
    assert result(tr, gripper())["slip"] is True
    assert result(tr, gripper(open_from=25))["slip"] is False


def test_spawn_drop_is_not_a_hold():
    z = np.full(STEPS, REST)
    z[: int(T["settle_steps"])] = 0.07
    r = result(trace(z, True, 0.3), gripper())
    assert r["stage"] == "grasp" and r["slip"] is None  # never lifted in the fingers


def test_success_wins():
    assert result(carried_then(REST, 0.003, success=True))["stage"] == "success"


def test_transport_loss_away_from_peg():
    z = np.full(STEPS, REST)
    z[10:50] = CARRY
    grasp = np.zeros(STEPS, bool)
    grasp[10:50] = True
    tr = trace(z, grasp, 0.3)
    assert result(tr)["stage"] == "transport"
    assert result(tr, gripper())["slip"] is True
    assert result(tr, gripper(open_from=47))["slip"] is False


def test_still_carried_away_from_peg_is_transport():
    z = np.full(STEPS, REST)
    z[10:] = CARRY
    r = result(trace(z, np.arange(STEPS) >= 10, 0.3))
    assert r["stage"] == "transport" and r["n_releases_near_peg"] == 0


def test_place_clean_release_has_no_cause():
    # Released low, centred and level, but the nut ends beside the peg: place, no tag fires.
    r = result(carried_then(REST, 0.09))
    assert r["stage"] == "place"
    assert r["last_release_near_peg"]["step"] == 59
    assert r["last_release_near_peg"]["xy"] == pytest.approx(0.005)
    assert (r["no_release"], r["high_release"], r["misaligned_release"]) == (False, False, False)


def test_place_high_and_tilted_release_on_peg_top():
    r = result(carried_then(0.14, 0.01, low=0.13, peg_top_w=-0.01, release_z=0.15, release_tilt=30.0))
    assert r["stage"] == "place"
    assert r["high_release"] is True and r["misaligned_release"] is True
    assert r["misaligned_by"] == "tilt" and r["slip"] is None


def test_threaded_then_pulled_out_is_insert():
    # Threaded at success height for 20 steps after the release, then lifted off the peg and
    # dropped beside it: the furthest stage reached (insert) counts, not the final state.
    tr = carried_then(REST, 0.003)
    tr["peg_xy"][80:] = tr["axis_uv"][80:, 0] = 0.09
    r = result(tr)
    assert r["stage"] == "insert" and r["ever_threaded"] and r["unthreaded_after_threading"]
    assert (r["first_threaded_step"], r["last_threaded_step"]) == (55, 79)  # lowered at 55
    assert r["ever_seated"] and not r["final_threaded"]


def test_brief_threading_stays_place():
    tr = carried_then(REST, 0.09, release_z=0.15)  # released above the peg top
    tr["peg_xy"][60:60 + int(T["min_hold_steps"]) - 1] = 0.003
    tr["axis_uv"][60:60 + int(T["min_hold_steps"]) - 1, 0] = 0.003
    r = result(tr)
    assert r["stage"] == "place" and not r["ever_threaded"] and r["longest_threaded_run"] > 0


def test_first_release_tags_survive_a_retry():
    # First release high and tilted on the peg top, second release clean: the first_ tags keep
    # the original cause.
    tr = carried_then(0.14, 0.01, low=0.13, peg_top_w=-0.01, release_z=0.15, release_tilt=30.0)
    tr["nut_z"][70:90] = 0.10
    tr["grasp"][70:90] = True
    tr["peg_xy"][70:90] = 0.005
    tr["axis_uv"][70:90, 0] = 0.005
    r = result(tr)
    assert r["n_releases_near_peg"] == 2 and r["stage"] == "place"
    assert r["first_high_release"] is True and r["first_misaligned_by"] == "tilt"
    assert r["high_release"] is False and r["misaligned_release"] is False


def test_insert_stuck_partway_down():
    r = result(carried_then(0.09, 0.005, low=0.06, peg_top_w=0.04))
    assert r["stage"] == "insert" and r["no_release"] is False


def test_seated_but_gripper_too_close_is_insert_no_release():
    # Threaded at success height while _check_success() is false (gripper still on the nut).
    r = result(carried_then(REST, 0.003, low=0.0, eef=0.03))
    assert r["stage"] == "insert" and r["final_seated"] and r["no_release"] is True


def test_held_at_peg_until_horizon_is_place_no_release():
    z = np.full(STEPS, REST)
    z[10:] = 0.14
    xy = np.full(STEPS, 0.3)
    xy[40:] = 0.01
    r = result(trace(z, np.arange(STEPS) >= 10, xy, low=0.13, peg_top_w=-0.01))
    assert r["stage"] == "place" and r["no_release"] is True
    assert r["last_release_near_peg"] is None and r["high_release"] is None


def hooked(z, peg_xy, *, low=None, **kw):
    """The nut touches only one finger (no two-pad grasp) wherever it is above the rest height."""
    z = np.asarray(z, float)
    return trace(z, False, peg_xy, low=low, contact=z > REST, **kw)


def test_hooked_carry_lost_away_from_peg_is_transport_off_handle():
    z = np.full(STEPS, REST)
    z[10:50] = CARRY
    tr = hooked(z, 0.3)
    assert not held_mask(tr, T).any() and carried_mask(tr, T)[10:50].all()
    r = result(tr, gripper())
    assert r["stage"] == "transport" and r["off_handle_grasp"] is True and not r["held"]
    assert r["last_loss_step"] == 49 and r["slip"] is True  # carry end, gripper closed


def test_hooked_carry_dropped_near_peg_is_place_without_release_tags():
    z = np.full(STEPS, REST)
    z[10:60] = 0.15
    xy = np.full(STEPS, 0.3)
    xy[40:] = 0.03
    r = result(hooked(z, xy, axis_uv=0.03))
    assert r["stage"] == "place" and r["off_handle_grasp"] is True
    assert r["n_releases_near_peg"] == 0 and r["n_carry_releases_near_peg"] == 1
    assert r["high_release"] is None  # release thresholds are calibrated on handle grasps


def test_hooked_on_one_finger_at_peg_until_horizon_is_no_release():
    # Carried on one finger to the peg and still touching it at the horizon, without a two-pad
    # grasp or a hold and with the end effector beyond the _check_success() reach distance.
    z = np.full(STEPS, REST)
    z[10:] = 0.15
    xy = np.full(STEPS, 0.3)
    xy[40:] = 0.03
    r = result(hooked(z, xy, axis_uv=0.03))
    assert r["final_contact"] and not (r["final_grasp"] or r["final_held"])
    assert r["final_eef_nut"] > T["eef_on_nut"]
    assert r["stage"] == "place" and r["no_release"] is True


def test_contact_on_table_or_on_peg_is_not_a_carry():
    # Tipped on its edge on the table (centre above lift_height, lowest corner on the table).
    tipped = hooked(np.full(STEPS, 0.044), 0.3, low=0.0)
    assert not carried_mask(tipped, T).any() and result(tipped)["stage"] == "grasp"
    # Pushed down the threaded peg by one finger after a sustained threading: not a carry.
    on_peg = hooked(np.full(STEPS, 0.07), 0.003, low=0.05)
    assert not carried_mask(on_peg, T).any()
    assert result(on_peg)["off_handle_grasp"] is False


def test_handle_grasp_is_not_off_handle():
    r = result(carried_then(REST, 0.09))
    assert r["held"] and r["carried"] and r["off_handle_grasp"] is False
    assert result(carried_then(REST, 0.003, success=True))["off_handle_grasp"] is None


def test_demo_end_state_is_success():
    dataset = os.getenv("SQUARE_RESET_DATASET")
    if not dataset:
        pytest.skip("Set SQUARE_RESET_DATASET to the pinned Square low_dim_v15.hdf5")
    import h5py

    from franka_il.failure_modes import classify_states
    from franka_il.rollout import build_square_env

    env = build_square_env(dataset, seed=0, rgb=False)
    with h5py.File(dataset, "r") as f:
        states, actions = f["data/demo_0/states"][:], f["data/demo_0/actions"][:]
    env.reset_to({"states": states[-1]})
    env.step(actions[-1])
    final = env.env.sim.get_state().flatten()
    facts = classify_states(env, np.concatenate([states, final[None]]), T, actions=actions)
    assert facts["stage"] == "success" and facts["final_seated"] and facts["held"] and facts["carried"]
    assert facts["gripper_closed_at_loss"] is False  # a deliberate open at the release
