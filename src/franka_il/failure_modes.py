"""Classify failed Square episodes from saved simulator states.

Two steps, so the rules can be tested and re-run without a simulator:

1. ``trace_states(env, states)`` restores each flat MuJoCo state ``[time, qpos, qvel]`` (as
   ``franka_il.rollout.run_episode`` and ``jobs/eval_checkpoints.py --states_dir`` save them)
   into a robosuite NutAssemblySquare env and reads per-step nut, peg and gripper quantities.
2. ``episode_facts(trace, thresholds)`` and ``classify(facts, thresholds)`` reduce the trace to a few
   explanatory facts, a stage and cause tags, using the frozen thresholds in
   ``configs/square/failure_thresholds.json`` (written by ``jobs/failure_thresholds.py`` from
   the 180 ph train demos; the file states the rule behind each value).

Two levels (D14 failure analysis; a category exists only if it maps to a different fix).

Level 1, stage (mutually exclusive; horizon 400, success = robosuite ``_check_success()``):

- ``success``.
- ``grasp``: the nut was never held nor carried.
- ``transport``: held or carried, but never released near the peg (lost or put down elsewhere,
  or still carried away from the peg at the horizon).
- ``place``: released near the peg (or still held or carried near it at the horizon), and the
  peg never came through the nut's hole for a sustained run.
- ``insert``: the peg was through the hole for >= ``min_hold_steps`` consecutive steps at some
  time (furthest stage reached, even if the nut was pulled off again), and the episode did not
  succeed: stuck above success height, pulled out, or seated while the gripper stays too close
  for ``_check_success()`` (then the cause tag ``no_release`` is set).

The stage is the furthest stage reached, not the final state. Two ways of moving the nut count:

- held: both finger pads touch the nut (robosuite ``_check_grasp()``) while it is lifted above
  ``lift_height``, for >= ``min_hold_steps`` consecutive steps (the demo grasp by the handle).
- carried: any gripper collision geom (hand, finger or pad) touches the nut while it is lifted
  above ``lift_height``, its lowest corner is off the table (> ``support_low_z``) and it is not
  threaded on the peg, for >= ``min_hold_steps`` consecutive steps: the nut moves with the
  gripper, e.g. hooked on one finger (pushing a nut down the peg is not a carry). Contact is recomputed exactly from each saved state; a rigid-offset rule would need a
  new tolerance, because a hooked nut swings by centimetres in the gripper frame.

Releases near the peg and the release tags use held runs only (their thresholds come from demo
handle grasps); a carried run that ends near the peg counts as a release for the stage only.

Level 2, cause tags at the decisive event (booleans, may co-occur; ``None`` = not applicable).
``high_release`` and ``misaligned_release`` are evaluated at the last release near the peg and,
with a ``first_`` prefix, at the first one:

- ``no_release`` (place, insert): at the horizon the gripper still touches the nut, holds it,
  or stays within the ``_check_success()`` reach distance of it.
- ``high_release`` (place, insert): at the last release near the peg the nut centre is higher
  than the demo 95th percentile.
- ``misaligned_release`` (place, insert): at that release the xy offset, |yaw error mod 90| or
  tilt exceeds its demo 95th percentile; ``misaligned_by`` lists which.
- ``slip`` (grasp, transport): the nut was lifted in the fingers and lost while the gripper
  command stayed "close" around the loss (no open command from ``slip_open_before`` steps
  before to ``slip_open_after`` steps after it; window from the demos). Needs actions. The loss
  is the end of the last hold, else of the last carry, else of the last brief lift.
- ``off_handle_grasp`` (every failure stage): the nut was carried but never held, i.e. it moved
  with the gripper without a two-pad grasp (no demo has it).

Release facts and the final rest pose are descriptive columns only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PEG_BODY = "peg1"  # square peg (pegs_arena.xml); the square nut is env.nuts[env.nut_id]
TABLE_TOP_Z = 0.82  # NutAssembly.table_offset[2]
PEG_TOP_Z = 0.95  # pegs_arena.xml: peg1 centre z 0.85, half-height 0.10
THRESHOLDS_PATH = Path(__file__).resolve().parents[2] / "configs/square/failure_thresholds.json"
STAGES = ("success", "grasp", "transport", "place", "insert")
CAUSES = ("no_release", "high_release", "misaligned_release", "slip", "off_handle_grasp")
THRESHOLD_NAMES = ("lift_height", "min_hold_steps", "settle_steps", "support_low_z",
                   "hole_half_width", "nut_half_thickness", "peg_xy_near", "seated_z",
                   "release_height_max", "release_xy_max", "release_abs_yaw_max",
                   "release_tilt_max", "eef_on_nut", "slip_open_before", "slip_open_after")


def load_thresholds(path=THRESHOLDS_PATH):
    """Return the frozen threshold values (``{name: float}``) from the JSON file."""
    data = json.loads(Path(path).read_text())
    values = {name: float(entry["value"]) for name, entry in data["thresholds"].items()}
    missing = set(THRESHOLD_NAMES) - set(values)
    if missing:
        raise KeyError(f"thresholds file lacks {sorted(missing)}")
    return values


def _robosuite_env(env):
    """Accept a robomimic EnvRobosuite wrapper or the robosuite env itself."""
    return getattr(env, "env", env)


def trace_states(env, states):
    """Per-step simulator quantities for a sequence of flat MuJoCo states.

    ``env`` must be a NutAssemblySquare env with the same model as the states (the project's
    ``build_square_env``). The env's simulator state is overwritten.

    Returned arrays (one entry per state):
      nut_z        nut body height above the table top (m)
      nut_low_z    lowest corner of the nut's collision boxes above the table top (m)
      peg_xy       horizontal distance nut body to peg axis (m)
      tilt_deg     angle between the nut's normal and world z (deg)
      yaw_err_deg  nut yaw relative to the (axis-aligned) square peg, modulo the square's 90 deg
                   symmetry, wrapped to [-45, 45) (deg)
      peg_top      peg top centre in the nut frame (u, v, w); w = 0 on the nut mid-plane
      axis_uv      where the peg axis crosses the nut mid-plane, nut frame (u, v); inf if the
                   nut stands vertical
      eef_nut      end-effector site to nut body (m), the distance _check_success() uses
      grasp        robosuite _check_grasp(): both finger pads touch the nut
      contact      any gripper collision geom (hand, fingers, pads) touches the nut
      success      robosuite _check_success()
    """
    rs = _robosuite_env(env)
    sim = rs.sim
    nut = rs.nuts[rs.nut_id]
    nut_body = sim.model.body_name2id(nut.root_body)
    peg = sim.model.body_name2id(PEG_BODY)
    robot = rs.robots[0]
    gripper = robot.gripper["right"] if isinstance(robot.gripper, dict) else robot.gripper
    eef_site = robot.eef_site_id["right"]
    nut_geoms = [sim.model.geom_name2id(name) for name in nut.contact_geoms]
    # Corners of each collision box in box coordinates (8 sign patterns times half sizes).
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    corners = [signs * sim.model.geom_size[g] for g in nut_geoms]
    peg_yaw = np.arctan2(*np.array(sim.data.body_xmat[peg]).reshape(3, 3)[[1, 0], 0])
    keys = ("nut_z", "nut_low_z", "peg_xy", "tilt_deg", "yaw_err_deg", "peg_top", "axis_uv", "eef_nut",
            "grasp", "contact", "success")
    out = {key: [] for key in keys}
    for state in np.asarray(states):
        sim.set_state_from_flattened(state)
        sim.forward()  # positions and contacts for this state
        centre = np.array(sim.data.body_xpos[nut_body])
        rot = np.array(sim.data.body_xmat[nut_body]).reshape(3, 3)  # columns: nut axes in world
        peg_xy = np.array(sim.data.body_xpos[peg][:2])
        low = min((sim.data.geom_xpos[g] + c @ np.array(sim.data.geom_xmat[g]).reshape(3, 3).T)[:, 2].min()
                  for g, c in zip(nut_geoms, corners))
        normal = rot[:, 2]
        if abs(normal[2]) > 1e-6:
            # Point on the vertical peg axis that lies on the nut mid-plane.
            z = centre[2] - normal[:2] @ (peg_xy - centre[:2]) / normal[2]
            axis_uv = (rot.T @ (np.array([*peg_xy, z]) - centre))[:2]
        else:
            axis_uv = np.array([np.inf, np.inf])
        out["nut_z"].append(centre[2] - TABLE_TOP_Z)
        out["nut_low_z"].append(low - TABLE_TOP_Z)
        out["peg_xy"].append(np.linalg.norm(centre[:2] - peg_xy))
        out["tilt_deg"].append(np.degrees(np.arccos(np.clip(abs(normal[2]), 0.0, 1.0))))
        yaw = np.degrees(np.arctan2(rot[1, 0], rot[0, 0]) - peg_yaw)
        out["yaw_err_deg"].append((yaw + 45.0) % 90.0 - 45.0)
        out["peg_top"].append(rot.T @ (np.array([*peg_xy, PEG_TOP_Z]) - centre))
        out["axis_uv"].append(axis_uv)
        out["eef_nut"].append(np.linalg.norm(sim.data.site_xpos[eef_site] - centre))
        out["grasp"].append(bool(rs._check_grasp(gripper=robot.gripper, object_geoms=nut.contact_geoms)))
        out["contact"].append(bool(rs.check_contact(gripper.contact_geoms, nut.contact_geoms)))
        out["success"].append(bool(rs._check_success()))
    return {key: np.asarray(values) for key, values in out.items()}


def runs(mask):
    """Start/stop index pairs of consecutive True runs in a boolean array."""
    padded = np.concatenate([[False], np.asarray(mask, bool), [False]])
    edges = np.flatnonzero(np.diff(padded.astype(int)))
    return list(zip(edges[::2], edges[1::2]))


def _sustained(raw, thresholds):
    """Keep runs of ``raw`` that start after settling and last >= min_hold_steps."""
    raw = np.array(raw, bool)
    raw[: int(thresholds["settle_steps"])] = False  # the nut spawns above the table and drops
    mask = np.zeros_like(raw)
    for start, stop in runs(raw):
        if stop - start >= thresholds["min_hold_steps"]:
            mask[start:stop] = True
    return mask


def held_mask(trace, thresholds):
    """Steps where the nut is held: finger-pad contact while lifted, in sustained runs."""
    return _sustained(np.asarray(trace["grasp"], bool)
                      & (np.asarray(trace["nut_z"]) > thresholds["lift_height"]), thresholds)


def carried_mask(trace, thresholds):
    """Steps where the nut moves with the gripper: any gripper contact while lifted, off the
    table and not threaded on the peg, in sustained runs (also a hook on one finger; see the
    module docstring)."""
    return _sustained(np.asarray(trace["contact"], bool)
                      & (np.asarray(trace["nut_z"]) > thresholds["lift_height"])
                      & (np.asarray(trace["nut_low_z"]) > thresholds["support_low_z"])
                      & ~threaded_mask(trace, thresholds), thresholds)


def state_flags(trace, index, thresholds):
    """Geometric relations of nut, peg and table at one step."""
    u, v, w = trace["peg_top"][index]
    axis_u, axis_v = trace["axis_uv"][index]
    threaded = bool(max(abs(axis_u), abs(axis_v)) < thresholds["hole_half_width"]
                    and w > thresholds["nut_half_thickness"])
    on_table = bool(trace["nut_low_z"][index] <= thresholds["support_low_z"])
    return {
        "threaded": threaded,  # the peg top has come through the nut's hole
        "on_table": on_table,  # the nut's lowest corner touches the table
        "near_peg": bool(trace["peg_xy"][index] <= thresholds["peg_xy_near"]),
        "seated": threaded and bool(trace["nut_z"][index] <= thresholds["seated_z"]),
    }


def _round(value, digits=4):
    return None if value is None else round(float(value), digits)


def release_steps(trace, thresholds, mask=None):
    """Last step of each run of ``mask`` (default: holds) that ends near the peg before the horizon."""
    held = held_mask(trace, thresholds) if mask is None else np.asarray(mask, bool)
    last = len(held)
    return [int(stop - 1) for _, stop in runs(held)
            if stop < last and trace["peg_xy"][stop - 1] <= thresholds["peg_xy_near"]]


def release_offset(trace, step):
    """Nut pose relative to the peg at one step (the release moment)."""
    if step is None:
        return None
    return {
        "step": int(step),
        "xy": _round(trace["peg_xy"][step]),  # nut centre to peg axis (m)
        "height": _round(trace["nut_z"][step]),  # nut centre above the table top = peg base (m)
        "above_peg_top": _round(trace["nut_z"][step] - (PEG_TOP_Z - TABLE_TOP_Z)),
        "yaw_err_deg": _round(trace["yaw_err_deg"][step], 1),
        "tilt_deg": _round(trace["tilt_deg"][step], 1),
    }


def gripper_closed_through(actions, step, before, after):
    """True if the gripper command stays "close" (> 0) from ``step - before`` to ``step + after``.

    robosuite's Panda gripper action is the last action entry: -1 open, +1 close. ``actions[t]``
    moves state ``t`` to ``t + 1``. In the demos the open command comes 1-6 steps before the
    fingers lose the nut, or up to 4 steps after it (nut sliding down the peg first).
    """
    lo, hi = max(step - int(before), 0), min(step + int(after) + 1, len(actions))
    return bool(np.all(np.asarray(actions)[lo:hi, -1] > 0))


def threaded_mask(trace, thresholds):
    """Steps where the peg top has come through the nut's hole (``state_flags`` threaded)."""
    axis = np.abs(np.asarray(trace["axis_uv"], float)).max(axis=1)
    return (axis < thresholds["hole_half_width"]) & (
        np.asarray(trace["peg_top"])[:, 2] > thresholds["nut_half_thickness"])


def threading_facts(trace, thresholds):
    """When and how deep the nut was on the peg; a run counts if it lasts >= min_hold_steps."""
    threaded = threaded_mask(trace, thresholds)
    final = len(threaded) - 1
    sustained = [(a, b) for a, b in runs(threaded) if b - a >= thresholds["min_hold_steps"]]
    steps = np.concatenate([np.arange(a, b) for a, b in sustained]) if sustained else np.array([], int)
    nut_z = np.asarray(trace["nut_z"])
    return {
        "ever_threaded": bool(sustained),
        "first_threaded_step": int(sustained[0][0]) if sustained else None,
        "last_threaded_step": int(sustained[-1][1] - 1) if sustained else None,
        "longest_threaded_run": int(max((b - a for a, b in runs(threaded)), default=0)),
        "min_nut_z_while_threaded": _round(nut_z[steps].min()) if steps.size else None,
        "ever_seated": bool(steps.size and (nut_z[steps] <= thresholds["seated_z"]).any()),
        "unthreaded_after_threading": bool(sustained and sustained[-1][1] - 1 < final),
    }


def release_tags(release, thresholds):
    """``high_release``, ``misaligned_release`` and ``misaligned_by`` at one release."""
    if release is None:
        return {"high_release": None, "misaligned_release": None, "misaligned_by": None}
    fired = [name for name, value, limit in (
        ("xy", release["xy"], thresholds["release_xy_max"]),
        ("yaw", abs(release["yaw_err_deg"]), thresholds["release_abs_yaw_max"]),
        ("tilt", release["tilt_deg"], thresholds["release_tilt_max"])) if value > limit]
    return {"high_release": release["height"] > thresholds["release_height_max"],
            "misaligned_release": bool(fired), "misaligned_by": "+".join(fired) or None}


def episode_facts(trace, thresholds, actions=None):
    """Reduce a per-step trace to the facts that explain the stage and cause tags."""
    held = held_mask(trace, thresholds)
    held_steps = np.flatnonzero(held)
    carried = carried_mask(trace, thresholds)
    carried_steps = np.flatnonzero(carried)
    final = len(trace["nut_z"]) - 1
    releases = release_steps(trace, thresholds)
    holds = runs(held)
    carries = runs(carried)
    # Any lifted contact after settling, also too short to count as a hold.
    lifted = np.asarray(trace["grasp"], bool) & (np.asarray(trace["nut_z"]) > thresholds["lift_height"])
    lifted[: int(thresholds["settle_steps"])] = False
    lifted_runs = [r for r in runs(lifted) if r[1] <= final]
    lost = [int(stop - 1) for _, stop in (holds or carries or lifted_runs) if stop <= final]
    return {
        "steps": final,
        "success": bool(trace["success"][final]),
        "max_nut_z": _round(trace["nut_z"].max()),
        "held": bool(held_steps.size),
        "held_steps": int(held_steps.size),
        "n_holds": len(holds),
        "first_hold_step": int(held_steps[0]) if held_steps.size else None,
        "last_hold_step": int(held_steps[-1]) if held_steps.size else None,
        "min_peg_xy_while_held": _round(trace["peg_xy"][held].min()) if held_steps.size else None,
        "carried": bool(carried_steps.size),
        "carried_steps": int(carried_steps.size),
        "n_carries": len(carries),
        "first_carry_step": int(carried_steps[0]) if carried_steps.size else None,
        "max_nut_z_while_carried": _round(trace["nut_z"][carried].max()) if carried_steps.size else None,
        "min_peg_xy_while_carried": _round(trace["peg_xy"][carried].min()) if carried_steps.size else None,
        "final_peg_xy": _round(trace["peg_xy"][final]),
        "final_nut_z": _round(trace["nut_z"][final]),
        "final_nut_z_minus_peg_top": _round(trace["nut_z"][final] - (PEG_TOP_Z - TABLE_TOP_Z)),
        "final_nut_low_z": _round(trace["nut_low_z"][final]),
        "final_tilt_deg": _round(trace["tilt_deg"][final], 1),
        "final_yaw_err_deg": _round(trace["yaw_err_deg"][final], 1),
        "final_peg_top_w": _round(trace["peg_top"][final][2]),
        "final_eef_nut": _round(trace["eef_nut"][final]),
        "final_grasp": bool(trace["grasp"][final]),
        "final_contact": bool(trace["contact"][final]),
        "final_held": bool(held[final]),
        "final_carried": bool(carried[final]),
        **{f"final_{k}": v for k, v in state_flags(trace, final, thresholds).items()},
        "n_releases_near_peg": len(releases),
        "n_carry_releases_near_peg": len(release_steps(trace, thresholds, carried)),
        "last_release_near_peg": release_offset(trace, releases[-1] if releases else None),
        "first_release_near_peg": release_offset(trace, releases[0] if releases else None),
        **threading_facts(trace, thresholds),
        # Last loss of a lifted nut before the horizon (holds first, else brief lifts).
        "last_loss_step": lost[-1] if lost else None,
        "last_loss_peg_xy": _round(trace["peg_xy"][lost[-1]]) if lost else None,
        "gripper_closed_at_loss": (gripper_closed_through(actions, lost[-1],
                                                          thresholds["slip_open_before"],
                                                          thresholds["slip_open_after"])
                                   if lost and actions is not None else None),
    }


def stage(facts):
    """Level 1: one of ``STAGES``."""
    if facts["success"]:
        return "success"
    if not (facts["held"] or facts["carried"]):
        return "grasp"
    if facts["ever_threaded"]:  # furthest stage reached, not the final state
        return "insert"
    if (facts["n_releases_near_peg"] or facts["n_carry_releases_near_peg"]
            or ((facts["final_held"] or facts["final_carried"]) and facts["final_near_peg"])):
        return "place"
    return "transport"


def cause_tags(facts, thresholds, level1):
    """Level 2: ``{cause: bool or None}``, ``misaligned_by`` and the release tags at the first
    release near the peg (``first_`` prefix; a retry must not hide the original cause).
    None = not applicable."""
    tags = {cause: None for cause in CAUSES}
    tags["misaligned_by"] = None
    first = {"first_high_release": None, "first_misaligned_release": None,
             "first_misaligned_by": None}
    if level1 in ("place", "insert"):
        tags["no_release"] = bool(facts["final_grasp"] or facts["final_contact"]
                                  or facts["final_held"]
                                  or facts["final_eef_nut"] <= thresholds["eef_on_nut"])
        tags.update(release_tags(facts["last_release_near_peg"], thresholds))
        first = {f"first_{k}": v for k, v in
                 release_tags(facts["first_release_near_peg"], thresholds).items()}
    elif level1 in ("grasp", "transport") and facts["gripper_closed_at_loss"] is not None:
        tags["slip"] = facts["gripper_closed_at_loss"]
    if level1 != "success":
        tags["off_handle_grasp"] = bool(facts["carried"] and not facts["held"])
    return {**tags, **first}


def classify(facts, thresholds):
    """``{"stage": ..., cause tags...}`` for one episode's facts."""
    level1 = stage(facts)
    return {"stage": level1, **cause_tags(facts, thresholds, level1)}


def classify_states(env, states, thresholds=None, actions=None):
    """Facts, stage and cause tags for one episode's saved states (and actions, for ``slip``)."""
    thresholds = load_thresholds() if thresholds is None else thresholds
    facts = episode_facts(trace_states(env, states), thresholds, actions)
    facts.update(classify(facts, thresholds))
    return facts
