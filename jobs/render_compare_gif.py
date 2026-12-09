"""Side-by-side agentview GIF of several policies on one evaluation reset, re-rendered from the
saved simulator states of jobs/eval_square_policy.py (no policy is run).

Input:  ROOT/seed<S>/<checkpoint>/<block>/states/epNNN.npz for each LABEL=CHECKPOINT, or
        LABEL=ROOT:CHECKPOINT for an arm under another root (pi0 is in square_eval_phase3, ACT
        and DP in square_eval_phase2); every panel must start from the same initial state
        (asserted by hash).
Output: one GIF; each panel has a label bar with the method, the step t, the gripper command
        (executed action, index 6 > 0 = close) and "done" once the episode succeeds.
Run in the accepted container (OSMesa), e.g.:
    apptainer exec --cleanenv --env MUJOCO_GL=osmesa,PYOPENGL_PLATFORM=osmesa,PYTHONPATH=/workspace/src \
        --pwd /workspace --bind $PWD:/workspace:ro,$HPCWORK/franka-il:/data $SIF python3 \
        jobs/render_compare_gif.py --root /data/runs/square_eval_phase2 --seed 1 --episode 8 \
        --dataset /data/data/robomimic_v15/square/ph/low_dim_v15.hdf5 --out /data/.../ep08.gif \
        "ACT c08=act-c08-100000" "DP delta=dp-160000" "DP abs=dpabs-160000"
    Phase-3 headline clip (report seed 1, episode 8): same command with --out
        /data/.../square_s1_ep08_pi0_act_dpabs.gif and the arms
        "pi0 + LoRA=/data/runs/square_eval_phase3:pi0abs-006000" "ACT c08=act-c08-100000" "DP abs=dpabs-160000"
"""
import argparse
import glob
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import franka_il.rollout as R

p = argparse.ArgumentParser()
p.add_argument("arms", nargs="+", help="LABEL=CHECKPOINT or LABEL=ROOT:CHECKPOINT")
p.add_argument("--root", type=Path, required=True, help="default root for arms without ROOT:")
p.add_argument("--seed", type=int, required=True)
p.add_argument("--episode", type=int, required=True)
p.add_argument("--dataset", required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--size", type=int, default=256)
p.add_argument("--speed", type=int, default=2, help="keep every n-th step (played at 10 fps)")
p.add_argument("--colors", type=int, default=64)
args = p.parse_args()

size, speed = args.size, args.speed
R.IMAGE_SHAPE = (size, size, 3)
env = R.build_square_env(args.dataset, args.seed, rgb=True)

panels, hashes = [], set()
for arm in args.arms:
    label, checkpoint = arm.split("=", 1)
    root, checkpoint = checkpoint.rsplit(":", 1) if ":" in checkpoint else (args.root, checkpoint)
    (path,) = glob.glob(f"{root}/seed{args.seed}/{checkpoint}/*/states/ep{args.episode:03d}.npz")
    e = R.load_episode(path)
    hashes.add(R.initial_state_hash({"states": e["states"][0]}))
    frames = [np.ascontiguousarray(f) for t, f in
              enumerate(R.render_episode(env, e["initial_state"], e["states"])) if t % speed == 0]
    panels.append((label, frames, e["actions"][:, 6], bool(e["success"])))
    print(f"{label}: {checkpoint} ep{args.episode} {'success' if e['success'] else 'fail'} "
          f"{len(e['actions'])} steps", flush=True)
assert len(hashes) == 1, f"panels start from different states: {hashes}"

n = max(len(f) for _, f, _, _ in panels)
gap = 6
images = []
for i in range(n):
    canvas = Image.new("RGB", (len(panels) * (size + gap) - gap, size), (255, 255, 255))
    for j, (label, frames, gripper, success) in enumerate(panels):
        k = min(i, len(frames) - 1)
        t = k * speed
        closed = gripper[min(t, len(gripper) - 1)] > 0
        ended = i >= len(frames) - 1
        status = (" done" if success else " failed") if ended else ""
        img = Image.fromarray(frames[k])
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, size, 14], fill=(0, 0, 0))
        draw.text((3, 2), f"{label}  t={t:3d}  {'close' if closed else 'open'}{status}",
                  fill=(255, 220, 0) if closed else (0, 230, 255))
        canvas.paste(img, (j * (size + gap), 0))
    images.append(canvas)
images += [images[-1]] * 10                                   # hold the last frame for 1 s
palette = images[len(images) // 2].quantize(colors=args.colors)
images = [x.quantize(palette=palette, dither=Image.Dither.NONE) for x in images]
args.out.parent.mkdir(parents=True, exist_ok=True)
images[0].save(args.out, save_all=True, append_images=images[1:], duration=100, loop=0, optimize=True)
print(f"{args.out.name}: {len(images)} frames, {args.out.stat().st_size / 1024:.0f} KB")
