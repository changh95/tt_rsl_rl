# SPDX-License-Identifier: BSD-3-Clause
"""Render a G1-style 3-stage side-by-side ANYmal-D stairs progression video & GIF in Isaac Sim 6.2 RTX.

Uses the checkpoints saved during Blackhole p150a PPO training (`.run/anymal_stairs/run_1024_stairs/model_*.pt`) and
replays them deterministically in unmodified Isaac Lab 3.0 (`Isaac-Velocity-Rough-AnymalD`, stairs-only terrain) on
scripted velocity commands:

  1) Fast headless checkpoint tracking-error evaluation (RTX 5090 Newton, no Kit):
     OMNI_KIT_ACCEPT_EULA=YES .run/IsaacLab/.venv/bin/python scripts/render_anymal_demo.py \
       --eval-tracking-dir .run/anymal_stairs/run_1024_stairs \
       --tracking-out docs/porting/demo_anymal_stairs/tracking_error.json

  2) 3-stage RTX side-by-side video + GIF + preview (single headless Kit session):
     OMNI_KIT_ACCEPT_EULA=YES .run/IsaacLab/.venv/bin/python scripts/render_anymal_demo.py \
       --checkpoints .run/anymal_stairs/run_1024_stairs/model_0.pt \
                     .run/anymal_stairs/run_1024_stairs/model_100.pt \
                     .run/anymal_stairs/run_1024_stairs/model_1499.pt \
       --metrics docs/porting/demo_anymal_stairs/metrics.csv \
       --tracking docs/porting/demo_anymal_stairs/tracking_error.json \
       --video docs/porting/demo_anymal_stairs/anymal_stairs.mp4 \
       --gif docs/porting/demo_anymal_stairs/anymal_stairs.gif \
       --preview docs/porting/demo_anymal_stairs/preview.png
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

# (vx, vy, yaw_rate), seconds — 20 s four-phase scripted velocity command schedule over continuous pyramid stairs
SCHEDULE: list[tuple[tuple[float, float, float], float]] = [
    ((0.6, 0.0, 0.0), 6.0),
    ((0.7, 0.0, 0.45), 5.0),
    ((0.8, 0.0, -0.45), 5.0),
    ((0.7, 0.0, 0.0), 4.0),
]

BACKGROUND = (22, 26, 34)
COLORS = [(235, 90, 90), (255, 180, 40), (90, 205, 130), (110, 170, 255)]

# Reward groups matching AnymalDRoughEnvCfg (active non-zero weights)
REWARD_WEIGHTS = {
    "track_lin_vel_xy_exp": 1.0,
    "track_ang_vel_z_exp": 0.5,
    "feet_air_time": 0.125,
    "lin_vel_z_l2": -2.0,
    "ang_vel_xy_l2": -0.05,
    "dof_torques_l2": -1e-5,
    "dof_acc_l2": -2.5e-7,
    "action_rate_l2": -0.01,
    "undesired_contacts": -1.0,
}

REWARD_GROUPS = [
    ("velocity tracking", +1, ["track_lin_vel_xy_exp", "track_ang_vel_z_exp"], (64, 166, 140)),
    ("gait shaping (feet air time)", +1, ["feet_air_time"], (90, 140, 217)),
    ("posture / balance penalties", -1, ["lin_vel_z_l2", "ang_vel_xy_l2"], (217, 166, 77)),
    ("effort / smoothness penalties", -1, ["action_rate_l2", "dof_torques_l2", "dof_acc_l2"], (166, 128, 204)),
    ("undesired contacts (thighs/shanks)", -1, ["undesired_contacts"], (191, 64, 77)),
]


def iteration_of(checkpoint: str) -> int:
    if checkpoint == "random":
        return 1
    m = re.search(r"model_(\d+)", Path(checkpoint).name)
    return int(m.group(1)) + 1 if m else 1


def label_of(checkpoint: str) -> str:
    it = iteration_of(checkpoint)
    if checkpoint == "random" or it == 1:
        return "iteration 1 (untrained)"
    return f"iteration {it}"


def configure_stairs_env(env_cfg, *, num_envs: int, step_height: float, debug_vis: bool, seed: int) -> None:
    """Configure Isaac-Velocity-Rough-AnymalD with deterministic pyramid stairs (9 cm steps, 0.81 m staircase)."""
    env_cfg.scene.num_envs = num_envs
    env_cfg.seed = seed
    env_cfg.episode_length_s = 25.0

    # Pure pyramid stairs terrain: small top platform & minimal border so robot spends almost the entire 20 s on 3D stairs
    tg = env_cfg.scene.terrain.terrain_generator
    st_cfg = tg.sub_terrains["pyramid_stairs"]
    st_cfg.proportion = 1.0
    st_cfg.step_height_range = (step_height, step_height)
    st_cfg.step_width = 0.30
    st_cfg.platform_width = 1.8
    st_cfg.border_width = 0.4
    tg.sub_terrains = {"pyramid_stairs": st_cfg}
    tg.curriculum = False
    tg.difficulty_range = (0.5, 0.5)
    tg.num_rows = 3
    tg.num_cols = 3
    tg.size = (10.0, 10.0)

    # Scripted commands (no random heading override or mid-episode resampling)
    cmd = env_cfg.commands.base_velocity
    cmd.heading_command = False
    cmd.rel_standing_envs = 0.0
    cmd.rel_heading_envs = 0.0
    cmd.resampling_time_range = (1000.0, 1000.0)
    cmd.debug_vis = debug_vis

    # Disable random pushes and spawn deterministically at center facing +x (toward stairs)
    if hasattr(env_cfg.events, "push_robot"):
        env_cfg.events.push_robot = None
    if hasattr(env_cfg.events, "base_external_force_torque"):
        env_cfg.events.base_external_force_torque = None
    if hasattr(env_cfg.events, "reset_base") and env_cfg.events.reset_base is not None:
        env_cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
        env_cfg.events.reset_base.params["velocity_range"] = {
            "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
            "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
        }
    if hasattr(env_cfg.events, "reset_robot_joints") and env_cfg.events.reset_robot_joints is not None:
        env_cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        env_cfg.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)
    # Remove observation noise for crisp deterministic evaluation
    if hasattr(env_cfg, "observations") and hasattr(env_cfg.observations, "policy"):
        env_cfg.observations.policy.enable_corruption = False


def set_velocity_command(env, cmd: tuple[float, float, float]) -> None:
    term = env.unwrapped.command_manager.get_term("base_velocity")
    term.vel_command_b[:, 0] = cmd[0]
    term.vel_command_b[:, 1] = cmd[1]
    term.vel_command_b[:, 2] = cmd[2]


def load_policy_into_runner(runner, checkpoint: str, device: str):
    if checkpoint != "random":
        runner.load(checkpoint)
    return runner.get_inference_policy(device=device)


def eval_tracking_curve(directory: str, out_json: str, *, num_envs: int = 64, step_height: float = 0.11, seed: int = 7) -> None:
    """Headless Newton evaluation of all saved checkpoints in `directory` on the exact video stairs & command schedule."""
    import warp as wp

    wp.config.enable_backward = False
    from isaaclab.app import launch_simulation
    from isaaclab.utils import to_dict
    from isaaclab_rl.entrypoints.common import close_env, create_isaaclab_env
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils import resolve_task_config
    import isaaclab_tasks  # noqa: F401
    from rsl_rl.runners import OnPolicyRunner

    found = sorted(Path(directory).glob("model_*.pt"), key=lambda p: iteration_of(p.name))
    assert found, f"no model_*.pt checkpoints found in {directory}"

    env_cfg, agent_cfg = resolve_task_config("Isaac-Velocity-Rough-AnymalD", "rsl_rl_cfg_entry_point")
    configure_stairs_env(env_cfg, num_envs=num_envs, step_height=step_height, debug_vis=False, seed=seed)
    ns = argparse.Namespace(
        task="Isaac-Velocity-Rough-AnymalD",
        num_envs=num_envs,
        device="cuda:0",
        headless=True,
        frontend="torch",
        visualizer=None,
        disable_fabric=False,
        export_io_descriptors=False,
        deterministic=False,
        enable_cameras=False,
        video=False,
    )

    points = []
    with launch_simulation(env_cfg, ns), contextlib.ExitStack() as cleanup:
        installed = check_rsl_rl_version()
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed)
        raw_env = create_isaaclab_env("Isaac-Velocity-Rough-AnymalD", env_cfg, ns, convert_marl_to_single_agent=False)
        cleanup.callback(lambda: close_env(raw_env))
        env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)
        dt = float(raw_env.unwrapped.step_dt)
        runner = OnPolicyRunner(env, to_dict(agent_cfg), log_dir=None, device=agent_cfg.device)
        robot = raw_env.unwrapped.scene["robot"]
        seconds_total = sum(sec for _, sec in SCHEDULE)

        for ck in found:
            t0 = time.perf_counter()
            policy = load_policy_into_runner(runner, str(ck), device=agent_cfg.device)
            obs, _ = raw_env.reset(seed=seed)
            obs = env.get_observations()
            lin_err, yaw_err, falls, count = 0.0, 0.0, 0, 0
            with torch.inference_mode():
                for cmd, sec in SCHEDULE:
                    set_velocity_command(env, cmd)
                    raw_env.unwrapped.observation_manager.compute()
                    obs = env.get_observations()
                    n_steps = int(round(sec / dt))
                    cmd_xy = torch.tensor(cmd[:2], device=agent_cfg.device, dtype=torch.float32)
                    cmd_wz = float(cmd[2])
                    for _ in range(n_steps):
                        set_velocity_command(env, cmd)
                        actions = policy(obs)
                        obs, _, dones, extras = env.step(actions)
                        ok = ~dones.bool()
                        if ok.any():
                            v_b = robot.data.root_lin_vel_b[ok, :2]
                            w_b = robot.data.root_ang_vel_b[ok, 2]
                            lin_err += float(torch.linalg.vector_norm(cmd_xy - v_b, dim=1).sum().item())
                            yaw_err += float((cmd_wz - w_b).abs().sum().item())
                            count += int(ok.sum().item())
                        # Count non-timeout terminations (falls / base_contact)
                        to = extras.get("time_outs", torch.zeros_like(dones))
                        falls += int((dones.bool() & ~to.bool()).sum().item())
            it = iteration_of(ck.name)
            row = {
                "iteration": it,
                "checkpoint": ck.name,
                "lin_vel_error": lin_err / max(count, 1),
                "yaw_rate_error": yaw_err / max(count, 1),
                "fell_per_robot_minute": falls / (num_envs * seconds_total / 60.0),
                "robots": num_envs,
                "seconds": seconds_total,
            }
            points.append(row)
            print(
                f"iter {it:4d} ({ck.name:13s}): lin={row['lin_vel_error']:.3f} m/s  "
                f"yaw={row['yaw_rate_error']:.3f} rad/s  falls/min={row['fell_per_robot_minute']:.2f} "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    payload = {
        "task": f"Isaac-Velocity-Rough-AnymalD (pyramid_stairs, step_height={step_height:.2f}m)",
        "schedule": [{"vx": c[0], "vy": c[1], "yaw_rate": c[2], "seconds": sec} for c, sec in SCHEDULE],
        "policy": "deterministic",
        "points": points,
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(payload, indent=2))
    print(f"wrote {out_json} ({len(points)} checkpoints)")


# ---- G1-style drawing helpers -----------------------------------------------------------------------------------------------------
def episode_returns(trace: dict) -> np.ndarray:
    out, acc = np.zeros(len(trace["rewards"])), 0.0
    for i, (r, d) in enumerate(zip(trace["rewards"], trace["dones"])):
        acc += r
        out[i] = acc
        if d:
            acc = 0.0
    return out


def draw_return_strip(trace: dict, cum: np.ndarray, step: int, size: tuple[int, int], span: tuple[float, float], color: tuple[int, int, int]) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    h, w = size
    img = Image.new("RGB", (w, h), BACKGROUND)
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=max(10, h // 6))
    left, right, top, bottom = 8, w - 8, 18 + h // 8, h - 6
    total = len(cum)
    lo, hi = span
    ys = lambda v: bottom - (v - lo) / max(hi - lo, 1e-9) * (bottom - top)
    xs = lambda i: left + (i + 1) / total * (right - left)
    draw.line([(left, ys(0.0)), (right, ys(0.0))], fill=(70, 76, 90), width=1)
    draw.rectangle([left, top, right, bottom], outline=(50, 56, 70))
    start = 0
    for i in range(step + 1):
        if trace["dones"][i] or i == step:
            if i > start:
                draw.line([(xs(j), ys(cum[j])) for j in range(start, i + 1)], fill=color, width=2)
            if trace["dones"][i] and i < total - 1:
                draw.line([(xs(i), bottom), (xs(i), bottom - 6)], fill=(235, 90, 90), width=2)
            start = i + 1
    draw.text((left, 2), "return of this episode", fill=(200, 205, 215), font=font)
    val = f"{cum[step]:.2f}"
    draw.text((right - draw.textlength(val, font=font), 2), val, fill=color, font=font)
    return np.asarray(img)


def curve_strip(metrics_csv: str, checkpoints: list[str], size: tuple[int, int], tracking_json: str) -> np.ndarray:
    """Exact G1-style dark 3-plot + legend strip under the 3 video panels."""
    import textwrap
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h, w = size
    bg = [c / 255 for c in BACKGROUND]
    fg, dim, grid = (0.82, 0.84, 0.88), (0.60, 0.63, 0.70), (0.30, 0.33, 0.40)
    stage_colors = [[c / 255 for c in COLORS[k % len(COLORS)]] for k in range(len(checkpoints))]
    stage_its = [iteration_of(ck) for ck in checkpoints]

    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor=bg)
    top, bottom = 58, 34
    cols = [(44, 270), (366, 270), (688, 430)]
    axes = [fig.add_axes([x / w, bottom / h, wd / w, (h - top - bottom) / h]) for x, wd in cols]

    def heading(i: int, title: str, *subtitle: str) -> None:
        fig.text(cols[i][0] / w, 1 - 11 / h, title, color=fg, fontsize=8.5, fontweight="bold", va="center")
        for k, line in enumerate(subtitle):
            fig.text(cols[i][0] / w, 1 - (24 + 9 * k) / h, line, color=dim, fontsize=6.3, va="center")

    def style(ax, ylabel: str) -> None:
        ax.set_facecolor(bg)
        ax.set_xscale("log")
        ax.set_xlim(0.8, 3200)
        ax.tick_params(colors=fg, labelsize=7, length=2)
        ax.set_xlabel("training iteration (log scale)", color=fg, fontsize=7, labelpad=1)
        ax.set_ylabel(ylabel, color=fg, fontsize=7, labelpad=2)
        ax.grid(alpha=0.35, color=grid, linewidth=0.5)
        for s in ax.spines.values():
            s.set_color(grid)

    def stages(ax, curve: dict | None = None) -> None:
        for it, color in zip(stage_its, stage_colors):
            ax.axvline(it, color=color, linewidth=1.0, alpha=0.9, zorder=5)
            if curve is not None and it in curve:
                ax.plot([it], [curve[it]], "o", color=color, markersize=5, zorder=6)
            ha = "left" if it <= 2 else ("right" if it < 1000 else "center")
            dx = 2 if it <= 2 else (-2 if it < 1000 else 0)
            ax.annotate(
                f"iter {it}",
                xy=(it, 1.0),
                xycoords=("data", "axes fraction"),
                color=color,
                fontsize=6.5,
                ha=ha,
                va="bottom",
                xytext=(dx, 1),
                textcoords="offset points",
            )

    # (1) Velocity tracking error on stairs across saved checkpoints
    points = json.loads(Path(tracking_json).read_text())["points"]
    ax = axes[0]
    style(ax, "error")
    for key, color, name in (
        ("lin_vel_error", (0.95, 0.95, 0.97), "linear velocity (m/s)"),
        ("yaw_rate_error", (0.55, 0.80, 0.95), "yaw rate (rad/s)"),
    ):
        xs, ys = [p["iteration"] for p in points], [p[key] for p in points]
        ax.plot(xs, ys, "-o", color=color, linewidth=1.3, markersize=2.6, label=name)
    ax.set_ylim(0, max(max(p["lin_vel_error"], p["yaw_rate_error"]) for p in points) * 1.12)
    ax.legend(loc="lower left", fontsize=6.5, facecolor=bg, edgecolor=grid, labelcolor=fg, framealpha=0.9, borderpad=0.4)
    stages(ax, {p["iteration"]: p["lin_vel_error"] for p in points})
    heading(0, "velocity tracking error (on stairs)", "length of (command - actual vel) / |yaw rate error|:", "64 robots, video stairs & commands, 20 s")

    # (2) Critic value loss (log-log)
    rows = [{k: (float(v) if v != "" else None) for k, v in r.items()} for r in csv.DictReader(open(metrics_csv))]
    pts = [(int(r["iteration"]) + 1, r["Loss/value"]) for r in rows if r.get("Loss/value") is not None and r["Loss/value"] > 0]
    smooth = [(x, sum(v for _, v in pts[max(0, i - 8) : i + 1]) / len(pts[max(0, i - 8) : i + 1])) for i, (x, _) in enumerate(pts)]
    ax = axes[1]
    style(ax, "mean squared error")
    ax.plot(*zip(*pts), color=fg, linewidth=0.5, alpha=0.35)
    ax.plot(*zip(*smooth), color=fg, linewidth=1.4)
    ax.set_yscale("log")
    stages(ax, dict(smooth))
    heading(1, "value loss (the critic's estimate)", "PPO value loss on Blackhole p150a (bf16), log scale", "(bold: 9-iteration trailing mean)")

    # (3) Stacked reward terms per second (Isaac Lab Episode_Reward/* are already per-second rates)
    terms = list(REWARD_WEIGHTS)
    valid = [r for r in rows if all(r.get(f"Episode_Reward/{t}") is not None for t in terms)]
    xs = [int(r["iteration"]) + 1 for r in valid]
    rate: dict[str, list[float]] = {}
    win = 9
    for t in terms:
        raw = [r[f"Episode_Reward/{t}"] for r in valid]
        rate[t] = [sum(raw[max(0, i - win + 1) : i + 1]) / len(raw[max(0, i - win + 1) : i + 1]) for i in range(len(raw))]

    ax = axes[2]
    style(ax, "reward per second of episode time")
    pos_series, pos_cols = [], []
    neg_series, neg_cols = [], []
    for _, _, ts, col in REWARD_GROUPS:
        s = [sum(rate[t][i] for t in ts) for i in range(len(xs))]
        pos = [max(0.0, v) for v in s]
        neg = [min(0.0, v) for v in s]
        if any(v > 1e-6 for v in pos):
            pos_series.append(pos)
            pos_cols.append([c / 255 for c in col])
        if any(v < -1e-6 for v in neg):
            neg_series.append(neg)
            neg_cols.append([c / 255 for c in col])
    if pos_series:
        ax.stackplot(xs, *pos_series, colors=pos_cols, alpha=0.9, linewidth=0)
    if neg_series:
        ax.stackplot(xs, *neg_series, colors=neg_cols, alpha=0.9, linewidth=0)
    net = [sum(rate[t][i] for t in terms) for i in range(len(xs))]
    ax.plot(xs, net, color="white", linewidth=1.3, zorder=4)
    ax.axhline(0, color=(0.7, 0.72, 0.78), linewidth=0.6)
    stages(ax, dict(zip(xs, net)))
    heading(2, "reward the actor-critic maximises", "per second of episode time (mean of 9 iterations): rewards above zero,", "penalties below zero, the net reward is the white line")

    # Legend on the right (matching G1)
    x0, y = 1136, 1 - 11 / h
    fig.text(x0 / w, y, "reward terms (weight, per second)", color=fg, fontsize=7.5, fontweight="bold", va="center")
    y -= 16 / h
    for name, sign, ts, col in REWARD_GROUPS:
        fig.patches.append(plt.Rectangle((x0 / w, y - 4 / h), 8 / w, 8 / h, transform=fig.transFigure, facecolor=[c / 255 for c in col], edgecolor="none"))
        fig.text((x0 + 13) / w, y, ("+ " if sign > 0 else "- ") + name, color=fg, fontsize=6.8, va="center")
        y -= 11 / h
        short = ", ".join(f"{t.replace('track_', '').replace('_exp', '').replace('_l2', '')} {REWARD_WEIGHTS[t]:g}" for t in ts)
        for line in textwrap.wrap(short, 60, break_long_words=False, break_on_hyphens=False):
            fig.text((x0 + 13) / w, y, line, color=dim, fontsize=6.0, va="center")
            y -= 9 / h
        y -= 3 / h
    fig.text(
        x0 / w,
        y - 2 / h,
        "1,024 parallel ANYmal-D robots on RTX 5090 (Newton)\n"
        "PPO bf16 on 1x Blackhole p150a (72 ms/iter, 12.7 min)\n"
        "stair curriculum 0.0 -> 3.28; base contact ends episode",
        color=dim,
        fontsize=6.0,
        va="top",
        linespacing=1.35,
    )
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return img


def write_video(frames: list[np.ndarray], path: str, fps: float) -> None:
    import imageio.v2 as imageio

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        path,
        fps=fps,
        codec="libx264",
        macro_block_size=16,
        ffmpeg_params=["-crf", "23", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )
    for f in frames:
        writer.append_data(f)
    writer.close()
    print(f"wrote {path}: {len(frames)} frames at {fps:.2f} fps = {len(frames) / fps:.1f} s, {Path(path).stat().st_size / 1e6:.2f} MB")


def write_gif(frames: list[np.ndarray], path: str, real_time_fps: float, width: int = 720, every: int = 5, colors: int = 64) -> None:
    from PIL import Image

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    images = []
    for f in frames[::every]:
        img = Image.fromarray(f)
        h_new = round(width * img.height / img.width)
        images.append(img.resize((width, h_new), Image.LANCZOS).convert("P", palette=Image.ADAPTIVE, colors=colors))
    images[0].save(path, save_all=True, append_images=images[1:], duration=int(round(1000 * every / real_time_fps)), loop=0, optimize=True)
    print(f"wrote {path}: {len(images)} frames, {Path(path).stat().st_size / 1e6:.2f} MB")


def render_progression(
    checkpoints: list[str],
    *,
    metrics: str,
    tracking: str,
    video: str | None,
    gif: str | None,
    preview: str | None,
    size: tuple[int, int] = (352, 480),
    fps: int = 25,
    step_height: float = 0.11,
    seed: int = 7,
) -> None:
    """Render 3 checkpoints sequentially in ONE headless Isaac Sim 6.2 RTX session, then composite G1-style."""
    import warp as wp

    wp.config.enable_backward = False
    from PIL import Image, ImageDraw, ImageFont
    from isaaclab.app import launch_simulation
    from isaaclab.utils import to_dict
    from isaaclab_rl.entrypoints.common import close_env, create_isaaclab_env
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils import resolve_task_config
    from isaaclab_visualizers.kit import KitVisualizerCfg
    import isaaclab_tasks  # noqa: F401
    from rsl_rl.runners import OnPolicyRunner

    h, w = size
    env_cfg, agent_cfg = resolve_task_config("Isaac-Velocity-Rough-AnymalD", "rsl_rl_cfg_entry_point")
    configure_stairs_env(env_cfg, num_envs=1, step_height=step_height, debug_vis=True, seed=seed)

    # Headless Isaac Sim 6.2 RTX viewport at exact panel size (W=480, H=352)
    cam_offset = np.array([-2.3, -2.7, 1.70], dtype=float)
    look_offset = np.array([0.45, 0.0, 0.0], dtype=float)
    kit_cfg = KitVisualizerCfg(
        headless=True,
        origin_type="world",
        eye=tuple(float(v) for v in cam_offset),
        lookat=tuple(float(v) for v in look_offset),
        window_width=w,
        window_height=h,
    )
    env_cfg.sim.visualizer_cfgs = [kit_cfg]

    ns = argparse.Namespace(
        task="Isaac-Velocity-Rough-AnymalD",
        num_envs=1,
        device="cuda:0",
        headless=True,
        frontend="torch",
        visualizer=None,
        disable_fabric=False,
        export_io_descriptors=False,
        deterministic=False,
        enable_cameras=True,
        video=True,
    )

    panels: list[list[np.ndarray]] = []
    traces: list[dict] = []
    font = ImageFont.load_default(size=max(11, h // 22))

    with launch_simulation(env_cfg, ns), contextlib.ExitStack() as cleanup:
        installed = check_rsl_rl_version()
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed)
        raw_env = create_isaaclab_env("Isaac-Velocity-Rough-AnymalD", env_cfg, ns, convert_marl_to_single_agent=False)
        cleanup.callback(lambda: close_env(raw_env))
        env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)
        dt = float(raw_env.unwrapped.step_dt)
        skip = max(1, round(1.0 / (fps * dt)))
        real_time_fps = 1.0 / (skip * dt)
        runner = OnPolicyRunner(env, to_dict(agent_cfg), log_dir=None, device=agent_cfg.device)
        robot = raw_env.unwrapped.scene["robot"]
        viz = raw_env.unwrapped.sim._visualizers[0]

        def update_smooth_cam(cam_origin: np.ndarray) -> None:
            eye = tuple(float(v) for v in (cam_origin + cam_offset))
            target = tuple(float(v) for v in (cam_origin + look_offset))
            viz.set_camera_view(eye, target)
            try:
                from isaaclab_physx.renderers.kit_viewport_utils import set_kit_renderer_camera_view

                set_kit_renderer_camera_view(eye=eye, target=target, camera_prim_path="/OmniverseKit_Persp")
            except Exception:
                pass

        for idx, ck in enumerate(checkpoints):
            label = label_of(ck)
            print(f"rendering panel {idx + 1}/{len(checkpoints)}: {label} ({ck})", flush=True)
            policy = load_policy_into_runner(runner, ck, device=agent_cfg.device)
            raw_env.reset(seed=seed)
            set_velocity_command(env, SCHEDULE[0][0])
            raw_env.unwrapped.observation_manager.compute()
            obs = env.get_observations()
            cam_origin = robot.data.root_pos_w[0].detach().cpu().numpy().astype(float)
            update_smooth_cam(cam_origin)
            # Warm up RTX frames so first captured frame has clean lighting
            for _ in range(4):
                _ = viz.render_rgb_array()

            frames_k: list[np.ndarray] = []
            rewards_k: list[float] = []
            dones_k: list[bool] = []
            falls = 0
            t = 0
            with torch.inference_mode():
                for cmd, sec in SCHEDULE:
                    n_steps = int(round(sec / dt))
                    for _ in range(n_steps):
                        set_velocity_command(env, cmd)
                        actions = policy(obs)
                        obs, rew, done, extras = env.step(actions)
                        r_val = float(rew[0].item())
                        d_val = bool(done[0].item())
                        to_val = bool(extras.get("time_outs", torch.zeros_like(done))[0].item())
                        rewards_k.append(r_val)
                        dones_k.append(d_val)
                        if d_val and not to_val:
                            falls += 1
                        pos = robot.data.root_pos_w[0].detach().cpu().numpy().astype(float)
                        if d_val:
                            cam_origin = pos.copy()
                        else:
                            cam_origin = 0.85 * cam_origin + 0.15 * pos
                        if t % skip == 0:
                            update_smooth_cam(cam_origin)
                            rgb = viz.render_rgb_array()
                            if rgb.shape[0] != h or rgb.shape[1] != w:
                                rgb = np.asarray(Image.fromarray(rgb).resize((w, h), Image.BILINEAR))
                            img = Image.fromarray(rgb)
                            # Subtle translucent top header bar so white/yellow text is sharp over bright stairs
                            overlay = Image.new("RGBA", (w, 46), (16, 20, 28, 170))
                            img_rgba = img.convert("RGBA")
                            img_rgba.paste(overlay, (0, 0), overlay)
                            img = img_rgba.convert("RGB")
                            draw = ImageDraw.Draw(img)
                            draw.rectangle([0, 0, w, 5], fill=COLORS[idx % len(COLORS)])
                            draw.text((8, 7), f"{label}    t = {t * dt:4.1f} s    falls: {falls}", fill=(255, 255, 255), font=font)
                            draw.text((8, 25), f"command: vx {cmd[0]:.1f} m/s, yaw rate {cmd[2]:+.1f} rad/s", fill=(255, 230, 120), font=font)
                            frames_k.append(np.asarray(img))
                        t += 1
            panels.append(frames_k)
            traces.append({"rewards": np.array(rewards_k), "dones": np.array(dones_k), "dt": dt})
            print(f"  -> {len(frames_k)} frames, falls={falls}, max_ep_ret={episode_returns(traces[-1]).max():.2f}, mean_rgb={float(np.mean(frames_k[-1])):.1f}", flush=True)

        # Composite & write BEFORE leaving `launch_simulation` (Omniverse Kit close() exits the process)
        n = min(len(p) for p in panels)
        live_h = 16 * round(h * 0.23 / 16)   # 80 px
        curve_h = 16 * round(h * 0.90 / 16)  # 320 px
        cums = [episode_returns(tr) for tr in traces]
        span = (min(-0.2, min(float(c.min()) for c in cums)), max(1.0, max(float(c.max()) for c in cums)))
        curves_img = curve_strip(metrics, checkpoints, (curve_h, w * len(panels)), tracking)

        composite: list[np.ndarray] = []
        for i in range(n):
            top_cols = []
            for k, p in enumerate(panels):
                strip = draw_return_strip(traces[k], cums[k], min(i * skip, len(cums[k]) - 1), (live_h, w), span, COLORS[k % len(COLORS)])
                top_cols.append(np.concatenate([p[i], strip], axis=0))
            composite.append(np.concatenate([np.concatenate(top_cols, axis=1), curves_img], axis=0))

        if preview:
            Path(preview).parent.mkdir(parents=True, exist_ok=True)
            pick = min(int(round(16.0 * real_time_fps)), len(composite) - 1)
            Image.fromarray(composite[pick]).save(preview)
            print(f"wrote {preview} (frame {pick})", flush=True)
        if video:
            write_video(composite, video, real_time_fps)
        if gif:
            write_gif(composite, gif, real_time_fps, width=600, every=6, colors=48)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-tracking-dir", default=None, help="evaluate all model_*.pt checkpoints in this dir headless on stairs")
    ap.add_argument("--tracking-out", default=None, help="output JSON path for --eval-tracking-dir")
    ap.add_argument("--eval-envs", type=int, default=64)
    ap.add_argument("--checkpoints", nargs="+", default=None, help="3 checkpoints to render side by side")
    ap.add_argument("--metrics", default=None)
    ap.add_argument("--tracking", default=None)
    ap.add_argument("--video", default=None)
    ap.add_argument("--gif", default=None)
    ap.add_argument("--preview", default=None)
    ap.add_argument("--size", type=int, nargs=2, default=[352, 480], metavar=("H", "W"))
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--step-height", type=float, default=0.09)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    sys.argv = [sys.argv[0]]  # prevent Isaac Lab Hydra from parsing our CLI flags

    if args.eval_tracking_dir:
        out = args.tracking_out or str(Path(args.eval_tracking_dir) / "tracking_error.json")
        eval_tracking_curve(args.eval_tracking_dir, out, num_envs=args.eval_envs, step_height=args.step_height, seed=args.seed)
    if args.checkpoints:
        render_progression(
            args.checkpoints,
            metrics=args.metrics,
            tracking=args.tracking,
            video=args.video,
            gif=args.gif,
            preview=args.preview,
            size=tuple(args.size),
            fps=args.fps,
            step_height=args.step_height,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
