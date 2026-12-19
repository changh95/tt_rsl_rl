# Demo: 1,024 ANYmal-D robots learning to climb & descend stairs (RTX 5090 sim + Blackhole p150a PPO)

Parallel RL training on `Isaac-Velocity-Rough-AnymalD` (`--stairs-only`: ascending & descending pyramid stairs, 235-dim height-scanner observation, `[512, 256, 128]` ELU MLP, 12 joints):

- **Simulation (RTX 5090):** Isaac Lab `v3.0.0` (Newton `1.6.1`, 1,024 parallel robots) served over local ZeroMQ `ipc://` (`scripts/isaac_env_server.py`).
- **Training (Blackhole p150a):** unmodified upstream `OnPolicyRunner` + `rsl_rl_tt.ppo:TTPPO` (`--dtype bfloat16 --device-rng`, ADR-0008).
- **Replay & RTX progression video:** Blackhole-trained checkpoints (`model_0.pt`, `model_350.pt`, `model_1499.pt`) replayed deterministically in unmodified Isaac Lab 3.0 + **Isaac Sim 6.2 RTX** (`scripts/render_anymal_demo.py`): 3-stage side-by-side 20 s comparison (`iteration 1 (untrained)` | `iteration 351` | `iteration 1500`) over 3D pyramid stairs with live per-episode return strips and the full 3-plot training dashboard (`anymal_stairs.mp4`, 1.85 MB; `anymal_stairs.gif`, 3.99 MB; `tracking_error.json` over all 31 saved checkpoints).

[![iteration 1 / iteration 351 / iteration 1500](anymal_stairs.gif)](anymal_stairs.mp4)

Left to right: **iteration 1** (untrained: collapses on platform, return `-18.6`), **iteration 351** (walks onto stairs, trips and falls twice), **iteration 1500** (trots smoothly across 3D stairs following scripted forward & turning commands with **0 falls**, return `+22.5`, linear velocity error `0.692 → 0.181 m/s`, yaw-rate error `0.226 → 0.127 rad/s`).

## Results (1,024 robots × 24 steps × 1,500 iterations = 36.9 M steps)

| Metric | Value |
|---|---:|
| Total training wall time | **12.7 min** (`760.2 s`, `506.8 ms/iter`) |
| RTX 5090 Newton physics (`env.step` × 24) | 323 ms/iter (64 %) |
| ZeroMQ `ipc://` bridge overhead | 28 ms/iter (`1.17 ms/step`, 5.5 %) |
| **Blackhole p150a `bf16` PPO update** (`[512, 256, 128]`) | **72 ms/iter** (14 %) |
| Stair terrain curriculum level | 0.0 → **3.28** |
| Final training mean reward / episode length | 9.96 / 914.7 steps |
| Deterministic 256-robot stairs eval (`eval_stairs.json`) | **14.03** mean reward, **933.6 / 1000** steps (**221/257** full timeouts) |

![Learning curves](curves.png)

## Reproduce

```bash
# Train 1,024 robots on ascending & descending stairs (add `--envs 128 --viz newton` for a live 3D viewer while training!)
examples/anymal_stairs/run.sh --envs 1024 --iterations 1500 --stairs-only

# Replay & record Isaac Sim 6.2 RTX video of a single Blackhole-trained checkpoint
examples/anymal_stairs/play.sh --checkpoint .run/examples/anymal_stairs/model_1499.pt --envs 64 --video --video-length 300

# Render the G1-style 3-stage side-by-side progression video, GIF, and checkpoint tracking curve
OMNI_KIT_ACCEPT_EULA=YES .run/IsaacLab/.venv/bin/python scripts/render_anymal_demo.py \
  --eval-tracking-dir .run/anymal_stairs/run_1024_stairs --tracking-out docs/porting/demo_anymal_stairs/tracking_error.json
OMNI_KIT_ACCEPT_EULA=YES .run/IsaacLab/.venv/bin/python scripts/render_anymal_demo.py \
  --checkpoints .run/anymal_stairs/run_1024_stairs/model_0.pt .run/anymal_stairs/run_1024_stairs/model_350.pt .run/anymal_stairs/run_1024_stairs/model_1499.pt \
  --metrics docs/porting/demo_anymal_stairs/metrics.csv --tracking docs/porting/demo_anymal_stairs/tracking_error.json \
  --video docs/porting/demo_anymal_stairs/anymal_stairs.mp4 --gif docs/porting/demo_anymal_stairs/anymal_stairs.gif --preview docs/porting/demo_anymal_stairs/preview.png
```
