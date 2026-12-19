# Examples

Small, readable end-to-end examples of the Tenstorrent backend (`rsl_rl_tt`). Each one is a short script on top of the public rsl_rl API (`OnPolicyRunner` + a training config); the
TT backend is switched on by one function (`rsl_rl_tt.bridge.config.tt_agent_cfg`). Device jobs go only through `scripts/tt_run.sh` (see `CLAUDE.md`).

| Example | What it shows |
|---|---|
| [`g1_walk/`](g1_walk/README.md) | A Unitree G1 learns to walk on command: MuJoCo simulates 4096 robots on the CPU, PPO trains on 1 chip (p150a) or 8 chips (Galaxy); `play.py` replays checkpoints and records the video |
| [`anymal_stairs/`](anymal_stairs/README.md) | 128–4,096 ANYmal-D robots learn to climb & descend stairs in parallel: Isaac Lab 3.0 simulates on RTX 5090 (Newton / Isaac Sim 6.2, optional live 3D viewer), PPO trains on Blackhole p150a (`bf16` / `fp32`); `play.sh` replays & records RTX video |

The longer-running, documented demos behind them live in `docs/porting/` (`demo_g1/` and `demo_anymal_stairs/`); the examples share the library code in `rsl_rl_tt/demos/` and rendering scripts (`scripts/render_g1_demo.py`, `scripts/render_anymal_demo.py`).
