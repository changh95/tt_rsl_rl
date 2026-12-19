# tt_rsl_rl — rsl_rl training on Tenstorrent Blackhole (TTNN)

This repository ports the **training side of [rsl_rl](https://github.com/leggedrobotics/rsl_rl)** (rollout policy
inference, rollout storage/GAE, and full PPO / Distillation / SAC updates) to Tenstorrent Blackhole using TTNN, as a plugin
package (`rsl_rl_tt/`) injected into the **unmodified** upstream `OnPolicyRunner` / `DistillationRunner` / `OffPolicyRunner` through its
configuration. Environments (simulators) stay where they are (CPU or GPU).

- **Based on:** [leggedrobotics/rsl_rl](https://github.com/leggedrobotics/rsl_rl) (BSD-3-Clause; upstream `LICENSE` retained).
  Full upstream history is preserved; remote `upstream` points to the original repository.
- **Baseline tag:** `v6.1.0` — everything under `rsl_rl/` is byte-identical to this tag (enforced by a test); the TT
  implementation lives in `rsl_rl_tt/`.
- **Status / log:** [`docs/porting/PROGRESS.md`](docs/porting/PROGRESS.md) · work order:
  [`docs/porting/BRIEF.md`](docs/porting/BRIEF.md) · decisions: [`docs/porting/DECISIONS.md`](docs/porting/DECISIONS.md)
- **Docs:** [`docs/porting/`](docs/porting/) (`ENV.md`, `UPSTREAM_MAP.md`, `UPSTREAM_SEMANTICS.md`, `TOLERANCES.md`, `PERF.md`, `POST_V1.md`, `TTNN_ISSUES.md`, `ISAAC_RUNBOOK.md`)

## Phase status

| Phase | Scope | Status |
|---|---|---|
| 0 | Environment, safety net, research, ADRs, device smoke + noise floors | **done** (`phase-0-done`) |
| 1 | Reference + parity harness (host only) | **done** (`phase-1-done`) |
| 2 | 1-chip (1×1 mesh) forward (`MLPModel`, `EmpiricalNormalization`, `GaussianDistribution`) | **done** (`phase-2-done`) |
| 3 | 1-chip hand-written backward, device Adam, PPO update, device RolloutStorage / GAE | **done** (`phase-3-done`) |
| 4 | 1-chip end-to-end training curves + bidirectional checkpoint & JIT/ONNX compatibility | **done** (`phase-4-done`) |
| 5 | 1-chip performance (Metal traces, pre-allocation, bf16-split gather) | **done** (`phase-5-done`): 7.3–19.0× vs upstream CPU, [`PERF.md`](docs/porting/PERF.md) |
| 6 | Multi-chip synchronous data parallel (`1×2`, `2×4` mesh, fp32 gather+sum collectives) | **done** (`phase-6-done`): 5.3× on 8 chips at 65,536 envs (1.47M steps/s, 69–100× vs CPU) |
| 7 | Isaac Lab integration (ZeroMQ + raw float32 bridge, [`ISAAC_RUNBOOK.md`](docs/porting/ISAAC_RUNBOOK.md)) | **done** (`phase-7-done` + live Isaac Lab `v3.0.0` on Host A RTX 5090 ↔ p150a: `Cartpole` / `AnymalD` / `G1` all PASS + `play.py` replay & JIT/ONNX) |
| 8.1 | Post-v1: `HeteroscedasticGaussianDistribution` (state-dependent std) on device | **done** (`phase-8-1-done`): 1 chip, `1×2`, `2×4` |
| 8.2 | Post-v1: Random Network Distillation (`rnd_cfg`: intrinsic reward, predictor/target on device) | **done** (`phase-8-2-done`): 1 chip, `1×2`, `2×4` (+31% / iter) |
| 8.3 | Post-v1: Symmetry (`symmetry_cfg`: data augmentation & mirror loss for affine mirrors) | **done** (`phase-8-3-done`): 1 chip, `1×2`, `2×4` (+38% / iter at K=2) |
| 8.4 | Post-v1: Distillation (`TTDistillation`, unmodified `DistillationRunner`) | **done** (`phase-8-4-done`): 1 chip, `1×2`, `2×4` (1.7–2.4× vs CPU e2e) |
| 8.5 | Post-v1: `RNNModel` (GRU, LSTM) with hand-written BPTT on device | **done** (`phase-8-5-done`): 1 chip, `1×2`, `2×4` (6.2–6.8× vs CPU at 4096 envs) |
| 0-b | Per-host device isolation + Host A (Desktop RTX 5090 + Blackhole p150a) bring-up | **done on Host A** (`phase-0b-done`): `ttnn 0.81.1` verified on KMD 2.12 / FW 19.15; Host B (QuietBox2) pending |
| Perf | Quick-win + v2 optimizations (Split-K `dW`, `core_grid`, traced `process_env_step` & `update.prep`, collapsed `PPOLosses`, opt-in `bfloat16` + `device_rng`, ADR-0008) | **done** (merged to `main`): **1.32–1.61×** exact fp32 and **2.14–2.72×** opt-in bf16 on p150a (**710k steps/s** on 1 chip) |
| 8.6 | Post-v1: `CNNModel` (Conv2d im2col gathers, MaxPool2d, AvgPool, checkpoints, JIT/ONNX) | **done on 1 chip** (`phase-8-6-done`): `cartpole_img` 500.0 vs 500.0; multi-chip pending Host B |
| 8.7 | Post-v1: `SAC` / FlashSAC (`TTSAC`, `OffPolicyRunner`, `SquashedGaussianDistribution`, `QMLPModel`, MSE & C51 categorical) | **done on 1 chip** (`phase-8-7-done`): upstream `v6.1.0`, **5.6–7.4×** vs CPU at Isaac scale, traced == eager bit for bit, 3-seed e2e PASS (`cartpole`/`pendulum`/`tracking12`), checkpoints + JIT/ONNX; multi-chip pending Host B |

## Performance highlights (traced fp32 HiFi4, algorithm time per iteration, 24 steps × `num_envs`)

All numbers preserve full fp32 parity (`docs/porting/TOLERANCES.md`) and traced == eager bit-identity. Full breakdowns and unfavorable small-batch regimes are in [`docs/porting/PERF.md`](docs/porting/PERF.md).

| `num_envs` | `hidden` | Upstream CPU (32T) | RTX 5090 (fp32 / TF32 / bf16) | Galaxy 8-chip (`2×4`) | p150a baseline | **p150a v2 fp32 (exact)** | **p150a v2 bf16+dev_rng** |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4,096 | `[512, 256, 128]` | 3,264 ms | 84 / 69 / 66 ms | 224 ms | 440 ms | **288 ms** (341k/s, **1.53×**) | **183 ms** (536k/s, **2.40×**) |
| 4,096 | `[1024, 1024, 512]` | 16,153 ms | 243 / 184 / 117 ms | 408 ms | 876 ms | **665 ms** (148k/s, **1.32×**) | **409 ms** (241k/s, **2.14×**) |
| 16,384 | `[512, 256, 128]` | 19,986 ms | 202 / 167 / 109 ms | 409 ms | 1,552 ms | **971 ms** (405k/s, **1.60×**) | **590 ms** (666k/s, **2.63×**) |
| 16,384 | `[1024, 1024, 512]` | 65,174 ms | 837 / 608 / 354 ms | 757 ms | 3,805 ms | **2,809 ms** (140k/s, **1.35×**) | **1,401 ms** (281k/s, **2.72×**) |
| 65,536 | `[512, 256, 128]` | 73,224 ms | 697 / 576 / 352 ms | **1,068 ms** (1.47M/s) | 6,021 ms | **3,729 ms** (422k/s, **1.61×**) | **2,215 ms** (**710k/s, 2.72×**) |
| 65,536 | `[1024, 1024, 512]` | 238,472 ms | 3,177 / 2,243 / 1,278 ms | **2,376 ms** (100× CPU) | 15,752 ms | **11,531 ms** (136k/s, **1.37×**) | **5,880 ms** (267k/s, **2.68×**) |

## Live Isaac Lab `v3.0.0` integration (RTX 5090 Newton ↔ Blackhole p150a over ZeroMQ `ipc://`)

Verified end-to-end with unmodified Isaac Lab `v3.0.0` (`torch 2.11+cu130`, `newton 1.6.1`, `rsl-rl-lib 5.5.1`) serving 4,096 GPU environments to `rsl_rl_tt.ppo:TTPPO` on 1× Blackhole p150a (`scripts/run_phase7_isaac.sh`, [`docs/porting/ISAAC_RUNBOOK.md`](docs/porting/ISAAC_RUNBOOK.md)):

| Task (4,096 envs) | Iters × Seeds | RTX 5090 GPU ref | Blackhole p150a TT | Bridge overhead | `play.py` 256-env eval + JIT/ONNX |
|---|---|---:|---:|---:|---|
| `Isaac-Cartpole` | 150 × 3 | 4.936 ± 0.010 (16.0 s) | **4.943** (26.7 s) **PASS** | 0.54 ms/step | **4.957** (300/300, 0 falls) |
| `Isaac-Velocity-Flat-AnymalD` | 300 × 3 | 16.13 ± 2.72 (155 s) | **18.98** (235 s) **PASS** | 1.20 ms/step (3.7%) | **23.40** (982/1000, 246/256 timeouts) |
| `Isaac-Velocity-Flat-G1` | 1500 × 1 | 28.37 (717 s) | **28.84** (1,256 s) **PASS** | 1.70 ms/step (4.9%) | **37.35** (1000/1000, **0 falls**) |

## Quickstart (per-host setup)

1. **Create `.venv`** with the pinned stack documented in [`docs/porting/ENV.md`](docs/porting/ENV.md) (Python 3.10, `torch==2.11.0+cpu`, `numpy==1.26.4`, `ttnn==0.81.1`, venv-local `sfpi 7.89.0`, `pip install -e .`).
2. **Configure allowed devices for your host** (git-ignored; never commit machine-specific BDFs):
   ```bash
   cp scripts/host_env.example.sh scripts/host_env.local.sh
   # Edit scripts/host_env.local.sh with your host's allowed /dev/tenstorrent/N -> PCI BDF mappings
   ```
3. **Run tests** (all device jobs go exclusively through `scripts/tt_run.sh`, which enforces private `/dev/tenstorrent` namespace masking, exclusive `flock`, and timeouts):
   ```bash
   source .venv/bin/activate
   pytest tests/tt -q                                                         # host-only suite (499 tests, no device)
   scripts/tt_run.sh --chips 0 --timeout 180 -- python -m pytest -m tt tests/tt/test_smoke_device.py -q
   scripts/run_phase8_final.sh                                                # full Phase 8 device verification chain
   ```

**Examples:** [`examples/`](examples/README.md) — [`g1_walk/`](examples/g1_walk/README.md) (Unitree G1 walking, MuJoCo CPU + 1/8 Blackhole chips) · [`anymal_stairs/`](examples/anymal_stairs/README.md) (128–4,096 ANYmal-D robots climbing stairs in parallel, Isaac Lab 3.0 on RTX 5090 + PPO on Blackhole p150a).

## Demo: 1,024 ANYmal-D robots climbing stairs — RTX 5090 sim + Blackhole p150a PPO

[![100-robot swarm: iteration 1 / iteration 351 / iteration 1500](docs/porting/demo_anymal_stairs/anymal_stairs.gif)](docs/porting/demo_anymal_stairs/anymal_stairs.mp4)

**100 parallel ANYmal-D robots per panel** across a 10×10 stadium of 3D pyramid stairs — left to right: **iteration 1** (untrained: all 100 robots collapse on the platforms, mean return `-26.0`), **iteration 351** (swarm walks onto stairs, `214` falls, mean return `+2.5`), **iteration 1500** (entire 100-robot swarm trots and turns in unison across the 3D stairs, `0` falls through the first 10 s / 10× fewer falls overall, mean return **`+12.0`**, linear velocity error `0.692 → 0.181 m/s`).
**[20 s RTX swarm progression video (MP4, 2.30 MB)](docs/porting/demo_anymal_stairs/anymal_stairs.mp4)** · [**run it yourself: `examples/anymal_stairs/`**](examples/anymal_stairs/README.md) · [full details & reproduction](docs/porting/demo_anymal_stairs/README.md).

Trained with 1,024 parallel ANYmal-D robots (`Isaac-Velocity-Rough-AnymalD --stairs-only`, 235-dim height-scanner obs, `[512, 256, 128]` MLP) simulated on **RTX 5090** (Isaac Lab 3.0 Newton) while **Blackhole p150a** trains PPO (`bf16`, **72 ms/iter update**): **1,500 iterations (36.9 M steps) in 12.7 min**, stair curriculum **0.0 → 3.28**, deterministic 256-robot eval **14.03 reward / 933.6 steps**, rendered in **Isaac Sim 6.2 RTX** (`scripts/render_anymal_demo.py`).

![ANYmal-D 1,024-robot parallel stairs learning curves](docs/porting/demo_anymal_stairs/curves.png)

## Demo: a Unitree G1 learns to walk on command — 1 chip (p150a) & 8 chips (Galaxy 2×4)

[![untrained / iteration 101 / iteration 1500](docs/porting/demo_g1/g1.gif)](docs/porting/demo_g1/g1.mp4)

Left to right: **initial** (untrained: falls after 1.6 s), **middle** (iteration 101: balances without moving), **final** (iteration 1500: follows 0.4 m/s, 0.8 m/s, and turning commands with 0 falls).
**[8-chip video (MP4, 20 s)](docs/porting/demo_g1/g1.mp4)** · **[1-chip p150a video (MP4, 20 s)](docs/porting/demo_g1/g1_1chip_p150a.mp4)** · [slow-motion gait close-up](docs/porting/demo_g1/gait.mp4) · [**run it yourself: `examples/g1_walk/`**](examples/g1_walk/README.md) · [full details & reproduction](docs/porting/demo_g1/README.md).

Both 1-chip and 8-chip runs use the **exact same global batch** (4,096 robots × 24 steps × 1,500 iterations = 147 M samples, unmodified `OnPolicyRunner` + `rsl_rl_tt.ppo:TTPPO`, MuJoCo on CPU):

| Configuration | Iteration | CPU sim | PPO alg | Final return | 0.4 m/s cmd | 0.8 m/s cmd | (0.5 m/s, +0.4 rad/s) | Falls (256 × 12 s) |
|---|---:|---:|---:|---:|---|---|---|---|
| Upstream PPO (CPU 32T, Galaxy) | 3.93 s | 0.88 s | 3.05 s | — | — | — | — | — |
| TT 8 chips (`2×4`, Galaxy, pre-opt) | 1.10 s | 0.84 s | 0.27 s | 83.0 | 0.39 m/s | 0.78 m/s | 0.51 m/s, 0.38 rad/s | **0** |
| **TT 1 chip (`1×1`, Desktop p150a, opt)** | **1.46 s** | 1.05 s | **0.41 s** | **81.2** | **0.38 m/s** | **0.73 m/s** | **0.49 m/s, 0.38 rad/s** | **0** |

![1-chip vs 8-chip G1 learning curves](docs/porting/demo_g1/curves_1chip_vs_8chip.png)

---

# Original rsl_rl README (upstream, unchanged)

# RSL-RL

**RSL-RL** is a GPU-accelerated, lightweight learning library for robotics research. Its compact design allows
researchers to prototype and test new ideas without the overhead of modifying large, complex libraries. RSL-RL can also
be used out-of-the-box by installing it via [PyPI](https://pypi.org/project/rsl-rl-lib/), supports multi-GPU training,
and features common algorithms for robot learning.

> Additional algorithms, models, and more, mainly contributed by the community, can be found on the
> [`extras`](https://github.com/leggedrobotics/rsl_rl/tree/extras) branch. This allows us to keep the core library on
> `main` minimal and easy to start with. To see a list of the additional features, please check the
> [Extras Documentation](https://leggedrobotics.github.io/rsl_rl/extras/).

## Key Features

- **Minimal, readable codebase** with clear extension points for rapid prototyping.
- **Robotics-first methods** including PPO and Student-Teacher Distillation.
- **High-throughput training** with native Multi-GPU support.
- **Proven performance** in numerous research publications.

## Learning Environments

RSL-RL is currently used by the following robot learning libraries:

- [Isaac Lab](https://github.com/isaac-sim/IsaacLab) (built on top of NVIDIA Isaac Sim)
- [Legged Gym](https://github.com/leggedrobotics/legged_gym) (built on top of NVIDIA Isaac Gym)
- [mjlab](https://github.com/mujocolab/mjlab) (built on top of MuJoCo Warp)
- [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) (built on top of MuJoCo MJX and Warp)

## Installation

Before installing RSL-RL, ensure that Python `3.9+` is available. It is recommended to install the library in a virtual
environment (e.g. using `venv` or `conda`), which is often already created by the used environment library (e.g.
Isaac Lab). If so, make sure to activate it before installing RSL-RL.

### Installing RSL-RL as a dependency

```bash
pip install rsl-rl-lib
```

### Installing RSL-RL for development

```bash
git clone https://github.com/leggedrobotics/rsl_rl
cd rsl_rl
pip install -e .
```

## Citation

If you use RSL-RL in your research, please cite the [paper](https://arxiv.org/abs/2509.10771):

```text
@article{schwarke2025rslrl,
  title={RSL-RL: A Learning Library for Robotics Research},
  author={Schwarke, Clemens and Mittal, Mayank and Rudin, Nikita and Hoeller, David and Hutter, Marco},
  journal={arXiv preprint arXiv:2509.10771},
  year={2025}
}
```
