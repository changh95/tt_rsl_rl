# Changelog

All notable milestones of **`tt_rsl_rl` (`rsl_rl_tt`)** — the Tenstorrent Blackhole (TTNN) training plugin for unmodified upstream [`leggedrobotics/rsl_rl`](https://github.com/leggedrobotics/rsl_rl).

## [v1.0.0] — 2026-12-19

First public release covering the full `rsl_rl v6.1.0` training stack on Tenstorrent Blackhole (`ttnn==0.81.1`), verified across **878 automated tests** (499 host + 349 device + 30 Metal trace / bf16 suites, 0 failures, zero tolerance relaxations) and live NVIDIA Isaac Lab `v3.0.0` integration.

### Highlights
- **Unmodified upstream plugin (`rsl_rl/` == `v6.1.0`):** `rsl_rl_tt` injects into unmodified `OnPolicyRunner`, `DistillationRunner`, and `OffPolicyRunner` via config (`class_name`), preserving bidirectional checkpoint compatibility (`load()` both ways) and TorchScript JIT / ONNX (`onnxruntime`) actor export.
- **Full v1 PPO stack (Phases 0–6):** Hand-written TTNN forward/backward, device `RolloutStorage` + GAE + shuffle, `EmpiricalNormalization`, `GaussianDistribution` (scalar/log std), per-model `clip_grad_norm`, device `TTAdam`, KL-adaptive LR, Metal trace capture/replay (**traced == eager bit for bit**), and synchronous multi-chip data parallel (`1×2`, `2×4` mesh with fp32 gather+sum collectives: **1.47M env-steps/s** and **69–100× vs CPU** on an 8-chip Galaxy tray).
- **Perf-v2 optimizations (ADR-0008):** Split-K + full `core_grid` weight-gradient matmuls, fused `relu`/`tanh`, traced `process_env_step` and `update.prep`, algebraic `PPOLosses` collapse, opt-in `dtype="bfloat16"` mixed precision (fp32 master weights, Adam, normalizers, GAE & losses), and opt-in `device_rng=True`: **1.32–1.61×** exact fp32 and **2.14–2.72×** bf16 speedup on a single Blackhole p150a (**710k env-steps/s**, **1.68–1.85× of RTX 5090 fp32** and **2.78–3.48× of RTX 5090 bf16 AMP**).
- **Live Isaac Lab `v3.0.0` integration (Phase 7):** ZeroMQ + raw float32 environment bridge (`rsl_rl_tt/bridge/`, `scripts/isaac_env_server.py`, `scripts/train_isaac.py`) running 4,096 GPU environments (RTX 5090 Newton ↔ Blackhole p150a over `ipc://` at **0.54–1.70 ms/step**, <5% overhead). All 3 benchmarks (`Isaac-Cartpole`, `Isaac-Velocity-Flat-AnymalD`, `Isaac-Velocity-Flat-G1`) PASS against RTX 5090 GPU reference and replay cleanly in official `play.py`.
- **Complete post-v1 feature set (Phases 8.1–8.7):**
  - **8.1** `HeteroscedasticGaussianDistribution` (state-dependent std; 1, 2, 8 chips)
  - **8.2** Random Network Distillation (`rnd_cfg`: traced intrinsic reward + predictor/target on device; 1, 2, 8 chips)
  - **8.3** Symmetry (`symmetry_cfg`: one-time affine probing + exact bf16-split device mirror maps; 1, 2, 8 chips)
  - **8.4** Student-Teacher Distillation (`TTDistillation` in unmodified `DistillationRunner`; 1, 2, 8 chips)
  - **8.5** Recurrent models (`RNNModel`: GRU & LSTM with fixed-shape device BPTT; 1, 2, 8 chips, **6.2–6.8× vs CPU** at 4,096 envs)
  - **8.6** Convolutional models (`CNNModel`: im2col gathers, MaxPool2d, AvgPool, checkpoints & JIT/ONNX; 1 chip)
  - **8.7** Soft Actor-Critic & FlashSAC (`TTSAC` in unmodified `OffPolicyRunner`: `SquashedGaussianDistribution` exact 6-op VJP, `QMLPModel` ensemble + Polyak targets, MSE & C51 categorical critics via stable `log_softmax` + exact `ttnn.scatter_add`, 3× `TTAdam`, host `ReplayBuffer` H-11, **5.6–7.4× vs CPU** at Isaac scale; 1 chip)
- **Runnable demos & progression videos:**
  - `examples/anymal_stairs/` — 1,024 ANYmal-D robots climbing 3D stairs (RTX 5090 Newton + Blackhole p150a `bf16`, 12.7 min, 72 ms/iter PPO update) with a 100-robot parallel swarm 3-stage Isaac Sim 6.2 RTX comparison video (`scripts/render_anymal_demo.py`).
  - `examples/g1_walk/` — Unitree G1 humanoid walking on command (MuJoCo CPU + 1 chip p150a & 8 chips Galaxy `2×4`, 0 falls).
- **Per-host device isolation & safety:** Private user+mount namespace `/dev/tenstorrent` masking (`scripts/tt_run.sh` + `scripts/ns_mask_dev.sh`), single guarded open entry point (`rsl_rl_tt/device.py`), git-ignored per-host `scripts/host_env.local.sh` (`scripts/host_env.example.sh`).

### Known deferred items (post-`v1.0.0`)
- Multi-chip (`1×2`, `2×4`) verification for `CNNModel` (8.6) and `TTSAC` (8.7), and multi-chip Perf-v2 scaling (pending multi-chip QuietBox2 hardware).
- Native `ttnn.conv2d` speed optimization for `TTCNN` (current exact 3-bf16 im2col gather prioritizes fp32 parity).
- `ResidualMLP` (BatchNorm), `QCNNModel`, and `symmetry_cfg` inside `TTSAC`.
