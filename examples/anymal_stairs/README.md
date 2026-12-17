# ANYmal-D climbing & descending stairs — RTX 5090 sim + Blackhole p150a PPO training

Parallel RL training of **128 – 4,096 ANYmal-D quadruped robots** walking up and down pyramid stairs and rough terrain (`Isaac-Velocity-Rough-AnymalD`, 235-dim height-scanner observation, `[512, 256, 128]` MLP, 12 joints):

- **Environment (RTX 5090 GPU):** Isaac Lab `v3.0.0` (`newton_mjwarp` or `isaacsim_physx` with Isaac Sim 6.2), served over local ZeroMQ `ipc://` (`scripts/isaac_env_server.py`).
- **Training (Blackhole p150a):** unmodified upstream `OnPolicyRunner` + `rsl_rl_tt.ppo:TTPPO` (`--dtype bfloat16 --device-rng` by default, or `--dtype float32` for exact v1 parity).

## 1. Train in parallel (one command)

```bash
# Headless: 1,024 robots on ascending & descending pyramid stairs (RTX 5090 Newton + Blackhole p150a bf16)
examples/anymal_stairs/run.sh --envs 1024 --iterations 1500 --stairs-only

# Full rough terrain (stairs up/down + boxes + slopes + rough hills), 1,024 robots
examples/anymal_stairs/run.sh --envs 1024 --iterations 1500

# Watch 128 or 1,024 robots learn to climb stairs LIVE in a 3D window while Blackhole p150a trains!
examples/anymal_stairs/run.sh --envs 128 --iterations 1500 --stairs-only --viz newton
# (Or `--physics isaacsim_physx --viz kit` for the full Omniverse Isaac Sim 6.2 viewport)
```

> Note: `--envs` must be a multiple of `32` per Tenstorrent chip (e.g. `128`, `256`, `1024`, `4096`).

## 2. Replay & record video of a Blackhole-trained checkpoint in Isaac Lab

Checkpoints saved by `TTPPO` (`model_*.pt`) are 100% upstream-compatible (`OnPolicyRunner.load()`, TorchScript, ONNX):

```bash
# Live interactive 3D playback (Newton viewer, no Tenstorrent chip needed)
examples/anymal_stairs/play.sh --checkpoint .run/examples/anymal_stairs/model_1499.pt --envs 64 --physics newton_mjwarp --viz newton

# Headless RTX-rendered MP4 video via Isaac Sim 6.2 (writes <checkpoint_dir>/videos/play/*.mp4)
examples/anymal_stairs/play.sh --checkpoint .run/examples/anymal_stairs/model_1499.pt --envs 64 --video --video-length 400
```
