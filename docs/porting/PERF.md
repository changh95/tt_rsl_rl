# PERF.md — Phase 5: one-chip performance (traced path)

All numbers: one Blackhole chip (tray 3, `/dev/tenstorrent/16`, 34 GB DRAM = 8 banks x 4.26 GB, compute grid 12 x 10), fp32 policy (HiFi4, TOLERANCES.md), ttnn 0.81.1,
host AMD EPYC 9354P (32 cores / 64 threads). Raw data: `docs/porting/measurements/bench_*.json`, `opprofile_*.json`, `probe_upload_device.json`; commands at the end.

## 1. Method

* **Algorithm cost only.** `scripts/bench_matrix.py` drives the unmodified `OnPolicyRunner`'s PPO (upstream CPU) or `TTPPO` with a NULL environment (pre-generated random
  observations, constant dones), so only the algorithm is measured: one iteration = 24 `act` + `process_env_step` + `compute_returns` + `update` (5 epochs x 4 mini-batches, upstream
  defaults). Shapes follow the `tracking12` task: actor obs 36, critic obs 84, 12 actions, ELU MLPs.
* The cost of the real CPU `tracking12` environment is listed separately (section 2, last column; `--env-cost`). Isaac Lab on a GPU host adds its own transfers (Phase 7).
* Median over 3 measured iterations after 2 warm-ups (TT: the warm-ups include JIT compilation, the eager first step and the trace captures; CPU: 1 warm-up, 3 iterations, 2 at 65536 envs).
  Upstream CPU uses 32 torch threads (the physical cores); at the smallest sizes fewer threads are faster, see section 5 (+-20 % run-to-run noise there).
* Device jobs run alone (no CPU benchmark in parallel). TT times of the traced path are wall times of the Python loop; the traced GAE and update replays are asynchronous, so their device time
  appears in the next blocking call (`returns_ms` is only the dispatch; look at the totals).

## 2. Headline: TT traced vs upstream CPU, per training iteration (24 steps x num_envs samples)

| num_envs | hidden | CPU ms | TT ms | speedup | TT act | TT process | TT update | TT env-steps/s | CPU env-steps/s | real env step cost (CPU) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | [512, 256, 128] | 3264 | 447 | **7.3x** | 79 | 36 | 332 | 220 k | 30 k | 38 ms |
| 4096 | [1024, 1024, 512] | 16153 | 913 | **17.7x** | 100 | 36 | 777 | 108 k | 6.1 k | 38 ms |
| 16384 | [512, 256, 128] | 19986 | 1469 | **13.6x** | 252 | 45 | 1172 | 268 k | 19.7 k | 121 ms |
| 16384 | [1024, 1024, 512] | 65174 | 3743 | **17.4x** | 339 | 24 | 3380 | 105 k | 6.0 k | 121 ms |
| 65536 | [512, 256, 128] | 73224 | 5522 | **13.3x** | 894 | 57 | 4567 | 285 k | 21.5 k | 391 ms |
| 65536 | [1024, 1024, 512] | 238472 | 12530 | **19.0x** | 1358 | 72 | 11096 | 126 k | 6.6 k | 391 ms |

(`process` = `process_env_step`, 24 calls; the last column is the real `tracking12` CPU environment for 24 steps, not included in either side.) With 16 mini-batches the largest
configuration takes 14.9 s (16.0x; measured one revision earlier, before the GAE trace): more, smaller mini-batches are slightly slower.

The remaining time is the `update`: 74-89 % of an iteration, compute / bandwidth bound (section 4).

## 2b. Desktop p150a (1 chip, Phase 0-b baseline)

Host A: Ubuntu 22.04.5 LTS, AMD Ryzen 9 7950X (32 threads), NVIDIA GeForce RTX 5090, one Blackhole p150a (PCIe x16, compute grid 11 x 10 = 110 cores vs Galaxy's 12 x 10 = 120, KMD 2.12.0, FW 19.15.0, ttnn 0.81.1, sfpi 7.89.0). Galaxy numbers above are kept untouched; raw data: `docs/porting/measurements/desktop_p150a_*.json`.

| host | num_envs | hidden | TT ms | TT act | TT process | TT update | TT env-steps/s | vs Galaxy 1-chip |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| desktop-p150a | 4096 | [512, 256, 128] | 440 | 46 | 15 | 380 | 224 k | 0.98x |
| desktop-p150a | 4096 | [1024, 1024, 512] | 876 | 72 | 15 | 789 | 112 k | 0.96x |
| desktop-p150a | 16384 | [512, 256, 128] | 1552 | 158 | 34 | 1358 | 253 k | 1.06x |
| desktop-p150a | 16384 | [1024, 1024, 512] | 3805 | 273 | 37 | 3492 | 103 k | 1.02x |
| desktop-p150a | 65536 | [512, 256, 128] | 6021 | 732 | 69 | 5216 | 261 k | 1.09x |
| desktop-p150a | 65536 | [1024, 1024, 512] | 15752 | 1920 | 70 | 13751 | 100 k | 1.26x |

Section profile (`--profile`, `[512, 256, 128]`, ms per iteration):
* 4096 envs (total 465 ms): update replay 363.1 (20x 18.15), act compute 19.5 (24x 0.81), process 18.0 (24x 0.75), act upload 15.9 (24x 0.66), shuffle 11.4, act download 9.3 (24x 0.39), normalizers 3.2, pack_table 2.7, compute_returns 2.7.
* 65536 envs (total 6106 ms): update replay 4963.6 (20x 248.18), act compute 350.6 (24x 14.61), act upload 203.9 (24x 8.50), shuffle 184.0, act download 108.7 (24x 4.53), process 107.2 (24x 4.47), pack_table 39.3, compute_returns 34.8, normalizers 26.8.

Faster host CPU / PCIe cuts `act` and `process` by ~30-55 % at 4096 envs compared to Galaxy, while the 11x10 compute grid makes the update ~14 % slower than Galaxy's 12x10 grid.

### Quick-win optimizations on Desktop p150a (fp32 parity & trace bit-identity preserved)

Seven fp32-exact optimizations (`tt/perf-quickwins`, raw data: `docs/porting/measurements/desktop_p150a_opt_*.json`):
1. `LazyPolicyProxy` for `get_policy()` (`OnPolicyRunner.learn()`'s per-iteration `.output_std` read no longer triggers H-6 weight downloads of actor + critic; `sync_to_torch(actor_only=True)` never downloads critic); chip-0-only `download(batch_sharded=False)` via `ttnn.get_device_tensors`.
2. 1-op fused activation backward in `TTMLP.backward` (`multiply(g, a, input_tensor_b_activations=...)`: ELU `[ADD_UNARY_SFPU(1), RELU_MAX(1)]`, tanh `[SQUARE, NEG, ADD_UNARY_SFPU(1)]`, ReLU `[GTZ]`), dropping pre-activation `z` from the forward cache (2.5x faster ELU backward + 50 % less activation DRAM).
3. Fused in-place `TTAdam.step` (5 fused ops/param using `input_tensor_{a,b}_activations` + `addcmul` + `output_tensor=`, zero `ttnn.copy`; 3.7x faster Adam on 17 params: 10.1 -> 2.7 ms) and in-place `clip_grad_norm`.
4. Pre-sliced persistent mini-batches populated once per `update()` before the epoch loop (tile-aligned scalar block sliced first), eliminating 5x redundant slicing across epochs.
5. `PPOLosses` / `TTGaussianDistribution` / `TTEmpiricalNormalization` micro-fusions: precomputed `neg_half_inv_var` + `neg_log_prob_const_sum`, `diff_sq` reuse, scalar `kl_const` for state-independent Gaussian, skipping `kl_mean` when `not adaptive`, precomputed `inv_std_eps`.
6. Traced `act` single upload when critic obs starts with actor obs groups (device ROW_MAJOR slice + pad), ROW_MAJOR sliced action D2H inside the trace, reusable non-inference host staging buffers.
7. `TTRNN`: hoisted `x @ W_ih + b_ih` and `dgi @ W_ih^T` out of the `for t in range(T)` loop into one batched matmul per layer.

| num_envs | hidden | before (p150a) ms | after (p150a) ms | speedup | update before -> after | act before -> after | env-steps/s after |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4096 | [512, 256, 128] | 440 | **353** | **1.25x** (-19.8 %) | 380 -> **291** | 46 -> **45** | **279 k** |
| 4096 | [1024, 1024, 512] | 876 | **706** | **1.24x** (-19.4 %) | 789 -> **622** | 72 -> **69** | **139 k** |
| 16384 | [512, 256, 128] | 1552 | **1222** | **1.27x** (-21.3 %) | 1358 -> **1062** | 158 -> **136** | **322 k** |
| 16384 | [1024, 1024, 512] | 3805 | **3199** | **1.19x** (-15.9 %) | 3492 -> **2917** | 273 -> **245** | **123 k** |
| 65536 | [512, 256, 128] | 6021 | **4819** | **1.25x** (-20.0 %) | 5216 -> **4090** | 732 -> **645** | **326 k** |
| 65536 | [1024, 1024, 512] | 15752 | **13463** | **1.17x** (-14.5 %) | 13751 -> **11537** | 1920 -> **1852** | **117 k** |

Section profile (`--profile`, `[512, 256, 128]`, ms per iteration):
* 4096 envs (total 367 ms vs 465): update replay 270.2 (20x 13.51 vs 18.15), act compute 20.0, shuffle+split 15.0, process 13.8, act upload 10.0 (vs 15.9), act download 6.2 (vs 9.3), normalizers 3.8, pack_table 2.7, compute_returns 2.6.
* 65536 envs (total 4882 ms vs 6106): update replay 3775.0 (20x 188.75 vs 248.18), act compute 360.9, shuffle+split 238.2, act upload 156.4 (vs 203.9), process 107.5, act download 59.7 (vs 108.7), pack_table 39.5, compute_returns 34.9, normalizers 26.7.

## 2c. Desktop RTX 5090 CUDA vs Blackhole p150a (same host, `rsl_rl v5.5.2`)

Upstream `rsl_rl v5.5.2` on NVIDIA GeForce RTX 5090 (`torch 2.11.0+cu130`, `NullEnv` on `cuda:0`, `scripts/bench_matrix.py --backend cuda`, median of 5 iterations after 2 warm-ups, raw data `docs/porting/measurements/desktop_rtx5090_*.json`) compared side by side against Desktop Blackhole p150a (1 chip, traced fp32 HiFi4):

| num_envs | hidden | RTX 5090 fp32 | RTX 5090 TF32 | RTX 5090 bf16 AMP | p150a TT (fp32) | gap vs fp32 | gap vs TF32 | gap vs bf16 AMP |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4096 | [512, 256, 128] | 84 ms | 69 ms | 66 ms | **353 ms** | 4.2x | 5.1x | 5.4x |
| 4096 | [1024, 1024, 512] | 243 ms | 184 ms | 117 ms | **706 ms** | 2.9x | 3.8x | 6.0x |
| 16384 | [512, 256, 128] | 202 ms | 167 ms | 109 ms | **1222 ms** | 6.0x | 7.3x | 11.2x |
| 16384 | [1024, 1024, 512] | 837 ms | 608 ms | 354 ms | **3199 ms** | 3.8x | 5.3x | 9.0x |
| 65536 | [512, 256, 128] | 697 ms | 576 ms | 352 ms | **4819 ms** | 6.9x | 8.4x | 13.7x |
| 65536 | [1024, 1024, 512] | 3177 ms | 2243 ms | 1278 ms | **13463 ms** | 4.2x | 6.0x | 10.5x |

Gap analysis (hardware DRAM bandwidth ratio: RTX 5090 1,792 GB/s GDDR7 vs Blackhole p150a ~512 GB/s GDDR6 = **3.5x**):
* On large MLPs in fp32 (`[1024, 1024, 512]`), p150a is already **2.9-4.2x** of RTX 5090 fp32 — close to the 3.5x DRAM bandwidth ratio.
* On narrower MLPs (`[512, 256, 128]`) and against `bf16 AMP`, the gap widens to **6.0-13.7x** due to: (1) unfused `ttnn.linear` + `ttnn.elu` forward DRAM roundtrips, (2) low core utilization in `dW = X^T @ G` matmuls (tiny M x N output tiles over huge K = 24k..393k without split-K), (3) DRAM-interleaved activations instead of Blackhole's 165 MB on-chip L1 SRAM (`110 cores x 1.5 MB`), (4) fp32 activation/table bandwidth vs opt-in `bf16` (2x narrower + 1-piece `ttnn.embedding` shuffle instead of 3-bf16 split), and (5) untraced `process_env_step` + eager `shuffle`. Both fp32 and opt-in `bf16` levers are scheduled next.

## 2d. Perf-v2 optimizations on Desktop p150a: BOTH fp32 (exact) and opt-in `bfloat16` (ADR-0008, 2026-12-16)

Conquered five concrete bottlenecks (`tt/perf-v2`, raw data `docs/porting/measurements/desktop_p150a_v2_*.json`):
1. **Split-K + full `core_grid` weight-gradient matmul (`TTContext.matmul_dw`)**: reshapes `[K, in] -> [S, K/S, in]` + batched `matmul(transpose_a=True, core_grid=grid)` + `sum(dim=0)` so all 110 Tensix cores stay active on narrow layers (`2.0-7.0x` faster in exact fp32, `2.7-11.5x` in bf16; identical precision). Also passes `core_grid` on `[1024->1024]` fp32 forward/dX (`1.52x` faster) and fuses `relu`/`tanh` into `ttnn.linear` (`1.23-1.25x`).
2. **Traced `process_env_step` + traced `update.prep` (`pack_table + shuffle + split`)**: ROW_MAJOR step scalar upload (no host tilize) + per-step trace writing directly into preallocated storage slots; persistent `uint32` permutation buffer (`upload_index_into`) + single trace covering `pack_table`, `shuffle`, and mini-batch `split_slice`; persistent normalizer `_rate` scalar.
3. **Exact `PPOLosses` algebraic collapse**: eliminates `neg_adv` via `input_tensor_a_activations=[NEG]` and collapses the 15-op clipped value loss backward to 6 mathematically identical ops (fusing `t2 = (v_clipped - returns)^2` and using `max(0.5*(gt + ge), |delta| <= clip)`).
4. **Opt-in `bfloat16` mixed precision (`tt_cfg["dtype"] = "bfloat16"`, ADR-0008)**: bf16 hidden layers + shadow weights + bf16 normalizer forward + hybrid `[obs_bf16 | 2-bf16-split(tail_fp32)]` shuffle while keeping fp32 master weights, Adam moments, normalizer updates, GAE, losses, and checkpoints.
5. **Opt-in on-device RNG (`tt_cfg["device_rng"] = True`)**: `ttnn.randn` into persistent `act.noise` outside the act trace (`0.47 -> 0.04 ms` at 4096 envs, `8.65 -> 0.07 ms` at 65536 envs).

*(Measured lesson on L1 SRAM: placing `memory_config=L1_MEMORY_CONFIG` on `ttnn.linear` outputs at `rows=4096, out=1024` forced TTNN onto a slow non-multicast kernel, regressing `act` 69 -> 199 ms; keeping DRAM-interleaved linear outputs avoided the regression and dropped `4096 x [512,256,128]` bf16 from 235 -> 183 ms and `[1024,1024,512]` bf16 from 771 -> 409 ms.)*

| num_envs | hidden | 0-b base | QW fp32 | **v2 fp32 (exact)** | **v2 bf16 (parity rng)** | **v2 bf16 + dev_rng** | speedup vs 0-b (fp32 / bf16) | RTX 5090 (fp32 / TF32 / bf16) | gap vs 5090 (bf16 vs bf16 / fp32) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | [512, 256, 128] | 440 ms | 353 ms | **288 ms** (341k/s) | **190 ms** (516k/s) | **183 ms** (**536k/s**) | **1.53x / 2.40x** | 84 / 69 / 66 ms | **2.78x** / **2.18x** |
| 4096 | [1024, 1024, 512] | 876 ms | 706 ms | **665 ms** (148k/s) | **415 ms** (237k/s) | **409 ms** (**241k/s**) | **1.32x / 2.14x** | 243 / 184 / 117 ms | **3.48x** / **1.68x** |
| 16384 | [512, 256, 128] | 1552 ms | 1222 ms | **971 ms** (405k/s) | **611 ms** (644k/s) | **590 ms** (**666k/s**) | **1.60x / 2.63x** | 202 / 167 / 109 ms | **5.42x** / **2.92x** |
| 16384 | [1024, 1024, 512] | 3805 ms | 3199 ms | **2809 ms** (140k/s) | **1423 ms** (276k/s) | **1401 ms** (**281k/s**) | **1.35x / 2.72x** | 837 / 608 / 354 ms | **3.96x** / **1.67x** |
| 65536 | [512, 256, 128] | 6021 ms | 4819 ms | **3729 ms** (422k/s) | **2314 ms** (680k/s) | **2215 ms** (**710k/s**) | **1.61x / 2.72x** | 697 / 576 / 352 ms | **6.29x** / **3.18x** |
| 65536 | [1024, 1024, 512] | 15752 ms | 13463 ms | **11531 ms** (136k/s) | **5947 ms** (264k/s) | **5880 ms** (**267k/s**) | **1.37x / 2.68x** | 3177 / 2243 / 1278 ms | **4.60x** / **1.85x** |

* **Verification:** full fp32 Phase 8 single-chip verification chain passed unchanged (**329 device + 23 trace across all 7 suites + 484 host tests**, zero tolerance changes); `tests/tt/test_tt_bf16.py` (4/4: bf16 traced == eager bit for bit, upstream checkpoint reload, `device_rng`).
* **End-to-end 3-seed learning parity in bf16 traced mode (`docs/porting/tt_runs_bf16/` vs golden CPU):** cartpole **500.0** vs 500.0 (6.4 s/run vs 20 s CPU = 3.1x), pendulum **-151.2** vs -152.1 +- 2.4 (14.8 s vs 50 s = 3.4x), tracking12 **191.9** vs 190.7 +- 1.4 (34.0 s vs 230 s = **6.8x**) — all PASS.

## 3. What the trace buys

Eager TT (same code, `trace` off) vs traced, 4096 envs: [512, 256, 128]: 833 -> 447 ms (**1.87x**; update 715 -> 332, act 91 -> 79); [1024, 1024, 512]: 901 -> 913 ms (**1.0x**).
A trace removes the per-op host dispatch (about 550 ops per mini-batch step, ~170 per GAE, ~120 per act step; one replay of the act graph is 0.8 ms against ~10 ms eager). It pays where the device
is dispatch bound (small batches or small networks) and does nothing where the device is busy (large hidden sizes). The traced path is bit-identical to the eager one (`tests/tt/test_tt_trace.py`).

Earlier Phase 5 steps (4096 envs, [512, 256, 128], algorithm only): CPU 3.2 s; TT untraced 2.34 s; exact bf16-split `embedding` shuffle instead of `gather` (T-12) 1.05 s; persistent state + trace,
host-side TILE -> ROW_MAJOR upload change, composed ELU backward, traced GAE: 0.45 s.

## 4. Where the time goes

Iteration breakdown (`--profile`: every section is bracketed by a device synchronisation, so the sum is the iteration; ms per iteration):

| section | 4096 envs | share | 65536 envs | share |
|---|---:|---:|---:|---:|
| `update`: mini-batch step replays (20) | 315 | 66 % | 4310 | 75 % |
| `process_env_step` (H2D reward/done, 24x) | 36 | 8 % | 130 | 2 % |
| `act`: obs + noise upload (H2D, 24x) | 32 | 7 % | 384 | 7 % |
| `act`: compute (trace replay, 24x) | 20 | 4 % | 262 | 5 % |
| `act`: download actions (D2H, 24x) | 18 | 4 % | 187 | 3 % |
| `update`: shuffle gather | 12 | 3 % | 183 | 3 % |
| `update`: normalizer update | 6 | 1 % | 27 | 0.5 % |
| `compute_returns` (GAE trace) + `pack_table` | 6 | 1 % | 75 | 1 % |
| total | 474 | | 5767 | |

(Real `tracking12` env step: 38 ms / 391 ms on top, if it runs on the same host.) Host <-> device traffic per iteration: 4096 envs 90 MB up (observations, noise, reward/done, permutation) and
12.6 MB down (actions); 65536 envs 1.44 GB up and 0.20 GB down. Only the allow-listed transfers occur (H-1..H-8, counted in every JSON; nothing else crosses).

Op profile of one eager mini-batch step (`scripts/profile_ops.py`, every ttnn op bracketed by a device sync, warm program cache; 65536 envs = 393216 rows per mini-batch, [512, 256, 128]):
step 216 ms. `matmul` 14 calls 59 ms + `linear` 8 calls 32 ms (91 ms, 28 %; ~10 TFLOP/s fp32), `multiply` 149 calls 54 ms, `square` 40 calls 21 ms, `exp` 7 calls 21 ms, `elu` 6 calls 19 ms,
`minimum` 9 calls 19 ms, `add` 97 calls 14 ms, ... A full-activation element-wise pass over a 393216 x 512 fp32 tensor takes ~3 ms (read + write 1.6 GB: DRAM bandwidth bound). For
[1024, 1024, 512] at 16 mini-batches: step 166 ms, `matmul` 56 + `linear` 43 ms. The hardware profiler was not used (its environment variables belong to `scripts/tray_env.sh`).

Optimisations found by these measurements (all keep results bit-identical to the previous revision or within the existing tolerances):
* exact fp32 shuffle through 3 bf16 pieces + `ttnn.embedding` (T-12): 40x on the gather, 2.34 s -> 1.05 s per iteration at 4096 envs;
* persistent device state + one captured trace per mini-batch step, per act step and for the GAE (T-15, T-16);
* ROW_MAJOR host uploads, tilized on the device inside the trace: the host-side TILE conversion cost 25 ms per 65536 x 64 fp32 upload against 5 ms for the write itself
  (`probe_upload_device.json`): act upload 74 -> 16 ms per step at 65536 envs;
* `ttnn.elu_bw` replaced by `g * exp(min(z, 0))`: `elu_bw` took 15.5 ms per call (29 % of an update step, 5x its own forward); step 257 -> 216 ms, and the 65536 x [1024, 1024, 512]
  configuration now also fits with the upstream default of 4 mini-batches (it ran out of DRAM before).

## 5. Unfavourable regimes

| num_envs | hidden | CPU ms (32 threads) | CPU best ms (threads) | TT ms | TT vs CPU best |
|---:|---|---:|---:|---:|---:|
| 256 | [64, 64] | 141 | 113 (1) | 99 | 1.1x |
| 256 | [512, 256, 128] | 266 | 266 (32) | 125 | 2.1x |
| 1024 | [64, 64] | 210 | 211 (32) | 133 | 1.6x |
| 1024 | [512, 256, 128] | 742 | 696 (32) | 185 | 3.8x |

* The device has a FIXED cost per iteration of ~100 ms (256 envs, [64, 64]: 24 act round trips of ~0.8 ms, 24 `process_env_step` of ~1.2 ms, 20 replayed update steps of ~2.5 ms): at 256 envs with a
  [64, 64] network the TT iteration is at break-even with a single CPU thread (99 vs 113 ms), and a smaller problem would lose to the CPU. Training small tasks on the device is not worth it.
* Per-step latency matters if the environment is remote: each environment step needs one act round trip (upload obs + noise, replay, download actions) of ~3 ms at 4096 envs and ~35 ms at 65536 envs
  (section 4, divided by 24).
* Device memory (34 GB) bounds the batch: the rollout slots, the packed table and the shuffled table scale with `num_envs x steps x 256 columns x 4 B` (1.6 GB each at 65536 envs) and the
  mini-batch activations with `rows x hidden`; 65536 x [1024, 1024, 512] with 4 mini-batches is the largest configuration that was run and fits.
* The first iteration of a run costs more than the later ones (eager first steps, program cache, trace captures): 1.8 s against 0.45 s at 4096 envs with the kernels already built
  (a cold kernel cache in `.run/ttnn_cache` adds the JIT compilation; not measured separately).

## 6. Precision experiments (BRIEF: "only if learning parity holds")

* Math fidelity of matmuls / reductions, HiFi4 (default) vs HiFi2 vs LoFi, [512, 256, 128]: 4096 envs 523 / 517 / 516 ms, 65536 envs 6309 / 6373 / 6263 ms: **no speed-up** (1.00-1.01x). The update is not
  limited by the multiply passes, so lowering the fidelity only costs accuracy (matmul rel error 1.2e-3 -> 7.2e-3 -> 3.1e-2, TOLERANCES.md); the learning-parity runs were therefore not made.
  Option: `tt_cfg["math_fidelity"]`.
* bf16 activations / parameters were NOT tried: element-wise passes over the activations are DRAM-bandwidth bound (section 4), so bf16 storage could shorten them, but it changes every tolerance
  of TOLERANCES.md and needs dtype plumbing through all modules and a learning-parity study; it is the main remaining lever for the update (upper bound: about 2x on the bandwidth-bound part).
  Not part of v1 (fp32 policy, BRIEF 3.4).

## 7. Phase 5 criteria

* act, update and GAE are traced with preallocated persistent buffers (T-15: every tensor that survives a replay is allocated before the first capture, `TTPPO` refuses to be built while another
  algorithm's captured traces are alive on the mesh); traced == eager bit for bit on cartpole and tracking12 (4 iterations, all device state), after `load()`, and the rollout storage is not
  overwritten by replays (`tests/tt/test_tt_trace.py`, 5 tests).
* The Phase 2-4 suites pass again (157 device tests on the eager path, 360 host tests) and the Phase 4 end-to-end criterion is met on the TRACED path: `docs/porting/tt_runs_trace/`
  (3 envs x 3 seeds): cartpole 500.0 (golden 500.0, threshold 475.0), pendulum -152.2 (-152.1, -159.7), tracking12 191.6 (190.7, 181.2), no NaN/Inf; wall time per run 14 s / 36 s / 77 s
  (eager TT 68 / 143 / 322 s, upstream CPU 20 / 50 / 230 s).
* Iteration breakdown, op profile, the benchmark matrix with the unfavourable regimes and the precision experiments: sections 2-6.

## 7b. Multi-chip scaling (Phase 6, data parallel on the tray)

Same benchmark (null env, algorithm cost per iteration, traced path), `--mesh 1x2` (chips 16, 17) and `--mesh 2x4` (all eight chips of tray 3); `num_envs` is the TOTAL over the chips, the batch is sharded
over them (every chip needs a multiple of 32 environments). The gradients are averaged over the chips with `all_gather` along every mesh axis + fp32 `ttnn.sum` (ADR-0004 A-1), ~40 collective ops per mini-batch step
inside the trace. The 1-chip column is the Phase 5 matrix (a repeat of 4096 x [512, 256, 128] gave 446 ms against 447 ms: the single-chip path did not change).

| num_envs | hidden | chips | TT ms | act | process | update | env-steps/s | speed-up vs 1 chip | efficiency |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | [512, 256, 128] | 1 / 2 / 8 | 447 / 318 / 224 | 79 / 65 / 63 | 36 / 36 / 40 | 332 / 216 / 121 | 220 k / 309 k / 439 k | 1.0 / 1.40 / 2.00 | 100 / 70 / 25 % |
| 4096 | [1024, 1024, 512] | 1 / 2 / 8 | 913 / 675 / 408 | 100 / 91 / 51 | 36 / 37 / 22 | 777 / 546 / 335 | 108 k / 146 k / 241 k | 1.0 / 1.35 / 2.24 | 100 / 68 / 28 % |
| 16384 | [512, 256, 128] | 1 / 2 / 8 | 1469 / 883 / 409 | 252 / 199 / 141 | 45 / 45 / 41 | 1172 / 637 / 228 | 268 k / 446 k / 962 k | 1.0 / 1.66 / 3.59 | 100 / 83 / 45 % |
| 16384 | [1024, 1024, 512] | 1 / 2 / 8 | 3743 / 2152 / 757 | 339 / 252 / 125 | 24 / 46 / 28 | 3380 / 1854 / 604 | 105 k / 183 k / 519 k | 1.0 / 1.74 / 4.94 | 100 / 87 / 62 % |
| 65536 | [512, 256, 128] | 1 / 2 / 8 | 5522 / 3010 / 1068 | 894 / 650 / 351 | 57 / 48 / 53 | 4567 / 2309 / 663 | 285 k / 523 k / **1.47 M** | 1.0 / 1.83 / 5.17 | 100 / 92 / 65 % |
| 65536 | [1024, 1024, 512] | 1 / 2 / 8 | 12530 / 7893 / 2376 | 1358 / 986 / 395 | 72 / 73 / 57 | 11096 / 6809 / 1923 | 126 k / 199 k / 662 k | 1.0 / 1.59 / **5.27** | 100 / 79 / 66 % |

* The update scales with the chips where there is work to share (65536 envs [512, 256, 128]: 4567 -> 2309 -> 663 ms, 6.9x on 8 chips); what limits the whole iteration is the part that is NOT sharded: the host loop of one `act` + one
  `process_env_step` per environment step (tens of ms per iteration, independent of the chip count; ~63 + 40 ms at 4096 envs on 8 chips), the per-mini-batch gradient exchange (a 512 x 256 gradient costs 0.26 ms on 2 chips and 0.37 ms on
  8, a 1024 x 1024 one 1.7 / 2.6 ms, T-17; estimated from these probe times: ~9 ms per mini-batch step for the [1024, 1024, 512] networks on 8 chips, ~10 % of a 96 ms step; not measured in place) and the smaller per-chip matmuls.
* So a small batch does not benefit from many chips (4096 envs: 2.0-2.2x on 8 chips), a large one does (65536 envs: 5.2-5.3x, 1.47 M environment steps per second at [512, 256, 128]). Use as many chips as the
  batch can keep busy: roughly >= 8k environments per chip.
* Upstream's CPU at 65536 envs needs 73 s ([512, 256, 128]) / 238 s ([1024, 1024, 512]) per iteration: the full tray is **69x / 100x** faster than the CPU baseline at that size (1.07 s / 2.38 s).

Learning on several chips (`docs/porting/tt_runs_mesh_1x2/`, `tt_runs_mesh_2x4/`, traced path, 3 envs x 3 seeds each, replicas checked every 10 updates): the Phase 4 criterion is met on both meshes, no NaN/Inf: cartpole 476.8
(1x2; seed 0 collapsed late, see below) / 499.9 (2x4) [golden 500.0, threshold 475.0], pendulum -151.8 / -151.8 [-152.1, -159.7], tracking12 191.1 / 193.4 [190.7, 181.2]. Wall time per run on 8 chips 12-23 s / 30-36 s /
64-72 s (1 chip, traced: 14 / 36 / 77 s: the host environment and noise dominate these small tasks).

Late collapse on cartpole. With a maximum reward of 500 reached, PPO with the adaptive learning rate at its cap (0.01) can lose the policy again (critic divergence: value loss 1 -> 450). It also happens on ONE chip and is
not specific to the mesh: seeds 3-20 collapsed 2 of 18 (1 chip), 5 of 18 (1x2), 1 of 18 (2x4) (`measurements/stability_cartpole_*.json`; Fisher exact p = 0.40 for 1x2 vs 1 chip, 1.0 for 2x4 vs 1 chip: no trend with the chip count). The
criterion of Phase 4 averages three seeds and was met; the CPU golden runs (3 seeds) did not collapse.

## 7c. Environment bridge (Phase 7, ADR-0003)

The environment lives on another host (Isaac Lab on a GPU machine) or in another process; `RemoteVecEnv` (TT host) talks to `serve(env, endpoint)` over ZeroMQ with a JSON header and raw float32 buffers
(`rsl_rl_tt/bridge/`). Round trip of ONE step on loopback (server in its own process, `scripts/bench_bridge.py`, median of 100 steps; payload = actions down, observations of the tracking12 shapes, rewards, dones and
time-outs up: 342 bytes per environment):

| num_envs | MB per step | ZeroMQ tcp (the bridge) ms | ZeroMQ ipc ms | raw TCP socket, no serialisation ms | ZeroMQ + pickle ms | bridge throughput | bridge cost per iteration (24 steps) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 0.10 | 0.63 | 0.45 | 0.04 | 1.6 | 0.2 GB/s | 15 ms |
| 4096 | 1.60 | 0.88 | 0.69 | 0.25 | 4.2 | 1.8 GB/s | 21 ms |
| 16384 | 6.39 | 4.46 | 3.88 | 0.97 | 8.2 | 1.4 GB/s | 107 ms |
| 65536 | 25.56 | 8.87 | 11.86 | 5.01 | 74.6 | 2.9 GB/s | 213 ms |

* The bridge costs 0.6-0.9 ms per step up to 4096 environments (5 % of a TT iteration at 4096 environments: 21 ms of 447 ms on one chip; 15 % at 256 environments: 15 of 99 ms) and 8.9 ms at 65536 environments (213 ms of an 8-chip iteration of 1068 ms: 20 %,
  on loopback; a real network adds its latency and divides the bytes by its bandwidth: ~25.6 MB per step is 20 ms at 10 GbE).
* Raw buffers beat pickling the same tensors by 2.6x (256 envs) to 8x (65536 envs); the gap to a bare socket (0.04-5 ms) is ZeroMQ's fixed cost (~0.6 ms) and the single copy into the tensors. gRPC and Arrow Flight were
  NOT measured: they would add `grpcio` / `pyarrow` to the Isaac Lab Python (a dependency and version risk on the GPU host) for a transport whose loopback cost is already a few percent of an iteration.
  Shared memory only helps if both processes are on one host, which is the same-host case that needs no bridge at all.
* End to end on loopback with the user-facing scripts (`isaac_env_server.py --local-env tracking12` + `train_isaac.py`, TTPPO on one chip, traced, 300 iterations): 83 s against 77 s with the environment in process;
  7200 steps, mean round trip 2.1 ms (it includes the 2048-environment step of the CPU environment itself), 0.7 GB sent and 5.0 GB received. The recorded run reproduces the in-process run in every logged scalar
  (`docs/porting/isaac_loopback/`, `tests/tt/test_bridge.py`).

### Live Isaac Lab v3.0.0 integration on Host A (RTX 5090 Newton <-> Blackhole p150a ZeroMQ `ipc://`, 2026-12-15)

Same-host integration (`scripts/run_phase7_isaac.sh`): Isaac Lab `v3.0.0` (Python 3.12, `torch 2.11.0+cu130`, `newton 1.6.1`, `rsl-rl-lib 5.5.1`) serves 4,096 GPU environments over `ipc://` to Python 3.10 `.venv` (`rsl_rl v5.5.2`, `ttnn 0.81.1`, 1x Blackhole p150a traced fp32). Every task compared against unmodified Isaac Lab GPU reference training on the same RTX 5090 (Phase 4 criterion, `docs/porting/isaac_phase7/*.{json,png}`), plus TT checkpoint replay & JIT/ONNX export via official Isaac Lab `play.py`:

| Task (4,096 envs, Newton) | Iters × Seeds | GPU ref reward (time) | TT p150a reward (time) | Pass? | TT `play.py` 256-env eval | Step RTT = env + bridge |
|---|---|---:|---:|---|---:|---|
| `Isaac-Cartpole` (`[32,32]`, 16 steps) | 150 × 3 | 4.936 ± 0.010 (**16.0 s**) | **4.943** (**26.7 s**, 178 ms/it) | **PASS** | **4.957** (300/300, 0 falls) | 3.86 = 3.33 + **0.54 ms** (0.11 MB/step) |
| `Isaac-Velocity-Flat-AnymalD` (`[128,128,128]`, 24 steps) | 300 × 3 | 16.13 ± 2.72 (**155 s**) | **18.98** (**235 s**, 782 ms/it) | **PASS** | **23.40** (982/1000, 246/256 timeouts) | 20.09 = 18.89 + **1.20 ms** (1.05 MB/step) |
| `Isaac-Velocity-Flat-G1` (`[256,128,128]`, 37 DoF, 24 steps) | 1500 × 1 | 28.37 (**717 s**, 478 ms/it) | **28.84** (**1,256 s**, 838 ms/it) | **PASS** | **37.35** (1000/1000, **0 falls**) | 19.20 = 17.51 + **1.70 ms** (2.75 MB/step) |

Per-iteration latency breakdown on Host A (ms/iter, unprofiled `env`/`bridge` from full runs + TT sections from 20-iter `--profile` runs):
* **`Isaac-Cartpole`** (178 ms/iter): GPU env 53.3 ms (30 %) · ZeroMQ `ipc://` bridge 8.6 ms (5 %) · TT `act` 16.2 ms (upload 5.8 + compute 5.6 + download 4.7) · TT `process` 14.4 ms · TT `returns` 4.5 ms · TT `update` 75.5 ms (20 replays 64.9 + shuffle 8.2 + pack 2.1).
* **`Isaac-Velocity-Flat-AnymalD`** (782 ms/iter): GPU env 453.4 ms (58 %) · ZeroMQ `ipc://` bridge 28.8 ms (3.7 %) · TT `act` 31.1 ms (upload 10.2 + compute 12.2 + download 8.7) · TT `process` 32.8 ms · TT `returns` 6.6 ms · TT `update` 197.0 ms (20 replays 181.9 + shuffle 12.3 + pack 2.7).
* **`Isaac-Velocity-Flat-G1`** (838 ms/iter): GPU env 420.2 ms (50 %) · ZeroMQ `ipc://` bridge 40.7 ms (4.9 %) · TT `act` 38.9 ms (upload 13.8 + compute 16.3 + download 8.8) · TT `process` 34.2 ms · TT `returns` 6.3 ms · TT `update` 230.0 ms (20 replays 210.3 + shuffle 16.4 + pack 3.3).

On both locomotion tasks (`AnymalD` and `G1`), **ZeroMQ `ipc://` bridge overhead is under 5 %** of iteration time (1.20–1.70 ms/step), and GPU physics (`env.step`) accounts for 50–58 % of wall time.

## 7d. What RND costs (Phase 8.2, post-v1)

`tracking12`, 2048 environments x 24 steps, hidden [128, 128, 64], RND predictor / target [64, 64] -> 16 outputs on the `policy` group (36 dimensions), with state and reward normalisation, one chip, traced, ms per iteration (20 iterations after
5 warm-up iterations; the section timer adds a few % of device syncs; the two `iteration` rows are without it):

| | without RND | with RND |
|---|---:|---:|
| iteration | **235** | **308** (+31 %) |
| PPO update replay (20 traced mini-batch steps) | 121 | 152 (+31: the predictor's forward / backward / Adam is ~1.5 ms of ops per step) |
| `process_env_step` (host staging, reward add, download) | 21 | 44 (of which the RND reward: 21: one trace replay + one observation upload + the download of the intrinsic reward) |
| `act` (upload of the observations, replay, download of the actions) | 38 | 35 |

The first version ran the reward path eagerly (about 30 ops per environment step): 114 ms per iteration for the reward alone, +67 % for the iteration. Tracing it (the warm-up on clones of the state, see `DECISIONS.md` ADR-0007 A-2) took it to 21 ms. Left on the table: the observation of the new
state is uploaded twice (once for the reward, once by the next `act`), and the predictor's step could share the actor's tilized input when the RND state is the actor's observation. (Measured by a scratch script around `SectionTimer`; `scripts/train_tt.py --rnd` writes the wall times of the end-to-end runs: `docs/porting/tt_runs_rnd`.)

## 7e. What the symmetry extension costs (Phase 8.3, post-v1)

`tracking12`, 2048 environments x 24 steps, one chip, traced, ms per iteration (20 iterations after 5 warm-up iterations; the extension with 2 copies: data augmentation AND the mirror loss):

| | without | with symmetry (K = 2) |
|---|---:|---:|
| iteration | **209** | **289** (+38 %) |
| PPO update replay | 121 | 191 (each mini-batch has twice the rows; the mirror loss adds one reduction and one small matmul per step) |
| `update.pack_table` (incl. the mirrored copies of the whole rollout: 3 x 3 bf16 matmuls) | 1.5 | 4.3 |
| rollout (act, process_env_step) | unchanged | unchanged |

The rollout is not touched; the update's cost grows with the number of copies (K = 4: the mini-batches have four times the rows).

## 7f. Recurrent models (Phase 8.5, post-v1)

The partially observable cart-pole (`cartpole_po`), one layer, actor AND critic recurrent, 24 steps per environment, 4 mini-batches x 5 epochs, one chip traced vs upstream PPO with its recurrent mini-batch generator on the CPU (16 threads), seconds per iteration (3 warm-up iterations, then 6 / 3 timed):

| | TT traced | upstream CPU | factor |
|---|---:|---:|---:|
| 512 environments, GRU 64 | 0.378 | 0.632 | 1.7x |
| 4096 environments, GRU 256 | 0.884 | 6.05 | **6.8x** |
| 4096 environments, LSTM 256 | 0.990 | 6.09 | **6.2x** |

At 4096 environments, GRU 256 the PPO update replay (20 mini-batch steps: each one the 24-step forward, the hand-written BPTT through 24 steps and the optimizer step) is 703 ms of the 884 ms; the rollout (act 41 + 15 + 12, process_env_step 44) is the rest. The update is a long chain of small ops (the recurrence cannot be batched over time), which is why small
networks gain little (1.7x) while the CPU's cost grows with the batch (6 s). The end-to-end runs of `docs/porting/` (512 environments, GRU 64, 150 iterations, six seeds): TT 73.7 s per run, CPU 90.9 s (GRU); LSTM 62.2 s vs 51.8 s: at this size the CPU environment and the small kernels dominate, no speed-up is claimed there.

## 7g. Convolutional models (`CNNModel`, Phase 8.6, post-v1)

`cartpole_img` (2 x 8 x 8 image + 2D velocity vector, two 3x3 ELU convolutions stride 1 & 2, 8 channels, MLP head [64]), 512 environments x 24 steps, 4 mini-batches x 5 epochs, 100 iterations, Desktop p150a (1 chip traced) vs upstream CPU (Ryzen 9 7950X, 8 threads):
* Wall time per 100-iteration run (3 seeds): TT traced **351.8 s** (~3.51 s/iter: collection 0.35 s, update 3.16 s) vs upstream CPU **81.7 s** (~0.82 s/iter) — **0.23x** (slower than CPU at this small size).
* Why: `TTCNN` implements Conv2d via exact 3-bf16 im2col gathers (`ttnn.embedding` x 9 kernel offsets per layer forward + 9 adjoint gathers backward) for exact fp32 parity; at 8x8 images / 8 channels the gather+recombine overhead dominates the tiny matmuls. Native `ttnn.conv2d` is the future speed lever once fp32/bf16 parity is studied. End-to-end learning parity passes cleanly (500.0 vs 500.0 +- 0.0 across all 3 seeds).

## 7h. Soft Actor-Critic (`TTSAC` / FlashSAC, Phase 8.7, post-v1)

Isaac-scale asymmetric `tracking12` (`obs_a=36`, `obs_c=84`, `act=12`, actor `[512, 256, 128]` + 2× online & 2× target critics `[512, 256, 128]`, `num_envs=1024`, `num_steps=8`, `batch_size=2048`, `num_updates=16`, `actor_update_interval=2`, `K=101` bins for C51 categorical), Desktop p150a (1 chip) vs upstream CPU (Ryzen 9 7950X, 16 threads):

| Mode | Critic loss | `update()` (16 grad steps) | ms / grad step | Full iteration (incl. CPU env) | vs CPU `update()` | Trace speedup |
|---|---|---:|---:|---:|---:|---:|
| Upstream CPU (16T) | MSE | 565.5 ms | 35.34 ms | 571.3 ms | 1.0× | — |
| TT p150a fp32 eager | MSE | 487.2 ms | 30.45 ms | 512.9 ms | 1.2× | 1.0× |
| **TT p150a fp32 traced** | **MSE** | **85.1 ms** | **5.32 ms** | **112.1 ms** | **6.6×** | **5.7×** |
| **TT p150a bf16 traced** | **MSE** | **75.9 ms** | **4.74 ms** | **97.2 ms** | **7.4×** | **6.5×** |
| Upstream CPU (16T) | Categorical (K=101) | 608.0 ms | 38.00 ms | 640.8 ms | 1.0× | — |
| TT p150a fp32 eager | Categorical (K=101) | 567.3 ms | 35.46 ms | 593.2 ms | 1.1× | 1.0× |
| **TT p150a fp32 traced** | **Categorical (K=101)** | **108.4 ms** | **6.78 ms** | **131.4 ms** | **5.6×** | **5.2×** |
| **TT p150a bf16 traced** | **Categorical (K=101)** | **96.4 ms** | **6.03 ms** | **123.5 ms** | **6.3×** | **6.2×** |

End-to-end 3-seed FlashSAC (`categorical`, `K=51`, `hidden=[128, 128]`, `num_envs=512`, `num_updates=16`, `batch_size=512/1024`, traced fp32, `docs/porting/tt_runs_sac/` vs `docs/porting/golden_sac/`):
* `cartpole` (200 iters): TT **480.96** (`11.8 s/seed`) vs CPU **484.27 ± 3.63** (`29.9 s/seed`) — **PASS**, **2.5× faster**
* `pendulum` (200 iters): TT **-182.62** (`11.8 s/seed`) vs CPU **-183.54 ± 3.62** (`29.1 s/seed`) — **PASS**, **2.5× faster**
* `tracking12` (300 iters, asymmetric): TT **166.42** (`21.2 s/seed`) vs CPU **164.25 ± 2.24** (`77.4 s/seed`) — **PASS**, **3.65× faster**

## 8. Reproduce

```bash
scripts/run_phase5_final.sh                      # everything below, fail-fast, device jobs one after the other (~25 min)
scripts/run_bench_matrix.sh                      # TT traced matrix: num_envs {4096, 16384, 65536} x hidden {[512,256,128], [1024,1024,512]}
scripts/run_bench_cpu.sh                         # upstream CPU matrix + real env cost (host only)
scripts/run_bench_small.sh                       # small regimes (TT + CPU) and eager TT at 4096 envs
scripts/run_bench_scaling.sh                     # Phase 6: chips {1, 2, 8} x num_envs x hidden (traced, null env)
python scripts/bench_bridge.py --out docs/porting/measurements/bridge_bench.json     # Phase 7: environment bridge, host only
scripts/tt_run.sh --chips 16 --timeout 900 -- python scripts/profile_ops.py --envs 65536 --hidden 512 256 128      # op profile
scripts/tt_run.sh --chips 16 --timeout 900 -- python scripts/bench_matrix.py --backend tt --trace --profile --envs 4096 --hidden 512 256 128   # section profile
scripts/tt_run.sh --chips 16 --timeout 3600 -- python scripts/train_tt.py --trace --out docs/porting/tt_runs_trace  # end-to-end on the traced path
```

## 9. Not done / next levers

* `process_env_step` (about 8 % at 4096 envs) is eager (~10 ops per step); it could join the act trace of the next step.
* The critic's observations contain the actor's observations (36 of 84 columns): uploading the critic's observations once and slicing the actor's on the device saves ~35 % of the upload.
* Real overlap of the host work (noise draw, staging) with the device (the loop is synchronous at the action download, one sync per environment step by design, H-2): with 8 chips this host loop is what
  limits small batches (section 7b).
* Packing all gradients of a step into one tensor before the exchange (one gather per mesh axis instead of ~20 per model).
* bf16 activations (section 6). Multi-chip data parallel: Phase 6.
