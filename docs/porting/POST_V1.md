# After v1: the remaining upstream features (BRIEF §1 "v1 이후"), order and design notes

The owner said (2026-11-11) to leave the Isaac Lab / GPU-host verification aside and start on something else; the features below are what BRIEF §1 lists as "after v1". The order is by effort and
by how much new machinery each needs on top of the traced fixed-shape design (BRIEF §3.3). Every item ends with the same acceptance set as v1: component parity against upstream autograd, an update
parity test, traced == eager bit for bit, 1x2 / 2x4 mesh equivalence in function space, an end-to-end run against the upstream CPU run, checkpoint compatibility (`load()` both ways).

| # | Feature (upstream `rsl_rl` v5.5.2) | What it needs beyond v1 | Effort | Status |
|---|---|---|---|---|
| 8.1 | `HeteroscedasticGaussianDistribution` (state-dependent std from the MLP) | per-row std in log-prob / entropy / KL, an output layer with two heads, the rollout storing the std, gradient through the std head | small-medium | **done** (branch `tt/phase-8-1-heteroscedastic`, results in `PROGRESS.md`) |
| 8.2 | RND (`rsl_rl/extensions/rnd.py`) | a second pair of MLPs (predictor + frozen target) with its own Adam, an intrinsic reward added before GAE, its own normalizers | medium | **done** (branch `tt/phase-8-2-rnd`, results in `PROGRESS.md`) |
| 8.3 | Symmetry augmentation / mirror loss | user callbacks (`data_augmentation_func`) that act on observations and actions: either a host callback (a new allow-list entry) or a fixed mirror matrix on the device | medium | **done** (branch `tt/phase-8-3-symmetry`, results in `PROGRESS.md`) |
| 8.4 | Distillation (`algorithms/distillation.py`, teacher / student, behaviour cloning) | a second algorithm class, a loss without a critic, the teacher's forward on the device | medium | **done** (branch `tt/phase-8-4-distillation`, results in `PROGRESS.md`) |
| 8.5 | `RNNModel` (GRU, LSTM) | storage of hidden states, trajectory splitting / padding with masks (shapes that vary per update: needs a fixed maximum length for the traces), GRU / LSTM forward and backward on the device | large | **done** (branch `tt/phase-8-5-rnn`, results in `PROGRESS.md`) |
| 8.6 | `CNNModel` | conv2d forward / backward, image observation groups | large | **done** on 1 chip (Host A p150a, branch `tt/phase-8-6-cnn`, results in `PROGRESS.md`; multi-chip deferred to Host B QuietBox2) |
| 8.7 | SAC | not in the pinned upstream tag (v5.5.2 has only PPO and Distillation) | unknown | not started |

## 8.1 Heteroscedastic Gaussian: design

Upstream (`rsl_rl/modules/distribution.py`): the actor MLP ends in `Linear(hidden, 2 A)` + `Unflatten(-1, (2, A))`; `mlp_output[..., 0, :]` is the mean, `mlp_output[..., 1, :]` the std ("scalar":
clamped to `std_range`) or the log std ("log": clamped to `log_std_range`, std = exp). The std head's weights start at zero and its bias at `init_std` (or its log). There is no std parameter.

* **Layout.** The last `TTLinear` gets two output heads: the device weight is `[in_p, 2 A_p]` with the mean head in columns `0..A_p` and the std head in `A_p..2 A_p` (each padded to a tile multiple on its own), so
  both halves are tile-aligned slices. The host <-> device conversion (`linear_to_host` / `linear_from_host`, the optimizer-state conversion of checkpoints) is done by the layer, which knows its heads.
* **Distribution state per row.** `TTGaussianDistribution` keeps its std / var / log-std rows as persistent tensors that are recomputed after every parameter change. The heteroscedastic distribution has no
  parameter: the same quantities (std, var, log std, 1/var, 1/std^3, the clamp gate) are computed from every forward pass, per row, and are passed around as an object with the same attribute names, so the
  loss code is the same elementwise code with `[rows, A_p]` instead of `[1, A_p]` operands. Padded action columns get std 1 (masked out of every sum).
* **Backward.** `d logp / d mean = diff / var` as before; `d logp / d std = diff^2 / std^3 - 1 / std` per row; the entropy bonus adds `- c_e / (rows std)` per element; the gradient to the raw output of the std
  head is that times the clamp gate (scalar: inside `[lo, hi]`, inclusive like torch; log: times std). The output gradient is the concatenation `[d_mean | d_raw]`, the rest is the existing MLP backward.
* **Rollout storage** additionally stores the std of every step (torch: `distribution_params = (mean, std)`); the packed table gets one more column block, only when the distribution is heteroscedastic
  (the v1 layout is unchanged). The KL for the adaptive learning rate uses the stored std per row.
* **Logging.** `get_policy().output_std` is the std of the last forward pass in upstream; here the mirror gets the per-column mean of the last mini-batch's std (a persistent `[1, A_p]` tensor written by every
  step, downloaded once per iteration, allow-list H-5).
* **Not in this item:** `BetaDistribution` (not on the owner's list).

## 8.2 RND: design

Upstream (`rsl_rl/extensions/rnd.py`, `PPO.process_env_step` / `update`): predictor and target MLPs on the RND state (`obs_groups["rnd_state"]`, default: the policy group); the intrinsic reward of an environment step is
`||target(s') - predictor(s')||_2` on the observation AFTER the step (`s'`), normalised by the running std of its discounted sum (`EmpiricalDiscountedVariationNormalization`, optional) and multiplied by a weight (scaled with the env's `step_dt`; constant / step /
linear schedule over the number of environment steps); it is added to the extrinsic reward BEFORE the time-out bootstrap. In `update()` the predictor minimises `mse(predictor(s), target(s))` on the observations of every PPO mini-batch with its OWN Adam (constant
learning rate, no clipping, one step per mini-batch); the state normalizer learns from the whole rollout after the epochs.

* **Module.** `TTRND` holds two `TTMLP`s (the target is only ever run forward), the optional state normalizer (`TTEmpiricalNormalization`), the optional reward normalizer (`TTRewardNormalization`: a per-environment accumulator `avg = gamma avg + r` that is never reset, scalar running
  mean / var / std with the Welford recurrence over the `num_envs` values of `avg`, global over the chips; `r / std`, the reward unchanged while the std is not positive), a `TTAdam` and the learning rate as a device scalar. The weight schedule is evaluated on the host from the
  mirror's `update_counter` (a Python number per step, like the learning rate of v1; the counter lives on the upstream module so that `save()` / `load()` handle it).
* **Rollout.** `act()` additionally stages the RND observation when it is not the actor's or the critic's (`obs_to_device`, ROW_MAJOR upload tilized on the device); `process_env_step()` uploads the RND state of the NEW observation, computes the intrinsic reward on the device, adds it to the reward and
  downloads it for the runner's logging (H-9). Traced as its own capture (`rnd.reward`): the warm-up runs on clones of the state, so that no step is applied twice; first thing in `process_env_step` (T-15). Evaluation mode runs the graph eagerly and never advances any statistics.
* **Storage.** `rnd_source` is `"actor"` / `"critic"` when the groups of `rnd_state` equal those of the actor / critic (then the stored observation IS the RND state, nothing extra) and `"own"` otherwise (a block of `pad_up(num_states)` columns in the packed table, before the scalars).
* **Update.** The mini-batch step (eager and traced) ends with the predictor: forward, `d loss / d prediction = 2 (prediction - target) / (rows x num_outputs)`, the ordinary MLP backward, the gradient mean over the chips, `TTAdam.step` with the predictor's own bias corrections
  (`prepare_step()` once per step). The mean loss is logged as `Loss/rnd` (H-5). After the epochs the state normalizer learns from the stored RND states.
* **Checkpoints.** `sync_to_torch` writes the predictor, the normalizers' buffers and the Adam moments into the upstream module / its optimizer; upstream's `save()` then produces `rnd_state_dict`, `rnd_optimizer_state_dict` and `rnd_update_counter`; `load()` goes the other way (the
  discounted-reward accumulator is not part of a checkpoint upstream either).
* **Multi-chip.** The predictor's gradients are averaged over the chips, the state and reward statistics are global, the accumulator is chip-local (it is per environment); `replica_max_diff` covers all replicated RND state.
* **Not in this item:** sharing the observation upload with the next `act()` (performance only), RND with recurrent / CNN models (not available yet).

## 8.3 Symmetry: design

Upstream (`rsl_rl/extensions/symmetry.py`, `PPO.update`): a USER function `data_augmentation_func(env, obs, actions)` returns the observations (a TensorDict of all groups) / actions followed by their mirrored copies (`[R * K, ...]`, original rows first). With
`use_data_augmentation` every mini-batch is replaced by that augmented batch (old log-probabilities, values, advantages and returns repeated K times; the surrogate and value losses average over all K R samples; entropy and KL use the first R rows); with
`use_mirror_loss` the loss gets `coeff * mse(actor(mirrored obs), mirror(actor(obs)).detach())` (the mean actions, the mirrored copies only); with neither flag the mirror loss is computed for logging only (`Loss/symmetry`).

* **Why the function is probed once.** It is arbitrary Python on torch tensors; it cannot run inside a trace, and a per-step host call would download every mini-batch. Every symmetry of a robot policy is a signed permutation of the observation / action entries, i.e. AFFINE, so `rsl_rl_tt/symmetry.py`
  evaluates the function ONCE at construction (allow-list H-10) on a zero row + unit vectors and derives `mirrored_k(x) = x @ W_k + b_k` per observation group and for the actions, then VERIFIES the maps against the function on random inputs in both ways upstream calls it
  (observations and actions together, each alone). Refused with a reason, never approximated: a function that is not affine, whose mirrored group depends on another group, whose first block is not the original, or that returns a different number of copies for the actions. Only the groups of the actor and critic are checked.
* **On the device.** A map whose entries are exactly representable in bfloat16 (every signed permutation) is applied EXACTLY: the fp32 input is split into three bf16 parts (like the shuffle), each is multiplied with the bf16 matrix (fp32 accumulation; products with 0 / +-1 are exact) and the parts are added; a plain fp32 matmul
  would round the inputs (4e-4 relative, measured). Other matrices use the fp32 HiFi4 matmul (1.2e-3 measured). The mirrored copies of the whole rollout (actor observations, with augmentation also critic observations and actions) are computed once per update and are extra COLUMNS of the packed table
  (`TTRolloutStorage(extra_cols=...)`), so the shuffle moves them with their rows and the traced mini-batch step only slices and concatenates; the mirrored action means of the mirror loss are computed in the step.
* **The step.** K copies: concatenate the slices, repeat the per-sample scalars, run the ordinary forward / loss / backward on K R rows (denominators K R), KL on the first R rows. Mirror loss with augmentation: the augmented forward's means are the loss's (rows >= R against the mirrored means of rows < R), its gradient (x coefficient) is added to
  the PPO gradient of those rows. Mirror loss without augmentation: one more forward on the mirrored observations only (the original rows' mean is the PPO forward's), its backward is added to the actor's gradients before the clip. Logging only: the same forward, no backward.
* **Not in this item**: non-affine symmetry functions; the combination with the heteroscedastic Gaussian (refused with a message: the per-row std would need the entropy / KL on the original rows only); recurrent models (upstream refuses them too).

## 8.4 Distillation: design

Upstream (`rsl_rl/algorithms/distillation.py`, `DistillationRunner`): a student MLP (observation set `student`) imitates a frozen teacher MLP (observation set `teacher`, loaded from an RL checkpoint's `actor_state_dict`) by behaviour cloning. `act`: the student acts stochastically,
the teacher's deterministic action is stored (`privileged_actions`). `update`: `num_learning_epochs` passes over the stored steps IN ORDER (the whole batch of one time index at a time: no shuffling, no mini-batches), per step `loss_fn(student(obs), teacher_action)` (mse or huber, mean over all
elements), the losses of `gradient_length` consecutive steps are SUMMED before one backward pass (the step counter runs across epochs; leftover steps are accumulated but never applied), optional `clip_grad_norm_` of the student, one Adam step; afterwards the student's normalizer learns from the rollout.
There is no critic, no GAE, no value or entropy term, no KL; the student's std parameter is only used for sampling and never trained.

* **Class.** `rsl_rl_tt/distillation.py:TTDistillation(TraceMixin, Distillation)`; `Distillation.construct_algorithm` (inherited) builds the torch student / teacher (the mirrors), `TraceMixin` (`rsl_rl_tt/traced.py`, factored out of `TTPPO`) gives `_capture` / `_replay` / `release_traces`.
* **Storage.** Per step the student's observations ([N, d_p]) and the teacher's actions ([N, A_p]) in preallocated device slots; nothing else (rewards and dones are not needed by a feed-forward student; they are not even uploaded: `process_env_step` only files the step's device tensors).
* **Update.** One captured step per time index (`distill.step.<t>`: student forward with the cache, loss, the ordinary MLP backward, the gradients ADDED to persistent accumulators, the loss to a persistent scalar) and one `distill.apply` (gradient mean over the chips, optional clip, Adam with its own bias-correction scalars, zero the accumulators);
  the host walks the fixed schedule epoch x step, replaying the step trace and, every `gradient_length` steps, the apply trace. Leftover steps stay in the accumulators and are zeroed at the start of the next update (upstream's `loss` is a local variable). mse: `d = 2 diff / (rows x A)`; huber (delta 1): `clamp(diff, -1, 1) / (rows x A)`.
* **Multi-chip.** The loss of a chip is the mean over its rows; on equal shards the mean of the chips' gradients is the gradient of the global mean (unlike PPO there is no chip-local advantage normalisation), so the update on N chips equals the update on one chip on the same rollout; the student's normalizer statistics are global.
* **Checkpoints.** `save()` writes `student_state_dict`, `teacher_state_dict`, `optimizer_state_dict` (the Adam state has entries for the MLP parameters only: torch creates none for the std parameter, which never receives a gradient); `load()` of an RL checkpoint (an `actor_state_dict`) loads the teacher only, like upstream, and the teacher's device copy follows.
* **Not in this item:** recurrent student / teacher (8.5), a heteroscedastic student / teacher, the RND and symmetry extensions (upstream refuses them too).

## 8.5 RNNModel (GRU, LSTM): design

Upstream (`rsl_rl/models/rnn_model.py`, `modules/rnn.py`, `RolloutStorage.recurrent_mini_batch_generator`): the model normalises the observations, runs them through a `torch.nn.GRU` / `LSTM` (hidden state kept inside the module, `rnn_num_layers` layers), and feeds the last layer's output to the MLP head. In the rollout the state advances
one step per `act`; `reset(dones)` zeroes the state of the environments that were done; `compute_returns` calls the critic once more and restores its state. The rollout storage saves the state of every step. `update()` (if EITHER model is recurrent, for both) uses `recurrent_mini_batch_generator`: the
trajectories of the rollout are split at the dones and padded to the longest one; mini-batch i holds the trajectories of the environments `[i E, (i + 1) E)` (NO shuffling: the same mini-batches in every epoch); each trajectory starts from the hidden state saved at its first step; the padded steps are masked
(`unpad_trajectories`), so the loss is the mean over all `T E` valid samples of the slice; back-propagation runs through the whole trajectory (no truncation).

* **The padded formulation needs no padding on the device.** Every environment contributes exactly T valid steps (its trajectories add up to T), and the start state of a trajectory is zero after a done (the state saved at that step was reset) or the state carried over from the previous rollout (the very first step). So running ONE
  sequence per environment over its T steps, zeroing the state after every done step and starting from the hidden state saved at the start of the rollout, computes exactly the same valid outputs and gradients: the shapes are fixed (T steps x E environments), which is what a trace needs.
* **Layout.** `rsl_rl_tt/rnn.py`: per layer `w_ih^T` [in_p, G H_p], `w_hh^T` [H_p, G H_p], biases [1, G H_p], every gate block (GRU r, z, n; LSTM i, f, g, o) padded to a tile multiple on its own (`pad_heads`): the gates are tile-aligned column slices; the padded part of the state stays exactly zero and gets zero gradients. The hidden state of
  a model is a list of persistent [num_envs, H_p] tensors (h, and c for the LSTM, per layer), batch-sharded; it is stepped IN PLACE inside the traced act step and zeroed by `process_env_step` (`reset`).
* **Rollout.** `act`: both models step their state; the state at the start of the rollout (storage step 0) is copied into persistent buffers (`_h0`); the warm-up passes of the act trace (which would advance the state twice) are made harmless by restoring the state in between. `compute_returns`: the critic is stepped WITHOUT advancing its state (upstream's restore).
* **Update.** The packed table (plus a `done` column) is gathered with a FIXED permutation (built once): mini-batch i = a contiguous block of rows, time-major (row = t E + e). The mini-batch step runs `forward_sequence` over the T steps (cell by cell: two matmuls and the gate elementwise ops), keeps what BPTT needs, applies the MLP head to all T E rows at once (so the PPO
  losses are the existing ones), and `backward_sequence` is the hand-written BPTT (GRU: dz, dn, dr, dghn, the recurrence through `w_hh`; LSTM: dc / dh, di, df, dg, do); the weight gradients are single matmuls over the stacked steps. The state gradient is multiplied by the keep mask at the done boundaries.
* **Multi-chip.** The mini-batches are slices of a chip's own environments (chip-local, like every other mini-batch statistic); the gradients are averaged over the chips as always; with ONE mini-batch the chips' mini-batches are together exactly upstream's, which is what the multi-chip equivalence test uses.
* **Not in this item:** the heteroscedastic Gaussian, RND (upstream feeds padded trajectories to the RND networks) and the symmetry extension (upstream refuses recurrent policies) together with recurrent models; a recurrent student / teacher in the distillation; recurrent models in the G1 demo.

## 8.6 CNNModel: design

Upstream (`rsl_rl/models/cnn_model.py`, `modules/cnn.py`): one `CNN` encoder per 2D observation group (`[B, C, H, W]`, Conv2d + optional norm + activation + optional MaxPool2d(3, 2, 1) + optional global pool + Flatten), concatenated with optional normalised 1D observation groups into an MLP head.

* **Layout and im2col gathers.** `rsl_rl_tt/cnn.py` (`TTCNN`, `TTCNNStack`): activations are 2D tile tensors `[B H W, C_p]` (channels padded to tile multiples). Each Conv2d is an im2col matmul: `K x K` shifted copies gathered with prebuilt constant UINT32 indices (`_Geometry`, one per batch size the model sees: `num_envs` and `mini_batch_rows`) using the exact 3-bf16 split + `ttnn.embedding` gather (`T-12`), concatenated along columns and multiplied by `[K^2 C_in_p, C_out_p]`. The adjoint of offset `k`'s gather is itself a gather (at most one output pixel reads a given input pixel at a fixed offset), so backward needs no scatter. MaxPool2d(3, 2, 1) uses torch's first-maximum-in-scan-order tie rule; global average pooling reduces over the spatial axis. Activations use the 1-op fused backward (`input_tensor_b_activations`).
* **Head layout & staging.** The encoder's flattened latent is `[B, H W C_p]` (position-major, channel padded); the MLP head's first `TTLinear` gets a `row_map` placing torch's `(c, y, x)` flatten rows into those columns so checkpoints and Adam moments convert bit-exactly. `stage_obs_mixed` stages `[1D groups (padded) | flattened 2D groups (each padded)]`.
* **Two trace hazards found & fixed.** (1) `_pad_rows` (constant padding rows for conv `0.0` and maxpool `-3e38`) MUST be preallocated in `TTCNN.__init__` before any trace capture (T-15; lazy allocation caused `test_traced_cnn_path_survives_load` corruption); (2) TILE-layout `ttnn.reshape` changing `(B, H W C_p)` <-> `(B H W, C_p)` hangs Blackhole when traces are active (T-18), so `_reshape_tile` and `to_rows` reshape in `ROW_MAJOR_LAYOUT`.
* **Not in this item:** `share_cnn_encoders`, `BatchNorm2d`/`LayerNorm`/`AdaptiveMaxPool2d`, RND / symmetry / distillation / recurrent models combined with images; native `ttnn.conv2d` perf optimisation; multi-chip verification (deferred to Host B QuietBox2).
