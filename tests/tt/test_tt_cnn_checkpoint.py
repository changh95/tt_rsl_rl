# SPDX-License-Identifier: BSD-3-Clause
"""Phase 8.6 device tests: checkpoint compatibility with `CNNModel` in both directions (conv weights/biases, head row-mapped weights, Adam moments in torch's layout) and JIT / ONNX export of a
TT-trained CNN policy through the UNMODIFIED upstream OnPolicyRunner.

    scripts/tt_run.sh --chips 0 --timeout 600 --tag p8cc -- python -m pytest -m tt tests/tt/test_tt_cnn_checkpoint.py -s -q -p no:cacheprovider
"""

import numpy as np
import torch

import pytest

from rsl_rl_tt.testing.parity import TOLERANCES, compare
from tests.tt.test_tt_checkpoint import build_upstream_runner, shape_tree
from tests.tt.test_tt_cnn_update import cnn_spec
from tests.tt.test_tt_rollout import build_tt_runner

pytestmark = pytest.mark.tt


def test_tt_checkpoint_loads_into_upstream_with_identical_inference_and_structure(tt_mesh, tmp_path):
    spec = cnn_spec()
    tt_runner, tt_env, _ = build_tt_runner("cartpole_img", tmp_path / "tt", spec=spec)
    tt_runner.learn(num_learning_iterations=3)
    ckpt = tmp_path / "model_tt.pt"
    tt_runner.save(str(ckpt))
    up_runner, _ = build_upstream_runner("cartpole_img", tmp_path / "up", spec=spec)
    up_runner.load(str(ckpt), map_location="cpu")
    obs = tt_env.get_observations()
    with torch.no_grad():
        assert torch.equal(up_runner.get_inference_policy()(obs), tt_runner.get_inference_policy()(obs))
    # structure: exact match to an upstream checkpoint of the same configuration
    ref_runner, _ = build_upstream_runner("cartpole_img", tmp_path / "ref", spec=spec)
    ref_runner.learn(num_learning_iterations=3)
    ref_runner.save(str(tmp_path / "model_up.pt"))
    a_ck, b_ck = torch.load(ckpt, weights_only=False), torch.load(tmp_path / "model_up.pt", weights_only=False)
    assert set(a_ck) == set(b_ck)
    for key in ("actor_state_dict", "critic_state_dict", "optimizer_state_dict"):
        assert shape_tree(a_ck[key]) == shape_tree(b_ck[key]), f"{key} differs structurally from an upstream checkpoint"
    assert any(k.startswith("cnns.image.") for k in a_ck["actor_state_dict"])
    assert all(torch.isfinite(s["exp_avg"]).all() and (s["exp_avg_sq"] >= 0).all() for s in a_ck["optimizer_state_dict"]["state"].values())


def test_upstream_checkpoint_resumes_on_tt_with_identical_device_state(tt_mesh, tmp_path):
    spec = cnn_spec()
    up_runner, _ = build_upstream_runner("cartpole_img", tmp_path / "up", spec=spec)
    up_runner.learn(num_learning_iterations=3)
    ckpt = tmp_path / "model_up.pt"
    up_runner.save(str(ckpt))
    saved = torch.load(ckpt, weights_only=False)

    tt_runner, _, _ = build_tt_runner("cartpole_img", tmp_path / "tt", spec=spec, seed=7)
    tt_runner.load(str(ckpt), map_location="cpu")
    alg = tt_runner.alg
    ctx = alg.ctx
    for tag, model, sd in (("actor", alg.tt_actor, saved["actor_state_dict"]), ("critic", alg.tt_critic, saved["critic_state_dict"])):
        for layer, base in zip(model.mlp.layers, (0, 2, 4)[: len(model.mlp.layers)]):
            w = layer.weight_from_host(ctx.download(layer.w, op="H-6", batch_sharded=False))
            assert torch.equal(w, sd[f"mlp.{base}.weight"]), f"{tag} mlp {base}"
        for p, idx, layer_key, kind in model.cnn.param_slots():
            got = model.cnn.weight_from_host(layer_key, kind, ctx.download(model.cnn.parameters()[idx], op="H-6", batch_sharded=False))
            assert torch.equal(got, p.detach()), f"{tag} cnn {layer_key} {kind}"
    # Adam moments of every parameter (MLP, std, CNN kernels/biases) match upstream bit for bit
    state = saved["optimizer_state_dict"]["state"]
    assert alg.adam.t == int(next(iter(state.values()))["step"])
    checked = 0
    for slot_p, dev_idx, kind, owner in alg._param_slots():
        opt_idx = next(i for i, q in enumerate(alg.optimizer.param_groups[0]["params"]) if q is slot_p)
        for store, key in ((alg.adam.m, "exp_avg"), (alg.adam.v, "exp_avg_sq")):
            host = ctx.download(store[dev_idx], op="H-6", batch_sharded=False)
            if kind == "weight":
                got = owner.weight_from_host(host)
            elif kind == "bias":
                got = owner.bias_from_host(host)
            elif kind == "enc":
                got = owner[0].weight_from_host(owner[1], owner[2], host)
            else:
                got = host[0, : owner.dim]
            assert torch.equal(got, state[opt_idx][key]), f"{key} of optimizer slot {opt_idx} ({kind})"
        checked += 1
    assert checked == len(alg.optimizer.param_groups[0]["params"])
    before = {k: v.clone() for k, v in alg._raw_actor.state_dict().items()}
    tt_runner.learn(num_learning_iterations=2)
    after = alg.get_policy().state_dict()
    assert all(torch.isfinite(v).all() for v in after.values() if v.is_floating_point())
    assert any(not torch.equal(before[k], after[k]) for k in before if k.startswith(("mlp.", "cnns.")))


def test_tt_trained_cnn_policy_exports_to_jit_and_onnx_with_matching_outputs(tt_mesh, tmp_path):
    ort = pytest.importorskip("onnxruntime")
    spec = cnn_spec()
    tt_runner, tt_env, _ = build_tt_runner("cartpole_img", tmp_path / "tt", spec=spec)
    tt_runner.learn(num_learning_iterations=2)
    export_dir = str(tmp_path / "export")
    tt_runner.export_policy_to_onnx(export_dir)
    tt_runner.export_policy_to_jit(export_dir)
    obs = tt_env.get_observations()
    policy = tt_runner.alg.get_policy()
    x1 = torch.cat([obs[g] for g in policy.obs_groups], dim=-1)
    x2 = [obs[g] for g in policy.obs_groups_2d]
    with torch.no_grad():
        want = policy(obs)
        jit_out = torch.jit.load(f"{export_dir}/policy.pt")(x1, x2)
    assert torch.allclose(jit_out, want, rtol=1e-6, atol=1e-7), "TorchScript export of TT-trained CNN policy differs from mirror"
    sess = ort.InferenceSession(f"{export_dir}/policy.onnx", providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]
    rows = 16
    onnx_out = np.concatenate(
        [sess.run(None, {in_names[0]: x1[i : i + 1].numpy(), **{in_names[k + 1]: x2[k][i : i + 1].numpy() for k in range(len(x2))}})[0] for i in range(rows)]
    )
    np.testing.assert_allclose(onnx_out, want[:rows].numpy(), rtol=1e-5, atol=1e-6)
    alg = tt_runner.alg
    dev_out = alg.ctx.download(alg.tt_actor.forward(alg.tt_actor.obs_to_device(obs)), op="H-6")[:rows, : tt_env.num_actions]
    assert compare(dev_out, torch.from_numpy(onnx_out), TOLERANCES["mlp_forward"]).passed
