# SPDX-License-Identifier: AGPL-3.0-only
"""Synthetic CPU checks of the MXFP8 layout and autograd contract, without a device."""

import importlib.util
import json
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

RECIPE = Path(__file__).resolve().parents[1] / "training/qwen4-35b-a3b-quantized-sft"


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, RECIPE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def substitute(**modules):
    # Keep lazy PyTorch imports registered across tests.
    previous = {key: sys.modules[key] for key in modules if key in sys.modules}
    sys.modules.update(modules)
    try:
        yield
    finally:
        for key in modules:
            sys.modules.pop(key, None)
        sys.modules.update(previous)


@unittest.skipUnless(importlib.util.find_spec("torch"), "training tests require PyTorch")
class TestMXFP8(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global torch, mx
        import torch

        mx = load_module("mxfp8")

    def setUp(self):
        self.algorithms = []
        self.outputs = []

        def pack(x, *, dst_type, scale_alg):
            self.assertEqual(dst_type, torch.float8_e4m3fn)
            self.algorithms.append(scale_alg)
            # Inputs in these fixtures fit at scale 1. Include the extra slot for odd G32 counts.
            shape = (*x.shape[:-1], (x.size(-1) + 63) // 64, 2)
            return x.to(dst_type), torch.full(shape, 127, dtype=torch.uint8)

        def mm(a, bt, sbt, *, pertoken_scale, scale_dtype, pertoken_scale_dtype, group_sizes, output_dtype):
            self.assertEqual(group_sizes, [1, 1, 32])
            self.assertEqual((scale_dtype, pertoken_scale_dtype), ("e8m0", "e8m0"))
            self.outputs.append(output_dtype)
            x = self.decode(a, pertoken_scale)
            y = self.decode(bt.transpose(-1, -2), sbt.transpose(-3, -2))
            return torch.bmm(x, y.transpose(-1, -2)).to(output_dtype)

        ops = SimpleNamespace(npu_dynamic_mx_quant=pack, npu_quant_matmul=mm, float8_e8m0fnu="e8m0")
        self.enterContext(substitute(torch_npu=ops))

    @staticmethod
    def decode(codes, pairs):
        scales = (pairs.flatten(-2).float() - 127).exp2().repeat_interleave(32, dim=-1)
        return codes.float() * scales[..., :codes.size(-1)]

    def test_shared_tiles_and_fp32_entry(self):
        w = torch.zeros(2, 128, 64)
        w[0, 5, 7] = 448.0
        w[0, 31, 16] = -0.25
        w[1, 35, 37] = 896.0
        normal, transposed = [self.decode(*mx.pack_weight(w, t)) for t in (False, True)]
        self.assertTrue(torch.equal(normal, w))
        self.assertTrue(torch.equal(normal, transposed.transpose(-1, -2)))
        with self.assertRaises(TypeError):
            mx.pack_weight(w.bfloat16())
        with self.assertRaises(ValueError):
            mx.pack_weight(w[..., :32])
        w[0, 1, 1] = float("nan")
        with self.assertRaises(FloatingPointError):
            mx.pack_weight(w)

    def test_native_and_high_precision_backward(self):
        counts = [1, 33, 2]
        groups = list(mx.buckets(counts, "cpu"))
        self.assertEqual([g[0] for g in groups], [(0, 2), (1,)])
        results = []
        for control in (False, True):
            self.algorithms.clear()
            self.outputs.clear()
            policy = mx.MXFP8(bf16_backward=control)
            x = torch.ones(sum(counts), 64, dtype=torch.bfloat16, requires_grad=True)
            w = torch.eye(64).repeat(3, 2, 1).requires_grad_()
            out = mx.Projection.apply(x, w, groups, policy)
            out.backward(torch.ones_like(out))
            self.assertTrue(torch.equal(out, torch.ones_like(out)))
            self.assertTrue(torch.equal(x.grad, torch.full_like(x, 2)))
            self.assertEqual(w.grad.dtype, torch.float32)
            self.assertEqual(policy.calls["forward"], 2)
            if control:
                self.assertEqual(self.algorithms, [0, 0])
                self.assertEqual(self.outputs, [torch.bfloat16] * 2)
                self.assertEqual(policy.calls["dx"] + policy.calls["dw"], 0)
                self.assertTrue(torch.equal(w.grad[:, 0, 0], torch.tensor(counts).float()))
            else:
                self.assertEqual(self.algorithms, [0, 0, 1, 1, 1, 0, 1, 0])
                self.assertEqual(self.outputs, [torch.bfloat16] * 4 + [torch.float32] * 2)
                self.assertEqual((policy.calls["dx"], policy.calls["dw"]), (2, 2))
                self.assertTrue(torch.allclose(w.grad, torch.tensor(counts)[:, None, None].float(), rtol=0.12))
            results.append(out)
        self.assertTrue(torch.equal(*results))

    def test_rotation_and_dispatch(self):
        x = torch.arange(96, dtype=torch.float32).reshape(1, 1, -1)
        torch.testing.assert_close(mx.rotate(mx.rotate(x)), x, atol=2e-5, rtol=1e-6)
        hidden = torch.ones(2, 1, dtype=torch.bfloat16, requires_grad=True)
        order = torch.tensor([2, 3, 5, 0, 4, 1])
        result = mx.OrderedDispatch.apply(hidden, order, 3)
        grad = torch.tensor([[-512], [3], [5], [512], [4], [1]], dtype=torch.bfloat16)
        result.backward(grad)
        self.assertEqual(hidden.grad.flatten().tolist(), [1, 12])

    def test_bucket_cap_and_scale_contract(self):
        self.assertEqual([len(g[0]) for g in mx.buckets([1] * 17, "cpu")], [16, 1])
        bad = torch.ones(1, 1, 64, dtype=mx.FP8), torch.zeros(1, 1, 1, 1, dtype=torch.uint8)
        with self.assertRaises(TypeError):
            mx.MXFP8().matmul("dx", bad, bad)

    @unittest.skipUnless(importlib.util.find_spec("safetensors"), "requires safetensors")
    def test_load_trainable_ple_slice(self):
        from safetensors.torch import save_file

        modules = {
            "mxfp8": mx,
            "evaluate": SimpleNamespace(answer=int),
            "transformers": SimpleNamespace(Qwen4MoeConfig=None),
            "transformers.models.qwen4_moe.modeling_qwen4_moe": SimpleNamespace(Qwen4MoeTextModel=None),
        }
        with substitute(**modules):
            runtime = load_module("runtime")
        ple = torch.nn.Embedding(2, 3)
        ple.offset, ple.rows = 2, 2
        table = torch.arange(12).reshape(4, 3).bfloat16()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = {"weight_map": {"weight": "one.safetensors"}}
            (root / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
            save_file({"weight": table}, root / "one.safetensors")
            runtime.load_prepared(root, ple, "weight", ple, 1, 2, None)
        self.assertTrue(torch.equal(ple.weight, table[2:].float()))
        self.assertTrue(ple.weight.is_leaf and ple.weight.requires_grad)

    def test_choice_padding_and_waves(self):
        with substitute(prepare_mmlu=load_module("prepare_mmlu")):
            score = load_module("score_mxfp8")
        rows = [dict(prompt_ids=[1] * n, option_ids=[0, 2]) for n in (5, 2, 3, 1, 5)]
        waves = list(score.waves(rows, 2, budget=6))
        self.assertEqual([[i for i, _ in w] for w in waves], [[3, 1, 2], [0, 4]])
        with self.assertRaises(ValueError):
            list(score.waves(rows, 2, budget=4))

        def logits(ids, mask, select):
            self.assertEqual(mask.sum(dim=1).tolist(), (select[1] + 1).tolist())
            # Exclude the higher logit for a token outside the available options.
            return torch.tensor([[1.0, 12.0, 2.0]]).repeat(len(ids), 1)

        decoder = SimpleNamespace(pad_token_id=0)
        results = [pair for r in range(2) for pair in score.mmlu(logits, rows, decoder, "cpu", r, 2)]
        self.assertEqual(sorted(results), [(i, "B") for i in range(len(rows))])
