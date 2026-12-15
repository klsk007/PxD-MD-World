"""Check parity-sensitive activation recomputation using a small CPU model."""

import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from paper_recompute import recompute_blocks  # noqa: E402


def test_recomputed_gradient_preserves_sign_specific_rotation_and_hooks():
    rotation = SimpleNamespace()

    class Block(torch.nn.Module):
        def forward(self, x):
            return (x * rotation.wigner).sin() * rotation.wigner_inv

    model = SimpleNamespace(
        blocks=[Block(), Block()],
        so3_rotation=rotation,
        training=False,
        gradient_checkpointing_block_list=[0, 0],
    )

    def evaluate(context):
        x = torch.tensor([0.4, 0.6], requires_grad=True)
        outputs = []
        with context:
            with model.blocks[0].register_forward_hook(lambda m, args, y: outputs.append(y)):
                loss = 0
                for sign in (1.0, -1.0):
                    rotation.wigner = x * sign
                    rotation.wigner_inv = x + sign
                    loss = loss + model.blocks[1](model.blocks[0](x)).sum()
                loss += outputs[0].sum()
            (grad,) = torch.autograd.grad(loss, x)
            assert len(outputs) == 2
            torch.testing.assert_close(rotation.wigner, -x)
            torch.testing.assert_close(rotation.wigner_inv, x - 1)
        return grad

    original = evaluate(nullcontext())
    torch.testing.assert_close(evaluate(recompute_blocks(model)), original)
    assert all("forward" not in block.__dict__ for block in model.blocks)
