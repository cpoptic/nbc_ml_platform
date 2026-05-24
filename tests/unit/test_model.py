"""Tests for mlplatform.training.model — TinyPointNet."""

from __future__ import annotations

import torch
import pytest

from mlplatform.training.model import TinyPointNet, build_model


class TestTinyPointNet:
    @pytest.mark.parametrize("batch_size,num_points,num_classes", [
        (1, 64, 5),
        (4, 256, 10),
        (8, 2048, 5),
    ])
    def test_forward_output_shape(self, batch_size, num_points, num_classes):
        model = TinyPointNet(num_classes=num_classes)
        model.eval()
        x = torch.randn(batch_size, num_points, 3)
        with torch.no_grad():
            logits = model(x)
        assert logits.shape == (batch_size, num_classes)

    def test_output_dtype_is_float32(self):
        model = TinyPointNet(num_classes=5)
        x = torch.randn(2, 64, 3)
        logits = model(x)
        assert logits.dtype == torch.float32

    def test_gradients_flow(self):
        model = TinyPointNet(num_classes=5)
        model.train()
        x = torch.randn(2, 64, 3, requires_grad=False)
        logits = model(x)
        loss = logits.sum()
        loss.backward()
        # At least one parameter must have a non-None gradient
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert len(grads) > 0

    def test_different_point_counts_same_output_size(self):
        """Global max-pool means output dim is independent of num_points."""
        model = TinyPointNet(num_classes=5)
        model.eval()
        for n_pts in (32, 512, 4096):
            x = torch.randn(2, n_pts, 3)
            with torch.no_grad():
                out = model(x)
            assert out.shape == (2, 5), f"Failed for n_pts={n_pts}"

    def test_build_model_returns_tiny_pointnet(self):
        model = build_model(num_classes=7)
        assert isinstance(model, TinyPointNet)
        x = torch.randn(3, 128, 3)
        out = model(x)
        assert out.shape == (3, 7)

    def test_parameter_count_reasonable(self):
        """Sanity-check: toy model should be < 1M params."""
        model = build_model(num_classes=5)
        n_params = sum(p.numel() for p in model.parameters())
        assert n_params < 1_000_000, f"Model too large: {n_params:,} params"

    def test_model_in_eval_mode_no_batchnorm_error(self):
        """BatchNorm requires batch_size > 1 in train mode; eval mode avoids this."""
        model = TinyPointNet(num_classes=5)
        model.eval()
        x = torch.randn(1, 64, 3)  # batch_size=1
        with torch.no_grad():
            out = model(x)
        assert out.shape == (1, 5)

    def test_classifier_head_output_range(self):
        """Raw logits — no softmax — so values can be any real number."""
        model = TinyPointNet(num_classes=5)
        model.eval()
        x = torch.randn(4, 128, 3)
        with torch.no_grad():
            logits = model(x)
        # Just assert they're finite
        assert torch.all(torch.isfinite(logits))
