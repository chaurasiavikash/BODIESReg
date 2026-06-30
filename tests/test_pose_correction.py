import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from utils_python import utils_pose_correction as pose_correction


class _TinyPosePrior(nn.Module):
    def encode_mean(self, pose_body):
        return pose_body[:, :1]

    def decode(self, latent_pose):
        zeros = torch.zeros(
            latent_pose.shape[0],
            62,
            dtype=latent_pose.dtype,
            device=latent_pose.device,
        )
        return torch.cat((latent_pose, zeros), dim=1)


class _TinyBodyModel(nn.Module):
    def forward(self, **parameters):
        pose = parameters["pose_body"][:, 0]
        root = parameters["root_orient"]
        translation = parameters["trans"]
        first = torch.stack((pose, root[:, 0], translation[:, 0]), dim=1)
        second = torch.stack(
            (translation[:, 1], root[:, 1], pose + translation[:, 2]), dim=1
        )
        return SimpleNamespace(Jtr=torch.stack((first, second), dim=1))


def _checkpoint_state(model):
    state = {}
    for target_key, value in model.state_dict().items():
        for source_prefix, target_prefix in pose_correction._CHECKPOINT_LAYER_MAP.items():
            if target_key == target_prefix or target_key.startswith(target_prefix + "."):
                suffix = target_key[len(target_prefix):]
                state["vp_model." + source_prefix + suffix] = value.clone()
                break
        else:
            raise AssertionError(f"No checkpoint mapping for {target_key}")
    state["bm_train.init_v_template"] = torch.zeros(1, 1, 3)
    return state


class PoseCorrectionTests(unittest.TestCase):
    def test_checkpoint_loader_maps_only_pose_prior_weights(self):
        torch.manual_seed(23)
        expected = pose_correction._VPoserPrior(hidden_size=8, latent_size=3).eval()
        with tempfile.TemporaryDirectory() as directory:
            snapshots = Path(directory) / "snapshots"
            snapshots.mkdir()
            torch.save(
                {"state_dict": _checkpoint_state(expected)},
                snapshots / pose_correction.VPOSER_CHECKPOINT_FILENAME,
            )
            torch.save({"unused": True}, snapshots / "another_epoch.ckpt")
            loaded = pose_correction._load_vposer_checkpoint(directory, "cpu")

        pose = torch.linspace(-0.1, 0.1, 126).reshape(2, 63)
        latent = torch.linspace(-0.5, 0.5, 6).reshape(2, 3)
        with torch.no_grad():
            torch.testing.assert_close(loaded.encode_mean(pose), expected.encode_mean(pose))
            torch.testing.assert_close(loaded.decode(latent), expected.decode(latent))
        self.assertFalse(any(parameter.requires_grad for parameter in loaded.parameters()))

    def test_checkpoint_loader_names_required_checkpoint_when_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            snapshots = Path(directory) / "snapshots"
            snapshots.mkdir()
            torch.save({"unused": True}, snapshots / "another_epoch.ckpt")

            with self.assertRaisesRegex(
                FileNotFoundError,
                pose_correction.VPOSER_CHECKPOINT_FILENAME,
            ):
                pose_correction._load_vposer_checkpoint(directory, "cpu")

    def test_hybrid_schedule_keeps_shape_fixed_and_does_not_mutate_input(self):
        original_adam = torch.optim.Adam
        original_lbfgs = torch.optim.LBFGS
        counts = {"adam": 0, "lbfgs": 0}

        class CountingAdam(original_adam):
            def step(self, closure=None):
                counts["adam"] += 1
                return super().step(closure)

        class CountingLBFGS(original_lbfgs):
            def step(self, closure):
                counts["lbfgs"] += 1
                return super().step(closure)

        body_params = {
            "pose_body": torch.zeros(1, 63),
            "root_orient": torch.zeros(1, 3),
            "trans": torch.zeros(1, 3),
            "betas": torch.tensor([[0.2, -0.1]]),
        }
        original_values = {key: value.clone() for key, value in body_params.items()}
        landmarks = {
            "indices": [0, 1],
            "points": {
                0: [0.2, -0.1, 0.3],
                1: [-0.2, 0.15, 0.4],
            },
        }

        with (
            mock.patch.object(
                pose_correction,
                "_load_vposer_checkpoint",
                return_value=_TinyPosePrior(),
            ),
            mock.patch.object(pose_correction.torch.optim, "Adam", CountingAdam),
            mock.patch.object(pose_correction.torch.optim, "LBFGS", CountingLBFGS),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = pose_correction.estimate_pose_and_update_body_params(
                landmarks,
                body_params,
                _TinyBodyModel(),
                "unused",
                "cpu",
            )

        self.assertEqual(counts, {"adam": 20, "lbfgs": 200})
        torch.testing.assert_close(result["betas"], original_values["betas"])
        for key, original in original_values.items():
            torch.testing.assert_close(body_params[key], original)
        for key in ("pose_body", "root_orient", "trans", "betas"):
            self.assertTrue(torch.isfinite(result[key]).all())


if __name__ == "__main__":
    unittest.main()
