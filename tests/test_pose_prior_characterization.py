import math
import unittest
from types import SimpleNamespace

import torch


def _rotation_6d_to_matrix(values):
    try:
        from utils_python.utils_pose_correction import _rotation_6d_to_matrix

        return _rotation_6d_to_matrix(values)
    except ImportError:
        from utils_python.ik_engine import ContinousRotReprDecoder

        return ContinousRotReprDecoder()(values)


def _matrix_to_axis_angle(matrices):
    try:
        from utils_python.utils_pose_correction import _rotation_matrix_to_axis_angle

        return _rotation_matrix_to_axis_angle(matrices)
    except ImportError:
        from utils_python.rotation_tools import matrot2aa

        return matrot2aa(matrices)


def _make_pose_prior(hidden_size, latent_size):
    try:
        from utils_python.utils_pose_correction import _VPoserPrior

        return _VPoserPrior(hidden_size=hidden_size, latent_size=latent_size)
    except ImportError:
        from utils_python.ik_engine import VPoser

        model_params = SimpleNamespace(
            model_params=SimpleNamespace(
                num_neurons=hidden_size,
                latentD=latent_size,
            )
        )
        return VPoser(model_params)


def _encode_mean(model, pose):
    if hasattr(model, "encode_mean"):
        return model.encode_mean(pose)
    return model.encode(pose).mean


def _decode_pose(model, latent):
    result = model.decode(latent)
    return result if torch.is_tensor(result) else result["pose_body"].reshape(latent.shape[0], -1)


class PosePriorCharacterizationTests(unittest.TestCase):
    def test_six_dimensional_rotation_decoder(self):
        values = torch.tensor(
            [
                [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                [0.2, 0.4, -0.7, 0.1, 0.3, -0.5],
            ],
            dtype=torch.float64,
        )
        matrices = _rotation_6d_to_matrix(values)
        self.assertEqual(tuple(matrices.shape), (2, 3, 3))
        torch.testing.assert_close(
            matrices[0], torch.eye(3, dtype=torch.float64), atol=1e-12, rtol=1e-12
        )
        products = matrices.transpose(1, 2) @ matrices
        torch.testing.assert_close(
            products,
            torch.eye(3, dtype=torch.float64).expand(2, -1, -1),
            atol=1e-12,
            rtol=1e-12,
        )
        torch.testing.assert_close(
            torch.linalg.det(matrices),
            torch.ones(2, dtype=torch.float64),
            atol=1e-12,
            rtol=1e-12,
        )

    def test_matrix_to_axis_angle_for_identity_and_quarter_turn(self):
        cosine = math.cos(math.pi / 2.0)
        sine = math.sin(math.pi / 2.0)
        matrices = torch.tensor(
            [
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
            ],
            dtype=torch.float64,
        )
        axis_angles = _matrix_to_axis_angle(matrices)
        expected = torch.tensor(
            [[0.0, 0.0, 0.0], [0.0, 0.0, math.pi / 2.0]],
            dtype=torch.float64,
        )
        torch.testing.assert_close(axis_angles, expected, atol=1e-7, rtol=1e-7)

    def test_matrix_to_axis_angle_remains_finite_near_pi(self):
        axis = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
        axis = axis / torch.linalg.vector_norm(axis)
        angle = math.pi - 1e-6
        skew = torch.stack(
            (
                torch.stack((axis.new_zeros(()), -axis[2], axis[1])),
                torch.stack((axis[2], axis.new_zeros(()), -axis[0])),
                torch.stack((-axis[1], axis[0], axis.new_zeros(()))),
            )
        )
        rotation = (
            torch.eye(3, dtype=torch.float64)
            + math.sin(angle) * skew
            + (1.0 - math.cos(angle)) * (skew @ skew)
        ).unsqueeze(0).requires_grad_()

        axis_angle = _matrix_to_axis_angle(rotation)
        torch.testing.assert_close(
            torch.linalg.vector_norm(axis_angle),
            torch.tensor(angle, dtype=torch.float64),
            atol=1e-7,
            rtol=1e-7,
        )
        torch.testing.assert_close(
            axis_angle[0] / torch.linalg.vector_norm(axis_angle[0]),
            axis,
            atol=1e-7,
            rtol=1e-7,
        )
        axis_angle.square().sum().backward()
        self.assertTrue(torch.isfinite(rotation.grad).all())

    def test_pose_prior_inference_shapes(self):
        torch.manual_seed(17)
        model = _make_pose_prior(hidden_size=16, latent_size=4)
        model.eval()
        pose = torch.linspace(-0.2, 0.2, 126).reshape(2, 63)
        latent_mean = _encode_mean(model, pose)
        decoded_pose = _decode_pose(model, latent_mean)

        self.assertEqual(tuple(latent_mean.shape), (2, 4))
        self.assertEqual(tuple(decoded_pose.shape), (2, 63))
        self.assertTrue(torch.isfinite(latent_mean).all())
        self.assertTrue(torch.isfinite(decoded_pose).all())


if __name__ == "__main__":
    unittest.main()
