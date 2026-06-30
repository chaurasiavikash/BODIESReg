import pickle
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from utils_python.body_model import BodyModel, resolve_body_model_file
from utils_python.utils_model import (
    load_default_body_parameters,
    verify_body_parameters_match_model,
)


MODEL_LAYOUTS = {
    "smpl": (24, 207, 72),
    "smplh": (52, 459, 156),
    "smplx": (55, 486, 165),
}


def _model_arrays(model_name):
    joint_count, pose_direction_count, _ = MODEL_LAYOUTS[model_name]
    vertex_count = 4
    template = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    shapedirs = (
        np.arange(vertex_count * 3 * 6, dtype=np.float64).reshape(
            vertex_count, 3, 6
        )
        - 20.0
    ) / 1000.0
    posedirs = (
        np.arange(vertex_count * 3 * pose_direction_count, dtype=np.float64)
        .reshape(vertex_count, 3, pose_direction_count)
        % 17
        - 8.0
    ) / 10000.0
    joint_regressor = np.zeros((joint_count, vertex_count), dtype=np.float64)
    for joint_index in range(joint_count):
        joint_regressor[joint_index, joint_index % vertex_count] = 1.0
    parents = np.arange(joint_count, dtype=np.int32) - 1
    parents[0] = -1
    kintree = np.vstack((parents, np.arange(joint_count, dtype=np.int32)))
    weights = np.zeros((vertex_count, joint_count), dtype=np.float64)
    weights[:, 0] = 1.0
    return {
        "v_template": template,
        "f": np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32),
        "shapedirs": shapedirs,
        "posedirs": posedirs,
        "J_regressor": joint_regressor,
        "kintree_table": kintree,
        "weights": weights,
    }


def _write_model(path, model_name):
    arrays = _model_arrays(model_name)
    if path.suffix == ".npz":
        np.savez(path, **arrays)
    else:
        with path.open("wb") as handle:
            pickle.dump(arrays, handle, protocol=2)


class BodyModelCharacterizationTests(unittest.TestCase):
    def test_parameter_verifier_reports_model_family_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "smplh.npz"
            _write_model(model_path, "smplh")
            model = BodyModel(model_path.as_posix(), num_betas=4, dtype=torch.float64)
            parameters, _ = load_default_body_parameters(model)
            parameters["pose_hand"] = torch.zeros(1, 6, dtype=torch.float64)

            with self.assertRaisesRegex(
                ValueError,
                "Saved body parameters do not match configured 'smplh' model",
            ):
                verify_body_parameters_match_model(
                    parameters,
                    model,
                    "smplh",
                    "parameters.pt",
                )

    def test_static_defaults_apply_canonical_z_up_orientation(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "smplx.npz"
            _write_model(model_path, "smplx")
            model = BodyModel(model_path.as_posix(), num_betas=4, dtype=torch.float64)

            parameters, vertices = load_default_body_parameters(model)

            self.assertEqual(
                set(parameters),
                {"root_orient", "pose_body", "pose_hand", "trans", "betas"},
            )
            for value in parameters.values():
                self.assertEqual(value.dtype, torch.float64)
                self.assertEqual(value.device, model.init_v_template.device)
            torch.testing.assert_close(
                parameters["root_orient"],
                torch.tensor(
                    [[0.0, math.pi / math.sqrt(2.0), math.pi / math.sqrt(2.0)]],
                    dtype=torch.float64,
                ),
            )
            for name in ("pose_body", "pose_hand", "trans", "betas"):
                torch.testing.assert_close(
                    parameters[name], torch.zeros_like(parameters[name])
                )
            torch.testing.assert_close(
                torch.as_tensor(vertices),
                model(root_orient=parameters["root_orient"]).v[0].detach().cpu(),
                atol=1e-12,
                rtol=1e-12,
            )

    def test_static_defaults_include_zero_dmpls_when_model_uses_them(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_path = root / "smplh.npz"
            dmpl_path = root / "dmpl.npz"
            _write_model(model_path, "smplh")
            np.savez(dmpl_path, eigvec=np.ones((4, 3, 3), dtype=np.float64))
            model = BodyModel(
                model_path.as_posix(),
                num_betas=4,
                num_dmpls=3,
                dmpl_fname=dmpl_path.as_posix(),
                dtype=torch.float64,
            )

            parameters, _ = load_default_body_parameters(model)

            self.assertEqual(tuple(parameters["dmpls"].shape), (1, 3))
            torch.testing.assert_close(
                parameters["dmpls"], torch.zeros_like(parameters["dmpls"])
            )

    def test_default_outputs_for_supported_model_families(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for model_name, (joint_count, _, full_pose_size) in MODEL_LAYOUTS.items():
                model_path = root / f"{model_name}.npz"
                _write_model(model_path, model_name)
                model = BodyModel(model_path.as_posix(), num_betas=4, dtype=torch.float64)
                output = model()

                self.assertEqual(model.model_type, model_name)
                self.assertEqual(tuple(output.v.shape), (1, 4, 3))
                self.assertEqual(tuple(output.Jtr.shape), (1, joint_count, 3))
                self.assertEqual(tuple(output.full_pose.shape), (1, full_pose_size))
                self.assertEqual(tuple(output.f.shape), (2, 3))
                self.assertEqual(output.v.dtype, torch.float64)
                torch.testing.assert_close(
                    output.v[0],
                    torch.tensor(_model_arrays(model_name)["v_template"]),
                    atol=1e-12,
                    rtol=1e-12,
                )

    def test_translation_batching_and_gradients(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "smplh.npz"
            _write_model(model_path, "smplh")
            model = BodyModel(model_path.as_posix(), num_betas=4, dtype=torch.float64)

            root_orient = torch.tensor(
                [[0.1, -0.05, 0.02], [-0.1, 0.03, 0.04]],
                dtype=torch.float64,
                requires_grad=True,
            )
            pose_body = torch.zeros(2, 63, dtype=torch.float64, requires_grad=True)
            betas = torch.tensor(
                [[0.2, -0.1, 0.05, 0.0], [0.1, 0.0, -0.05, 0.2]],
                dtype=torch.float64,
                requires_grad=True,
            )
            translation = torch.tensor(
                [[0.5, -0.25, 0.1], [-0.2, 0.3, -0.4]],
                dtype=torch.float64,
                requires_grad=True,
            )
            without_translation = model(
                root_orient=root_orient,
                pose_body=pose_body,
                betas=betas,
            )
            with_translation = model(
                root_orient=root_orient,
                pose_body=pose_body,
                betas=betas,
                trans=translation,
            )

            torch.testing.assert_close(
                with_translation.v,
                without_translation.v + translation[:, None, :],
            )
            torch.testing.assert_close(
                with_translation.Jtr,
                without_translation.Jtr + translation[:, None, :],
            )
            with_translation.v.square().sum().backward()
            for gradient in (root_orient.grad, pose_body.grad, betas.grad, translation.grad):
                self.assertIsNotNone(gradient)
                self.assertTrue(torch.isfinite(gradient).all())

    def test_dmpl_count_is_limited_by_available_directions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_path = root / "smplh.npz"
            dmpl_path = root / "dmpl.npz"
            _write_model(model_path, "smplh")
            np.savez(dmpl_path, eigvec=np.ones((4, 3, 3), dtype=np.float64))

            model = BodyModel(
                model_path.as_posix(),
                num_betas=4,
                num_dmpls=8,
                dmpl_fname=dmpl_path.as_posix(),
                dtype=torch.float64,
            )
            self.assertEqual(model.num_dmpls, 3)
            output = model(dmpls=torch.tensor([[0.1, 0.2, 0.3]], dtype=torch.float64))
            self.assertEqual(tuple(output.v.shape), (1, 4, 3))

    def test_plain_pickle_model_remains_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "smpl.pkl"
            _write_model(model_path, "smpl")
            model = BodyModel(model_path.as_posix(), num_betas=4, dtype=torch.float64)
            self.assertEqual(tuple(model().v.shape), (1, 4, 3))

    def test_model_file_resolution_requires_one_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory) / "body_models" / "smplh" / "neutral"
            model_dir.mkdir(parents=True)
            model_path = model_dir / "model.npz"
            _write_model(model_path, "smplh")
            resolved = resolve_body_model_file(directory, "smplh", "neutral")
            self.assertEqual(resolved, model_path.as_posix())

            _write_model(model_dir / "second.pkl", "smplh")
            with self.assertRaises(ValueError):
                resolve_body_model_file(directory, "smplh", "neutral")


if __name__ == "__main__":
    unittest.main()
