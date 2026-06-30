import unittest

import torch

import utils_python.lbs as lbs_module


def _run_skinning(betas, pose, v_template, shapedirs, posedirs,
                  joint_regressor, parents, weights):
    if hasattr(lbs_module, "linear_blend_skinning"):
        return lbs_module.linear_blend_skinning(
            betas,
            pose,
            v_template,
            shapedirs,
            posedirs,
            joint_regressor,
            parents,
            weights,
        )
    return lbs_module.lbs(
        betas,
        pose,
        v_template,
        shapedirs,
        posedirs,
        joint_regressor,
        parents,
        weights,
        dtype=betas.dtype,
    )


class LinearBlendSkinningCharacterizationTests(unittest.TestCase):
    def setUp(self):
        dtype = torch.float64
        self.betas = torch.tensor(
            [[0.2, -0.1]], dtype=dtype, requires_grad=True
        )
        self.pose = torch.tensor(
            [[0.1, -0.2, 0.05, 0.0, 0.15, -0.1]],
            dtype=dtype,
            requires_grad=True,
        )
        self.v_template = torch.tensor(
            [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]],
            dtype=dtype,
            requires_grad=True,
        )
        self.shapedirs = torch.tensor(
            [
                [[0.1, 0.0], [0.0, 0.2], [0.0, 0.0]],
                [[0.0, 0.1], [0.2, 0.0], [0.0, -0.1]],
                [[0.0, 0.0], [0.0, 0.1], [0.2, 0.0]],
            ],
            dtype=dtype,
        )
        self.posedirs = (
            torch.arange(81, dtype=dtype).reshape(9, 9) - 40.0
        ) / 1000.0
        self.joint_regressor = torch.tensor(
            [[1.0, 0.0, 0.0], [0.0, 0.5, 0.5]], dtype=dtype
        )
        self.parents = torch.tensor([-1, 0], dtype=torch.long)
        self.weights = torch.tensor(
            [[1.0, 0.0], [0.25, 0.75], [0.1, 0.9]], dtype=dtype
        )

    def test_outputs_match_known_good_implementation(self):
        vertices, joints = _run_skinning(
            self.betas,
            self.pose,
            self.v_template,
            self.shapedirs,
            self.posedirs,
            self.joint_regressor,
            self.parents,
            self.weights,
        )

        expected_vertices = torch.tensor(
            [
                [
                    [0.014912087108, -0.026599163849, -0.009064752761],
                    [0.927469676504, 0.039652107861, 0.138318653943],
                    [-0.038800940047, 1.009748145587, 0.197389858557],
                ]
            ],
            dtype=torch.float64,
        )
        expected_joints = torch.tensor(
            [
                [
                    [0.020000000000, -0.020000000000, 0.000000000000],
                    [0.448213009463, 0.527881694145, 0.170100757652],
                ]
            ],
            dtype=torch.float64,
        )

        torch.testing.assert_close(vertices, expected_vertices, atol=1e-11, rtol=1e-10)
        torch.testing.assert_close(joints, expected_joints, atol=1e-11, rtol=1e-10)
        self.assertEqual(vertices.dtype, torch.float64)
        self.assertEqual(joints.device, self.betas.device)

    def test_gradients_match_known_good_implementation(self):
        vertices, joints = _run_skinning(
            self.betas,
            self.pose,
            self.v_template,
            self.shapedirs,
            self.posedirs,
            self.joint_regressor,
            self.parents,
            self.weights,
        )
        loss = vertices.square().sum() + 0.3 * joints.square().sum()
        loss.backward()

        expected_betas = torch.tensor(
            [[0.045343016259, 0.423796552875]], dtype=torch.float64
        )
        expected_pose = torch.tensor(
            [[
                0.006414179465,
                0.010377842683,
                -0.090299319257,
                0.055776966060,
                -0.170786666632,
                -0.050619348768,
            ]],
            dtype=torch.float64,
        )
        expected_template = torch.tensor(
            [[
                [-0.1658259544464, -0.001195779550530, 0.6531809443944],
                [2.122056063738, 0.2203434899847, 0.01288246114120],
                [0.1318593435162, 2.131183485250, 0.08928456853279],
            ]],
            dtype=torch.float64,
        )

        torch.testing.assert_close(self.betas.grad, expected_betas, atol=1e-10, rtol=1e-9)
        torch.testing.assert_close(self.pose.grad, expected_pose, atol=1e-10, rtol=1e-9)
        torch.testing.assert_close(
            self.v_template.grad, expected_template, atol=1e-10, rtol=1e-9
        )


if __name__ == "__main__":
    unittest.main()
