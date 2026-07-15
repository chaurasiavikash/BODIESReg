import tempfile
import unittest
from pathlib import Path

from utils_python.body_model import resolve_body_model_file


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return path


class BodyModelFileResolutionTests(unittest.TestCase):
    def test_smpl_official_flat_folder_resolves_gendered_pkl(self):
        with tempfile.TemporaryDirectory() as directory:
            model_root = Path(directory) / "body_models" / "smpl"
            female = _touch(model_root / "basicmodel_f_lbs_10_207_0_v1.1.0.pkl")
            male = _touch(model_root / "basicmodel_m_lbs_10_207_0_v1.1.0.pkl")
            neutral = _touch(model_root / "basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl")

            self.assertEqual(resolve_body_model_file(directory, "smpl", "female"), female.as_posix())
            self.assertEqual(resolve_body_model_file(directory, "smpl", "male"), male.as_posix())
            self.assertEqual(resolve_body_model_file(directory, "smpl", "neutral"), neutral.as_posix())

    def test_smplh_official_flat_folder_resolves_case_insensitive_gender(self):
        with tempfile.TemporaryDirectory() as directory:
            model_root = Path(directory) / "body_models" / "smplh"
            female = _touch(model_root / "SMPLH_FEMALE.npz")
            male = _touch(model_root / "SMPLH_MALE.npz")
            neutral = _touch(model_root / "SMPLH_NEUTRAL.npz")

            self.assertEqual(resolve_body_model_file(directory, "smplh", "female"), female.as_posix())
            self.assertEqual(resolve_body_model_file(directory, "smplh", "male"), male.as_posix())
            self.assertEqual(resolve_body_model_file(directory, "smplh", "neutral"), neutral.as_posix())

    def test_smplx_official_flat_folder_prefers_npz_over_pkl(self):
        with tempfile.TemporaryDirectory() as directory:
            model_root = Path(directory) / "body_models" / "smplx"
            female = _touch(model_root / "SMPLX_FEMALE.npz")
            _touch(model_root / "SMPLX_FEMALE.pkl")
            _touch(model_root / "SMPLX_MALE.npz")
            _touch(model_root / "SMPLX_NEUTRAL.npz")

            self.assertEqual(resolve_body_model_file(directory, "smplx", "female"), female.as_posix())

    def test_smplx_official_flat_folder_requires_npz(self):
        with tempfile.TemporaryDirectory() as directory:
            model_root = Path(directory) / "body_models" / "smplx"
            _touch(model_root / "SMPLX_FEMALE.pkl")

            with self.assertRaises(FileNotFoundError):
                resolve_body_model_file(directory, "smplx", "female")

    def test_smplh_extended_gender_folder_layout_resolves_each_gender(self):
        with tempfile.TemporaryDirectory() as directory:
            model_root = Path(directory) / "body_models" / "smplh"
            female = _touch(model_root / "female" / "model.npz")
            male = _touch(model_root / "male" / "model.npz")
            neutral = _touch(model_root / "neutral" / "model.npz")

            self.assertEqual(resolve_body_model_file(directory, "smplh", "female"), female.as_posix())
            self.assertEqual(resolve_body_model_file(directory, "smplh", "male"), male.as_posix())
            self.assertEqual(resolve_body_model_file(directory, "smplh", "neutral"), neutral.as_posix())

    def test_multiple_matching_files_raise_error(self):
        with tempfile.TemporaryDirectory() as directory:
            model_root = Path(directory) / "body_models" / "smplh"
            _touch(model_root / "SMPLH_FEMALE.npz")
            _touch(model_root / "smplh_female_extra.npz")

            with self.assertRaises(ValueError):
                resolve_body_model_file(directory, "smplh", "female")


if __name__ == "__main__":
    unittest.main()
