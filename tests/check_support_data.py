"""Check local BODIESReg support-data installation.

Run from the repository root after downloading external support files:

    python tests/check_support_data.py

This is a diagnostic script, not a unit test. Missing SMPL-H, SMPL-X, or DMPL
files are allowed if you do not plan to use them. VPoser, MediaPipe, bundled
JSON metadata, and at least one usable SMPL-family model are required.
"""

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils_python.body_model import BodyModel, resolve_body_model_file


SUPPORT_DIR = PROJECT_ROOT / "support_data"
GENDERS = ("neutral", "female", "male")
MODEL_FAMILIES = ("smpl", "smplh", "smplx")

REQUIRED_FILES = (
    ("MediaPipe pose task", SUPPORT_DIR / "pose_detector" / "pose_landmarker_heavy.task"),
    ("VPoser config", SUPPORT_DIR / "vposer_v2_05" / "V02_05.yaml"),
    (
        "VPoser checkpoint",
        SUPPORT_DIR
        / "vposer_v2_05"
        / "snapshots"
        / "V02_05_epoch=08_val_loss=0.03.ckpt",
    ),
    ("SMPL segmentation JSON", SUPPORT_DIR / "json_files" / "smpl_vert_segmentation.json"),
    ("SMPL-X segmentation JSON", SUPPORT_DIR / "json_files" / "smplx_vert_segmentation.json"),
    ("SMPL part colors JSON", SUPPORT_DIR / "json_files" / "smpl_part_colors.json"),
    ("SMPL-X part colors JSON", SUPPORT_DIR / "json_files" / "smplx_part_colors.json"),
)

LAYOUT_HELP = {
    "smpl": (
        "Copy files from extracted smpl/models/ into support_data/body_models/smpl/: "
        "basicmodel_f_*.pkl, basicmodel_m_*.pkl, basicmodel_neutral_*.pkl."
    ),
    "smplh": (
        "Use either support_data/body_models/smplh/{female,male,neutral}/model.npz "
        "or flat SMPLH_FEMALE.npz, SMPLH_MALE.npz, SMPLH_NEUTRAL.npz."
    ),
    "smplx": (
        "Copy extracted models/smplx/ to support_data/body_models/smplx/ with "
        "SMPLX_FEMALE.npz, SMPLX_MALE.npz, SMPLX_NEUTRAL.npz."
    ),
}

COMMON_WRONG_LOCATIONS = (
    SUPPORT_DIR / "body_models" / "smpl" / "smpl" / "models",
    SUPPORT_DIR / "body_models" / "smpl" / "models",
    SUPPORT_DIR / "body_models" / "smplx" / "models" / "smplx",
    SUPPORT_DIR / "body_models" / "models" / "smplx",
)


def _print_check(ok, label, detail):
    status = "OK" if ok else "MISSING"
    print(f"[{status}] {label}")
    print(f"      {detail}")


def check_required_files():
    print("Required shared files")
    missing = []
    for label, path in REQUIRED_FILES:
        ok = path.is_file()
        _print_check(ok, label, path.relative_to(PROJECT_ROOT))
        if not ok:
            missing.append(path)
    return missing


def check_common_wrong_locations():
    found = [path for path in COMMON_WRONG_LOCATIONS if path.exists()]
    if not found:
        return

    print("\nPossible misplaced model folders")
    for path in found:
        print(f"[CHECK] {path.relative_to(PROJECT_ROOT)}")
    print("      Move files into the documented support_data/body_models/{model}/ folder.")


def _try_load_model(model_name, gender):
    try:
        model_path = resolve_body_model_file(SUPPORT_DIR, model_name, gender)
    except FileNotFoundError:
        return "missing", None, "not found"
    except ValueError as error:
        return "error", None, str(error)

    try:
        BodyModel(model_path, num_betas=16)
    except Exception as error:
        return "error", model_path, str(error)

    return "ok", model_path, "loaded successfully"


def check_body_models():
    print("\nBody models")
    ready = {}
    had_error = False

    for model_name in MODEL_FAMILIES:
        print(f"\n{model_name}")
        ready_genders = []
        missing_genders = []
        family_had_error = False
        for gender in GENDERS:
            status, model_path, detail = _try_load_model(model_name, gender)
            if status == "ok":
                ready_genders.append(gender)
                print(f"[OK] {gender}: {Path(model_path).relative_to(PROJECT_ROOT)} ({detail})")
            elif status == "missing":
                missing_genders.append(gender)
                print(f"[MISSING] {gender}: {detail}")
            else:
                had_error = True
                family_had_error = True
                location = Path(model_path).relative_to(PROJECT_ROOT) if model_path else "resolver"
                print(f"[ERROR] {gender}: {location}")
                print(f"        {detail}")

        if ready_genders:
            ready[model_name] = ready_genders
            print(f"      Ready: set MODEL_NAME = \"{model_name}\" and GENDER to {ready_genders}.")
        elif family_had_error:
            print("      Not ready because matching files were found but could not be loaded.")
        else:
            print(f"      Not ready. {LAYOUT_HELP[model_name]}")
        if ready_genders and missing_genders:
            print(f"      Missing genders: {missing_genders}. That is fine if you do not use them.")

    return ready, had_error


def check_dmpls():
    print("\nDMPL files (optional)")
    available = []
    for gender in GENDERS:
        path = SUPPORT_DIR / "body_models" / "dmpls" / gender / "model.npz"
        if path.is_file():
            available.append(gender)
            print(f"[OK] {gender}: {path.relative_to(PROJECT_ROOT)}")
        else:
            print(f"[MISSING] {gender}: optional")

    if available:
        print(f"      DMPL files found for {available}. Current main pipeline does not require them.")
    else:
        print("      DMPL files missing. Fine unless you intentionally enable DMPL transfer.")


def print_summary(required_missing, ready_models, had_model_error):
    print("\nSummary")
    if required_missing:
        print("[FAIL] Required shared files are missing. Download/copy those before running pipeline.")
    if had_model_error:
        print("[WARN] At least one body model file was found but could not be used.")
    if not ready_models:
        print("[FAIL] No SMPL-family model is ready. Add at least one supported model family.")

    for model_name, genders in ready_models.items():
        print(f"[READY] {model_name}: use GENDER = {genders}")

    if not required_missing and ready_models:
        print("[PASS] Support data looks ready for available model families.")
        return 0
    return 1


def main():
    print("BODIESReg support-data check")
    print(f"Repository: {PROJECT_ROOT}")
    print(f"Support data: {SUPPORT_DIR.relative_to(PROJECT_ROOT)}\n")

    required_missing = check_required_files()
    check_common_wrong_locations()
    ready_models, had_model_error = check_body_models()
    check_dmpls()
    return print_summary(required_missing, ready_models, had_model_error)


if __name__ == "__main__":
    raise SystemExit(main())
