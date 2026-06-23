"""
BODIESReg batch processor.

Run:
    python scripts/batch_processor.py

This script processes one mesh or every non-hidden file in INPUT_DIR.
For parallel batch mode, each scan runs in its own Python process.
"""

import os
import sys
import time
import socket
import hashlib
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed


# -----------------------------------------------------------------------------
# USER CONFIGURATION
# -----------------------------------------------------------------------------

MODEL_NAME = "smplh"          # Options: "smpl", "smplh", "smplx"
INPUT_DIR = "./data/"
OUTPUT_DIR = "./results/"
OBJ_FILE_NAME = ""            # Empty string processes all non-hidden files in INPUT_DIR.
GENDER = "neutral"            # Options depend on available body model folders.
MODE = "auto"                 # "auto" or "manual". Manual GUI mode is forced to sequential.

VERBOSE = False
NUM_ITERATIONS = 50 
NUM_ADAM_ITERATIONS = 10 
FINE_TUNE_ITERATIONS = 100
DOWNSAMPLING = None

# Optional reusable initialization for batch scans from same coordinate system.
CUSTOM_PARAMETERS = None
CUSTOM_TRANSFORMATION = None
CUSTOM_TRANSFORMATION_UI = None

# Batch execution.
BATCH_PARALLEL = True
BATCH_WORKERS = None          # None means automatic worker count.
BATCH_CONTINUE_ON_ERROR = True
BATCH_USE_LOCKFILES = True    # Prevent duplicate work across parallel workers or multiple launchers.
BATCH_SKIP_COMPLETED = True   # Skip files that already have done markers.

# Worker runtime.
# "cpu" is most reliable for many parallel workers.
# "auto", "cuda", or "mps" can be used for hardware experiments.
BATCH_DEVICE = "cpu"
BATCH_THREAD_MODE = "safe"    # "safe", "balanced", or "max".
BATCH_STATE_DIR = None        # None means OUTPUT_DIR/.batch_state


project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)


def collect_input_files():
    """Return files to process, preserving existing loader extension checks."""
    if OBJ_FILE_NAME:
        return [OBJ_FILE_NAME]

    files = []
    for file_name in sorted(os.listdir(INPUT_DIR)):
        file_path = os.path.join(INPUT_DIR, file_name)
        if file_name.startswith(".") or not os.path.isfile(file_path):
            continue
        files.append(file_name)
    return files


def batch_state_dir():
    """Return folder used for manifest, lock files, and done markers."""
    return BATCH_STATE_DIR or os.path.join(OUTPUT_DIR, ".batch_state")


def batch_locks_dir():
    """Return folder containing one lock file per active scan."""
    return os.path.join(batch_state_dir(), "locks")


def batch_done_dir():
    """Return folder containing one done marker per completed scan."""
    return os.path.join(batch_state_dir(), "done")


def batch_manifest_path():
    """Return path where current batch file list is written."""
    return os.path.join(batch_state_dir(), "file_list.txt")


def file_token(file_name):
    """Build a stable, filesystem-safe token for batch state files."""
    digest = hashlib.sha1(file_name.encode("utf-8")).hexdigest()[:12]
    stem = os.path.splitext(os.path.basename(file_name))[0]
    safe_stem = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in stem)
    return f"{safe_stem}_{digest}"


def file_lock_path(file_name):
    """Return lock-file path for one input mesh."""
    return os.path.join(batch_locks_dir(), f"{file_token(file_name)}.lock")


def file_done_path(file_name):
    """Return done-marker path for one input mesh."""
    return os.path.join(batch_done_dir(), f"{file_token(file_name)}.done")


def prepare_batch_state(files):
    """Create batch state folders and write the exact file list for this run."""
    os.makedirs(batch_locks_dir(), exist_ok=True)
    os.makedirs(batch_done_dir(), exist_ok=True)
    with open(batch_manifest_path(), "w") as f:
        for file_name in files:
            f.write(f"{file_name}\n")


def acquire_file_lock(file_name):
    """Create an exclusive lock file so two workers do not process one scan."""
    if not BATCH_USE_LOCKFILES:
        return None

    lock_path = file_lock_path(file_name)
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return None

    with os.fdopen(fd, "w") as f:
        f.write(f"pid={os.getpid()}\n")
        f.write(f"host={socket.gethostname()}\n")
        f.write(f"time={time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"file={file_name}\n")
    return lock_path


def release_file_lock(lock_path):
    """Remove worker lock after success, failure, or early return."""
    if lock_path and os.path.exists(lock_path):
        os.remove(lock_path)


def mark_file_done(file_name):
    """Write completion marker used by restartable batch runs."""
    os.makedirs(batch_done_dir(), exist_ok=True)
    with open(file_done_path(file_name), "w") as f:
        f.write(f"time={time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"file={file_name}\n")


def choose_worker_count(num_files):
    """Choose worker count while keeping manual GUI mode sequential."""
    if not BATCH_PARALLEL or MODE == "manual":
        return 1
    if BATCH_WORKERS is not None:
        return max(1, min(int(BATCH_WORKERS), num_files))

    cpu_count = os.cpu_count() or 1
    return max(1, min(num_files, cpu_count))


def configure_worker_runtime():
    """Set device/thread environment before importing torch-heavy pipeline code."""
    if MODE == "manual":
        os.environ["FASTREG_DEVICE"] = "cpu"
        os.environ["FASTREG_DISABLE_MPS"] = "1"
        os.environ.setdefault("FASTREG_THREAD_MODE", "safe")
        return

    if BATCH_DEVICE and BATCH_DEVICE != "auto":
        os.environ["FASTREG_DEVICE"] = BATCH_DEVICE
    if BATCH_DEVICE == "cpu":
        os.environ["FASTREG_DISABLE_MPS"] = "1"

    if BATCH_THREAD_MODE:
        os.environ["FASTREG_THREAD_MODE"] = BATCH_THREAD_MODE


def run_one_mesh(file_name):
    """Worker entry point. Heavy imports happen after worker env is configured."""
    lock_path = None
    try:
        if BATCH_SKIP_COMPLETED and os.path.exists(file_done_path(file_name)):
            return file_name, "skipped_done", ""

        lock_path = acquire_file_lock(file_name)
        if BATCH_USE_LOCKFILES and lock_path is None:
            return file_name, "skipped_locked", ""

        configure_worker_runtime()

        from utils_python.utils_main import Config
        try:
            from scripts.pipeline_runner import run_pipeline
        except ImportError:
            from pipeline_runner import run_pipeline

        config = Config(
            obj_file_name=file_name,
            input_dir=INPUT_DIR,
            output_dir=OUTPUT_DIR,
            gender=GENDER,
            model_name=MODEL_NAME,
        )

        run_pipeline(
            mode=MODE,
            verbose=VERBOSE,
            config=config,
            num_iterations=NUM_ITERATIONS,
            downsampling=DOWNSAMPLING,
            adam_iterations=NUM_ADAM_ITERATIONS,
            lbfgs_iterations=max(0, NUM_ITERATIONS - NUM_ADAM_ITERATIONS),
            fine_tune_iterations=FINE_TUNE_ITERATIONS,
            custom_parameters=CUSTOM_PARAMETERS,
            custom_transformation=CUSTOM_TRANSFORMATION,
            custom_transformation_UI=CUSTOM_TRANSFORMATION_UI,
        )

        mark_file_done(file_name)
        return file_name, "done", ""
    except Exception:
        return file_name, "failed", traceback.format_exc()
    finally:
        release_file_lock(lock_path)


def run_batch():
    """Run configured batch, optionally in parallel, with duplicate-work protection."""
    files = collect_input_files()
    if not files:
        raise ValueError(f"No input files found in {INPUT_DIR}")

    workers = choose_worker_count(len(files))
    prepare_batch_state(files)
    print("################################")
    print("BODIESReg batch processing")
    print("################################")
    print(f"Files: {len(files)}")
    print(f"Workers: {workers}")
    print(f"Worker device: {BATCH_DEVICE}")
    print(f"Thread mode: {BATCH_THREAD_MODE}")
    print(f"Batch state: {batch_state_dir()}")

    results = []

    if workers == 1:
        for file_name in files:
            print(f"Processing mesh: {file_name}")
            result = run_one_mesh(file_name)
            results.append(result)
            print(f"[{result[1]}] {file_name}")
            if result[1] == "failed" and not BATCH_CONTINUE_ON_ERROR:
                break
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            future_to_file = {executor.submit(run_one_mesh, file_name): file_name for file_name in files}
            for future in as_completed(future_to_file):
                result = future.result()
                results.append(result)
                file_name, status, error = result
                print(f"[{status}] {file_name}")
                if status == "failed" and not BATCH_CONTINUE_ON_ERROR:
                    break

    failures = [(file_name, error) for file_name, status, error in results if status == "failed"]
    successes = sum(1 for _, status, _ in results if status == "done")
    skipped_done = sum(1 for _, status, _ in results if status == "skipped_done")
    skipped_locked = sum(1 for _, status, _ in results if status == "skipped_locked")

    print("################################")
    print("Batch summary")
    print("################################")
    print(f"Successful: {successes}")
    print(f"Skipped already done: {skipped_done}")
    print(f"Skipped locked: {skipped_locked}")
    print(f"Failed: {len(failures)}")

    if failures:
        for file_name, error in failures:
            print(f"\nFailed file: {file_name}")
            print(error)
        raise RuntimeError(f"Batch completed with {len(failures)} failed file(s).")


if __name__ == "__main__":
    run_batch()
