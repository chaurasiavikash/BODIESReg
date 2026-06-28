# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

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
import csv
import socket
import hashlib
import traceback
import contextlib
from concurrent.futures import ProcessPoolExecutor, as_completed


# -----------------------------------------------------------------------------
# USER CONFIGURATION
# -----------------------------------------------------------------------------

MODEL_NAME = "smplh"          # Options: "smpl", "smplh", "smplx"
INPUT_DIR = "./data/chi3d"
OUTPUT_DIR = "./results/"
OBJ_FILE_NAME = ""            # Empty string processes all non-hidden files in INPUT_DIR.
INPUT_UNIT = "auto"           # "auto", "m", "cm", or "mm".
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
BATCH_HEADLESS = True         # Disable debug plots and GUI backends for auto batch runs.
BATCH_LOG_TO_FILE = True      # Redirect full worker output to per-file logs.
BATCH_LOG_DIR = None          # None means OUTPUT_DIR/.batch_state/logs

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


def batch_logs_dir():
    """Return folder containing one log file per processed scan."""
    return BATCH_LOG_DIR or os.path.join(batch_state_dir(), "logs")


def batch_manifest_path():
    """Return path where current batch file list is written."""
    return os.path.join(batch_state_dir(), "file_list.txt")


def batch_summary_path():
    """Return CSV summary path for the current batch run."""
    return os.path.join(batch_state_dir(), "batch_summary.csv")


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


def file_log_path(file_name):
    """Return per-file worker log path."""
    return os.path.join(batch_logs_dir(), f"{file_token(file_name)}.log")


def prepare_batch_state(files):
    """Create batch state folders and write the exact file list for this run."""
    os.makedirs(batch_locks_dir(), exist_ok=True)
    os.makedirs(batch_done_dir(), exist_ok=True)
    os.makedirs(batch_logs_dir(), exist_ok=True)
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
    if BATCH_HEADLESS:
        os.environ["BODIESREG_SHOW_DEBUG_PLOTS"] = "0"
        os.environ.setdefault("MPLBACKEND", "Agg")
        os.environ.setdefault("GLOG_minloglevel", "2")
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    if MODE == "manual":
        os.environ["BODIESREG_DEVICE"] = "cpu"
        os.environ["BODIESREG_DISABLE_MPS"] = "1"
        os.environ.setdefault("BODIESREG_THREAD_MODE", "safe")
        return

    if BATCH_DEVICE and BATCH_DEVICE != "auto":
        os.environ["BODIESREG_DEVICE"] = BATCH_DEVICE
    if BATCH_DEVICE == "cpu":
        os.environ["BODIESREG_DISABLE_MPS"] = "1"

    if BATCH_THREAD_MODE:
        os.environ["BODIESREG_THREAD_MODE"] = BATCH_THREAD_MODE


@contextlib.contextmanager
def redirect_worker_output_to_log(log_file):
    """Redirect Python and native stdout/stderr to the worker log file."""
    log_file.flush()
    saved_stdout_fd = os.dup(1)
    saved_stderr_fd = os.dup(2)
    try:
        os.dup2(log_file.fileno(), 1)
        os.dup2(log_file.fileno(), 2)
        with contextlib.redirect_stdout(log_file), contextlib.redirect_stderr(log_file):
            yield
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
            log_file.flush()
        finally:
            os.dup2(saved_stdout_fd, 1)
            os.dup2(saved_stderr_fd, 2)
            os.close(saved_stdout_fd)
            os.close(saved_stderr_fd)


def run_pipeline_for_file(file_name):
    """Run one configured pipeline job. Heavy imports happen after worker env is configured."""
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
        input_unit=INPUT_UNIT,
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


def run_one_mesh(file_name):
    """Worker entry point with lock handling, logging, and status metadata."""
    lock_path = None
    log_path = file_log_path(file_name) if BATCH_LOG_TO_FILE else ""
    start_time = time.strftime('%Y-%m-%d %H:%M:%S')
    start_seconds = time.time()
    end_time = start_time

    def finish(status, error=""):
        nonlocal end_time
        end_time = time.strftime('%Y-%m-%d %H:%M:%S')
        runtime_seconds = time.time() - start_seconds
        return {
            "file": file_name,
            "status": status,
            "error": error,
            "start_time": start_time,
            "end_time": end_time,
            "runtime_seconds": runtime_seconds,
            "log_path": log_path,
        }

    try:
        if BATCH_SKIP_COMPLETED and os.path.exists(file_done_path(file_name)):
            return finish("skipped_done")

        lock_path = acquire_file_lock(file_name)
        if BATCH_USE_LOCKFILES and lock_path is None:
            return finish("skipped_locked")

        if BATCH_LOG_TO_FILE:
            os.makedirs(batch_logs_dir(), exist_ok=True)
            with open(log_path, "w") as log_file:
                log_file.write(f"file={file_name}\n")
                log_file.write(f"start_time={start_time}\n\n")
                log_file.flush()
                with redirect_worker_output_to_log(log_file):
                    run_pipeline_for_file(file_name)
        else:
            run_pipeline_for_file(file_name)

        mark_file_done(file_name)
        return finish("done")
    except Exception:
        error = traceback.format_exc()
        if BATCH_LOG_TO_FILE and log_path:
            os.makedirs(batch_logs_dir(), exist_ok=True)
            with open(log_path, "a") as log_file:
                log_file.write("\nERROR\n")
                log_file.write(error)
        return finish("failed", error)
    finally:
        try:
            import matplotlib.pyplot as plt
            plt.close("all")
        except Exception:
            pass
        release_file_lock(lock_path)


def write_batch_summary(results):
    """Write compact CSV summary for all attempted files."""
    os.makedirs(batch_state_dir(), exist_ok=True)
    fieldnames = ["file", "status", "start_time", "end_time", "runtime_seconds", "log_path"]
    with open(batch_summary_path(), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            row = {key: result.get(key, "") for key in fieldnames}
            row["runtime_seconds"] = f"{float(row['runtime_seconds']):.3f}" if row["runtime_seconds"] != "" else ""
            writer.writerow(row)


def run_batch():
    """Run configured batch, optionally in parallel, with duplicate-work protection."""
    batch_start_seconds = time.perf_counter()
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
    print(f"Logs: {batch_logs_dir() if BATCH_LOG_TO_FILE else 'disabled'}")

    results = []

    if workers == 1:
        for file_name in files:
            print(f"[start] {file_name}")
            result = run_one_mesh(file_name)
            results.append(result)
            log_note = f", see log: {result['log_path']}" if result["status"] == "failed" and result["log_path"] else ""
            runtime_note = f" ({result['runtime_seconds']:.2f} s)" if result["status"] in ("done", "failed") else ""
            print(f"[{result['status']}] {file_name}{runtime_note}{log_note}")
            if result["status"] == "failed" and not BATCH_CONTINUE_ON_ERROR:
                break
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            future_to_file = {executor.submit(run_one_mesh, file_name): file_name for file_name in files}
            for future in as_completed(future_to_file):
                result = future.result()
                results.append(result)
                file_name = result["file"]
                status = result["status"]
                log_note = f", see log: {result['log_path']}" if status == "failed" and result["log_path"] else ""
                runtime_note = f" ({result['runtime_seconds']:.2f} s)" if status in ("done", "failed") else ""
                print(f"[{status}] {file_name}{runtime_note}{log_note}")
                if status == "failed" and not BATCH_CONTINUE_ON_ERROR:
                    break

    write_batch_summary(results)

    failures = [result for result in results if result["status"] == "failed"]
    successes = sum(1 for result in results if result["status"] == "done")
    skipped_done = sum(1 for result in results if result["status"] == "skipped_done")
    skipped_locked = sum(1 for result in results if result["status"] == "skipped_locked")
    successful_runtimes = [result["runtime_seconds"] for result in results if result["status"] == "done"]
    total_runtime = time.perf_counter() - batch_start_seconds

    print("################################")
    print("Batch summary")
    print("################################")
    print(f"Successful: {successes}")
    print(f"Skipped already done: {skipped_done}")
    print(f"Skipped locked: {skipped_locked}")
    print(f"Failed: {len(failures)}")
    print(f"Total batch time: {total_runtime:.2f} s")
    if successful_runtimes:
        print(f"Average time per successful case: {sum(successful_runtimes) / len(successful_runtimes):.2f} s")
    print(f"Summary CSV: {batch_summary_path()}")

    if failures:
        for result in failures:
            print(f"Failed file: {result['file']}")
            if result["log_path"]:
                print(f"  log: {result['log_path']}")
            else:
                print(result["error"])
        raise RuntimeError(f"Batch completed with {len(failures)} failed file(s).")


if __name__ == "__main__":
    run_batch()
