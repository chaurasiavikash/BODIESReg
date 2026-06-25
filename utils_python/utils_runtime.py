# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
Runtime device, threading, and optimization-profile configuration.
"""

import os
from dataclasses import dataclass
from typing import Optional

import torch


def setup_device(device_preference=None):
    """Configure device: CUDA > MPS > CPU, with explicit override support."""
    device_preference = (device_preference or os.getenv('BODIESREG_DEVICE', 'auto')).lower()
    mps_disabled = os.getenv('BODIESREG_DISABLE_MPS', '0').lower() in ('1', 'true', 'yes', 'on')

    if device_preference == 'cpu':
        print("Using CPU device by BODIESREG_DEVICE override")
        return torch.device('cpu')

    if device_preference == 'cuda':
        if torch.cuda.is_available():
            print(f"GPUs available: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
            return torch.device('cuda')
        print("BODIESREG_DEVICE=cuda requested but CUDA is unavailable. Falling back to CPU.")
        return torch.device('cpu')

    if device_preference == 'mps':
        if mps_disabled:
            print("BODIESREG_DEVICE=mps requested but BODIESREG_DISABLE_MPS=1. Falling back to CPU.")
            return torch.device('cpu')
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            try:
                torch.zeros(1, device='mps')
                print("Using Metal Performance Shaders (MPS) by BODIESREG_DEVICE override")
                return torch.device('mps')
            except Exception as e:
                print(f"MPS failed ({e}), falling back to CPU")
                return torch.device('cpu')
        print("BODIESREG_DEVICE=mps requested but MPS is unavailable. Falling back to CPU.")
        return torch.device('cpu')

    if torch.cuda.is_available():
        print(f"GPUs available: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        return torch.device('cuda')

    if not mps_disabled:
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            try:
                torch.zeros(1, device='mps')
                print("Using Metal Performance Shaders (MPS) automatically. Set BODIESREG_DISABLE_MPS=1 to force CPU.")
                return torch.device('mps')
            except Exception as e:
                print(f"MPS failed ({e}), falling back to CPU")
                return torch.device('cpu')

    print("Using CPU device.")
    return torch.device('cpu')

def print_gpu_memory():
    """Print current GPU memory usage statistics."""
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i} memory allocated: {torch.cuda.memory_allocated(i) / 1024**2:.2f} MB")
            print(f"GPU {i} memory cached: {torch.cuda.memory_reserved(i) / 1024**2:.2f} MB")
    elif (
        hasattr(torch, "mps")
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
        and comp_device.type == 'mps'
    ):
        try:
            print(f"MPS memory allocated: {torch.mps.current_allocated_memory() / 1024**2:.2f} MB")
        except Exception:
            print("MPS memory monitoring unavailable.")
    else:
        print("No GPU available to monitor memory.")

# Set up computation device
comp_device = setup_device()


def _env_int(name, default):
    """Read integer environment override with a typed default."""
    value = os.getenv(name)
    if value in (None, ''):
        return default
    return int(value)


def _env_float(name, default):
    """Read float environment override with a typed default."""
    value = os.getenv(name)
    if value in (None, ''):
        return default
    return float(value)


def _env_bool(name, default):
    """Read boolean environment override with common true strings."""
    value = os.getenv(name)
    if value in (None, ''):
        return default
    return value.lower() in ('1', 'true', 'yes', 'on')


@dataclass
class RuntimeConfig:
    """Hardware and Chamfer settings chosen before optimization starts."""
    device: torch.device
    chamfer_direction: str
    chamfer_scan_to_smpl_weight: float
    chamfer_chunk_size: int
    downsampling: Optional[int]
    thread_mode: str
    final_bidirectional_fraction: float = 0.0
    final_scan_to_smpl_weight: float = 0.1


@dataclass
class OptimizationConfig:
    """Optimizer settings that users can override from scripts or environment."""
    log_interval: int = 100
    record_loss_history: bool = False
    use_torch_compile: bool = False
    adam_iterations: Optional[int] = None
    lbfgs_iterations: Optional[int] = None
    fine_tune_iterations: int = 1000


def make_runtime_config(device=None):
    """Create runtime profile from detected device plus BODIESREG_* overrides."""
    device = torch.device(device or comp_device)
    device_type = device.type
    thread_mode = os.getenv('BODIESREG_THREAD_MODE')
    if thread_mode is None:
        thread_mode = 'balanced' if device_type == 'cuda' else 'safe'
    thread_mode = thread_mode.lower()

    default_direction = 'bidirectional' if device_type == 'cuda' else 'smpl_to_scan'
    chamfer_direction = os.getenv('BODIESREG_CHAMFER_DIRECTION', default_direction).lower()

    default_weight = 1.0 if chamfer_direction == 'bidirectional' else 0.0
    chamfer_scan_to_smpl_weight = _env_float('BODIESREG_CHAMFER_SCAN_TO_SMPL_WEIGHT', default_weight)

    default_chunk_size = 2048 if device_type == 'cuda' else 512
    chamfer_chunk_size = _env_int('BODIESREG_CHAMFER_CHUNK_SIZE', default_chunk_size)

    default_downsampling = 20000 if device_type == 'cuda' else 10000
    downsampling_value = os.getenv('BODIESREG_DOWNSAMPLING')
    if downsampling_value is None:
        downsampling = default_downsampling
    elif downsampling_value.lower() in ('none', '0', ''):
        downsampling = None
    else:
        downsampling = int(downsampling_value)

    return RuntimeConfig(
        device=device,
        chamfer_direction=chamfer_direction,
        chamfer_scan_to_smpl_weight=chamfer_scan_to_smpl_weight,
        chamfer_chunk_size=chamfer_chunk_size,
        downsampling=downsampling,
        thread_mode=thread_mode,
        final_bidirectional_fraction=_env_float('BODIESREG_FINAL_BIDIR_FRACTION', 0.0),
        final_scan_to_smpl_weight=_env_float('BODIESREG_FINAL_SCAN_TO_SMPL_WEIGHT', 0.1),
    )


def make_optimization_config():
    """Create optimizer profile from BODIESREG_* environment overrides."""
    log_interval = max(1, _env_int('BODIESREG_LOG_INTERVAL', 100))
    adam_value = os.getenv('BODIESREG_ADAM_ITERATIONS')
    lbfgs_value = os.getenv('BODIESREG_LBFGS_ITERATIONS')

    return OptimizationConfig(
        log_interval=log_interval,
        record_loss_history=_env_bool('BODIESREG_RECORD_LOSS_HISTORY', False),
        use_torch_compile=_env_bool('BODIESREG_USE_TORCH_COMPILE', False),
        adam_iterations=None if adam_value in (None, '') else int(adam_value),
        lbfgs_iterations=None if lbfgs_value in (None, '') else int(lbfgs_value),
        fine_tune_iterations=_env_int('BODIESREG_FINE_TUNE_ITERATIONS', 1000),
    )


def apply_runtime_thread_settings(runtime_config):
    """Apply conservative torch thread limits for selected runtime profile."""
    thread_mode = runtime_config.thread_mode
    if thread_mode == 'safe':
        thread_count = 1
    elif thread_mode == 'balanced':
        thread_count = min(4, os.cpu_count() or 1)
    elif thread_mode == 'max':
        thread_count = os.cpu_count() or 1
    else:
        raise ValueError(f"Unknown BODIESREG_THREAD_MODE: {thread_mode}")

    torch.set_num_threads(thread_count)
    try:
        torch.set_num_interop_threads(max(1, min(2, thread_count)))
    except RuntimeError:
        pass
    return thread_count


def print_runtime_config(runtime_config):
    """Print runtime choices once so runs are reproducible from logs."""
    print("Runtime profile:")
    print(f"  device: {runtime_config.device}")
    print(f"  thread_mode: {runtime_config.thread_mode}")
    print(f"  chamfer_direction: {runtime_config.chamfer_direction}")
    print(f"  chamfer_scan_to_smpl_weight: {runtime_config.chamfer_scan_to_smpl_weight}")
    print(f"  chamfer_chunk_size: {runtime_config.chamfer_chunk_size}")
    print(f"  downsampling: {runtime_config.downsampling}")


def print_optimization_config(optimization_config):
    """Print optimizer choices once so runs are reproducible from logs."""
    print("Optimization profile:")
    print(f"  log_interval: {optimization_config.log_interval}")
    print(f"  record_loss_history: {optimization_config.record_loss_history}")
    print(f"  use_torch_compile: {optimization_config.use_torch_compile}")
    print(f"  adam_iterations: {optimization_config.adam_iterations}")
    print(f"  lbfgs_iterations: {optimization_config.lbfgs_iterations}")
    print(f"  fine_tune_iterations: {optimization_config.fine_tune_iterations}")
