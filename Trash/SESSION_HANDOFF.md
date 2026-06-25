# BODIESReg Session Handoff

Date: 2026-06-16

## Current State

- `scripts/main_test4.py` is running successfully with Open3D-only mesh handling.
- `scripts/main.py` now runs through `scripts.pipeline_runner` and uses the flexible runtime profile.
- Runtime detection is centralized in `utils_python/utils_main.py`.
- CPU default is conservative: `smpl_to_scan` Chamfer, smaller chunks, safe thread caps.
- CUDA default is accuracy-oriented: bidirectional Chamfer, larger chunks, balanced thread caps.
- MPS remains opt-in via `BODIESREG_DEVICE=mps`.

## Important Changes Made

- Removed active `trimesh` and `pymeshlab` usage from the main tested paths.
- Added Open3D helpers:
  - `make_o3d_triangle_mesh`
  - `load_mesh_open3d`
  - `open3d_mesh_vertices`
- Added `RuntimeConfig` and env overrides:
  - `BODIESREG_DEVICE`
  - `BODIESREG_THREAD_MODE`
  - `BODIESREG_CHAMFER_DIRECTION`
  - `BODIESREG_CHAMFER_SCAN_TO_SMPL_WEIGHT`
  - `BODIESREG_CHAMFER_CHUNK_SIZE`
  - `BODIESREG_DOWNSAMPLING`
  - `BODIESREG_FINAL_BIDIR_FRACTION`
  - `BODIESREG_FINAL_SCAN_TO_SMPL_WEIGHT`
- Extended Chamfer loss to support:
  - `smpl_to_scan`
  - `scan_to_smpl`
  - `bidirectional`
  - weighted bidirectional
- Guarded CUDA-only memory cleanup in `utils_python/utils_pose_correction.py` so CPU-only Torch builds do not call `.cuda()`.
- Fixed `python -m scripts.main` by using a relative import fallback for `pipeline_runner`.

## Key Discussion Decisions

- Do not use KD-tree correspondence. Prior experiments showed it gives wrong results.
- Keep PyTorch autograd for differentiable SMPL fitting.
- Avoid numerical gradients and scalar-only Levenberg-Marquardt.
- Keep optimizer/loss behavior unchanged for now, except runtime Chamfer direction support.
- Current safe default on CPU should remain `SMPL -> scan`.

## Known Details

- `scripts/main_test4.py` has its own `NUM_ITERATIONS`.
- `scripts/main.py` has a separate `NUM_ITERATIONS`, currently independent of `main_test4.py`.
- `scripts/pipeline_runner.py` also has Step 8 fine tuning hard-coded to `1000` iterations.
- If the full pipeline seems to run too long, check both:
  - `scripts/main.py: NUM_ITERATIONS`
  - `scripts/pipeline_runner.py: finetune_optimized_body_parameters(..., num_iterations=1000)`

## Suggested Next Steps

- Tomorrow-night cleanup plan:
  - Start with dead-code cleanup in `utils_python/`.
  - Audit usage before deleting anything. Prefer `rg` checks and compile after each small removal.
  - Keep editor modules separate so they can be upgraded later:
    - `utils_aligner.py`
    - `utils_pose_editor.py`
    - `utils_vertex_selection.py`
    - `utils_postProcessor.py`
  - Likely cleanup targets:
    - `utils_main copy.py`
    - backup files
    - obsolete commented blocks
    - duplicate visualization helpers
    - stale test-only helpers
  - Cross-platform test pass:
    - macOS current machine
    - Linux conda environment
    - Windows conda environment
    - CPU path first, then CUDA/Linux if available, MPS/mac as optional acceleration path.
  - Core commands to test:
    - `python scripts/main.py`
    - `python scripts/batch_processor.py`
    - `python scripts/post_processor.py`
    - `python scripts/load_registered_data.py`
  - Publication cleanup:
    - consistent BODIESReg naming
    - clean README
    - clean comments
    - clear diagnostics
    - copyright/license headers where appropriate
    - make authorship clear for code written in this project
    - preserve third-party headers where code is inherited
  - Code-quality rule:
    - one module at a time
    - no clever refactor
    - no behavior change unless verified
    - compile and smoke test after each meaningful edit
- Long-term quality goal:
  - See `QUALITY_ROADMAP.md` for the plan to bring BODIESReg to a publication-quality and portfolio-quality engineering standard after the current feature/fix pass is complete.
  - The goal is for the code to demonstrate serious human-modeling engineering quality, suitable for research publication, collaboration, and future high-level technical job applications.
- Publication-level cleanup pass for the current core workflow:
  - Make the current `auto`, `manual`, and `post_processor` code paths clean, consistent, and publication-ready.
  - Add professional file headers/license/copyright notices where appropriate. Use the MPG/SMPL-style header as a reference pattern, but verify what text is legally appropriate for BODIESReg before copying third-party wording directly.
  - Standardize script entry points so users can run direct commands such as `python scripts/main.py` and `python scripts/post_processor.py`.
  - Keep the core implementation organized around the current files:
    - `scripts/main.py`
    - `scripts/pipeline_runner.py`
    - `scripts/post_processor.py`
    - `utils_python/utils_main.py`
    - `utils_python/utils_aligner.py`
    - `utils_python/utils_pose_editor.py`
    - `utils_python/utils_vertex_selection.py`
    - `utils_python/utils_postProcessor.py`
- Extras folder cleanup and coordination:
  - Add or polish utilities for custom pose creation.
  - Add or polish visualization of the registered mesh.
  - Add or polish Blender visualization/export helpers.
  - Add or polish registration/error calculation tools.
  - Reuse the user's existing working scripts from different locations, then coordinate naming, imports, config paths, and outputs so they fit the main BODIESReg workflow.
- Make Step 8 fine-tuning iterations configurable, probably with `FINE_TUNE_ITERATIONS` in `scripts/main.py` and an optional `fine_tune_iterations` argument in `run_pipeline`.
- Add a printed line before Step 6 and Step 8 showing the exact iteration count.
- Consider adding a quick `BODIESREG_NUM_ITERATIONS` env override for reproducible command-line tests.
- Later, replace hard-coded iteration counts with adaptive stopping for Step 6 and Step 8:
  - Use `base_loss` as the primary stopping and best-parameter-selection metric because it measures geometric mesh fit.
  - Treat `reg_loss` as diagnostic/guardrail behavior because it penalizes deviation from the initial SMPL parameters.
  - If `reg_loss_weight > 0`, optimization may still use `total_loss = base_loss + reg_loss_weight * reg_loss`, but early stopping and returned best parameters should be based on best `base_loss`.
  - Track best base loss, best iteration, best parameter snapshot, patience/min-delta plateau logic, max iteration safety cap, and printed diagnostics for base/reg/total/best-base.
- After that, run:
  - `python -m scripts.main`
  - `python scripts/main_test4.py`

## Commands That Were Useful

```bash
python -m scripts.main
python scripts/main_test4.py
BODIESREG_CHAMFER_DIRECTION=bidirectional python -m scripts.main
BODIESREG_FINAL_BIDIR_FRACTION=0.1 BODIESREG_FINAL_SCAN_TO_SMPL_WEIGHT=0.1 python -m scripts.main
```
