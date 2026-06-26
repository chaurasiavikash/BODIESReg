# Next Action Plan

## Next Session

### 1. Commit current checkpoint

- Review pending diff.
- Confirm no generated data files are staged.
- Commit README, manual, ignore rules, and new `extra/chi3d_smplx_extractor.py`.

### 2. Final documentation pass

- Check README from fresh-user point of view.
- Check `docs/user_manual.md` for missing commands and stale names.
- Make sure CHI3D extractor, Blender viewer, repose, reshape, and custom pose are documented.
- Keep wording short, human, and non-promotional.

### 3. Naming cleanup

- Confirm naming scan remains clean.
- Keep `BODIESReg` naming in project-owned docs, comments, and printed messages.
- Do not rename environment names or user-local paths unless needed.
- Prepare safe GitHub repo rename notes.

### 4. Release hygiene

- Check `requirements.txt` and `environment.yml` once more.
- Check license/citation/authorship wording.
- Check support-data instructions and placeholders.
- Check `.gitignore` against expected generated outputs.

### 5. Smoke tests before release branch

- `python -m py_compile scripts/*.py utils_python/utils_*.py error_analysis/*.py extra/*.py`
- `python scripts/main.py`
- `python scripts/load_registered_data.py`
- `python scripts/post_processor.py`
- Small `python scripts/batch_processor.py` run.
- Optional Blender and CHI3D extractor smoke tests if data available.

### Later

- Linux test.
- Windows test.
- Add GIFs for vertex aligner, pose editor, and correspondence selector.
- Add one polished example result folder or expected-output screenshots.

## Next Release Pass

### 1. Finalize current documentation

- Review the vertical pipeline chart and Usage section in `README.md`.
- Replace the remaining CHI3D link placeholder when the final link is available.
- Commit the documentation checkpoint.

### 2. Run core regression tests

- Run automatic registration with `colored_data.obj`.
- Run automatic registration with `colorless_data.obj`.
- Run manual registration through the vertex aligner, pose editor, and correspondence selector.
- Verify that saved vertices, joints, correspondences, and errors use the documented coordinate frames and original input units.
- Run the post-processor and NPY exporter.

### 3. Test supported platforms

- Test macOS with CPU and MPS.
- Test Linux with CPU and CUDA when available.
- Test Windows with CPU and CUDA when available.
- Record the command, Python version, PyTorch version, device, result, and failure details for each test.

### 4. Check repository contents

- Confirm Git tracks only the example meshes and `support_data/pretrained_models/smpl_faces.npy` from restricted support data.
- Confirm model weights, private datasets, generated results, caches, and `.DS_Store` files remain ignored.
- Check that README paths match files present in a clean clone.

### 5. Prepare the release candidate

- Run syntax checks across project-owned Python modules.
- Review license, authorship, citation, and third-party acknowledgments.
- Add GUI GIFs after functional testing.
- Create a release tag only after cross-platform checks pass.

### Release acceptance criteria

- Colored and colorless example scans complete registration.
- Manual GUI sequence remains responsive and contains native GUI crashes within child processes.
- Saved outputs use the documented coordinate frames and units.
- Post-processing completes without warnings.
- A clean clone contains every required example file and no private assets.
- README instructions work in a clean environment.

Keep the current architecture fixed except for confirmed bugs. Avoid further refactoring before the release candidate.
