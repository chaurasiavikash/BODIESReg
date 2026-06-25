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
