# Next Action Plan

## Tomorrow

### 1. Clean repository clutter

- Review files in `extra/`.
- Review loose files at repository root.
- Decide what should stay, move to `docs/`, move to `extra/`, or be removed.
- Avoid deleting anything unless purpose is known or backup exists.

### 2. Blender result visualizer

- Add or polish Blender visualization script for registered results.
- Use existing working code as source.
- Make paths user-editable and consistent with `results/<mesh_name>/`.
- Load saved vertices, mesh, joints, and segmentation where useful.
- Keep command/run instructions simple.

### 3. Naming cleanup

- Replace remaining `FastReg` text with `BODIESReg` in project-owned files.
- Keep environment name and local paths unchanged unless there is a strong reason.
- Check README, manual, script comments, printed messages, and metadata files.
- Make a safe repo-rename plan:
  - rename GitHub repository after code text is cleaned
  - verify clone URL and remote URL
  - update README links after repo rename
  - keep old links redirected where GitHub supports it

### 4. High-value release checklist

- Final README and user manual pass.
- Linux and Windows smoke tests.
- One clean example dataset with expected output notes.
- License, citation, and authorship wording check.
- Small final dead-code pass after naming cleanup.
- Preflight/config diagnostics review so missing files fail with clear messages.

### Final smoke checks

- Run syntax checks.
- Run one `python scripts/main.py` smoke test.
- Run one small batch smoke test.
- Run visualization and post-processing smoke tests.
