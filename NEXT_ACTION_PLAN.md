# Next Action Plan

## Today

### Headless batch processor

- Make `scripts/batch_processor.py` run auto batch jobs without opening GUI windows.
- Keep terminal output compact.
- Write full worker output to per-file logs.
- Write `results/.batch_state/batch_summary.csv`.
- Keep lock files and done markers unchanged.

## Tomorrow

### GUI polish

- Review vertex aligner presentation.
- Consider a simple grid or reference floor in the Open3D scene.
- Keep controls simple.
- Revisit correspondence selector aspect ratio.
- Compare compact layout against preserved-aspect layout.

### Copyright and license preambles

- Decide project-owned header text.
- Do not copy third-party proprietary headers into project-owned code.
- Leave inherited/vendor files with their existing headers.
- Add short author/copyright header only where appropriate.

### Final checks

- Run syntax checks.
- Run one single-scan smoke test.
- Run one small batch smoke test.
- Run post-processing smoke test.
- Review README and user manual against current behavior.
