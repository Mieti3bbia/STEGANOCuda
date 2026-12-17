# Run artifacts

Git ignores generated output here. Store raw observations and run metadata
under `benchmarks/<run-id>/`, figures under `figures/` and diagnostics under
`logs/`. Keep versioned inputs and parameters outside this directory.

The [Colab notebook](../notebooks/SteganoCUDA_Colab.ipynb) writes to an
independent runtime output directory and can export a ZIP. Save the archive
before disconnecting. Keep the revision, environment, configuration and test
status with each run. Only report measurements actually taken on the recorded
hardware. The diagnostics archive includes `analysis.txt`, `analysis.json`
and `tiny.json` for the two bundled fixtures. M03 adds the generated
`trial.pgm`, three manifests (`trial.json`, `repeat.json`, `control.json`)
and the verification reports `fidelity.json` and `clean-fidelity.json`.

For M04 check `export.json` first. The GPU acceptance run requires
`complete` set to true and `gpu_validation` set to `passed`.
Keep `m04-agreement.json`, both JUnit reports and the per-command
`*-execution.json` records with their [original run](../docs/colab_workflow.md#validate-m04-on-colab).
Theoretical occupancy is derived from launch and device limits.
No achieved occupancy or speedup is measured by M04.

For [M05](../docs/colab_workflow.md#validate-m05-on-colab), retain
`m05-agreement.json`, `occupancy.json`, the naive and optimized reports,
both JUnit files and the export summary. A full GPU run requires 16 CPU
and three CUDA passes without skips. Keep optional profiler and sanitizer
logs with the run. Single-call diagnostics are separate from benchmark data.
