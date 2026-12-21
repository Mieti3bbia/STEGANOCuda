# Run artifacts

Git ignores generated output here. Store raw observations and run metadata
under `benchmarks/<run-id>/`. Keep versioned inputs in [benchmarks/configs](../benchmarks/configs/).

For [M09](../documents/guides/colab_workflow.md#validate-m09-on-colab), keep the
whole diagnostics ZIP. Check it with `python scripts/evidence.py path/to/run.zip`.
`manifest.json` lists file digests, `sources.zip` holds the build inputs and
`commands.jsonl` records the command arguments and exit codes. The selected
campaign directories in `export.json` each contain a matched `config.json` and
`report.json`. Preserve external input data separately. Use the
[replay instructions](../benchmarks/README.md#ripetere-un-benchmark-m09)
to create a separate measurement series.

For [M07](../benchmarks/README.md) keep `report.json`, `cases.csv`, `samples.csv`,
`kernels.csv` and SVGs together. Check the host, source and binary provenance,
case statuses, measurement scope and `omitted` count. In Colab, `export.json`
identifies the latest `benchmark_folder` and optional `scaling_folder`.
`benchmark_validation: cpu_only` provides no GPU timing evidence.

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
`*-execution.json` records with their [original run](../documents/guides/colab_workflow.md#validate-m04-on-colab).
Theoretical occupancy is derived from launch and device limits.
No achieved occupancy or speedup is measured by M04.

For [M05](../documents/guides/colab_workflow.md#validate-m05-on-colab), retain
`m05-agreement.json`, `occupancy.json`, the naive and optimized reports,
both JUnit files and the export summary. A full GPU run requires 16 CPU
and three CUDA passes without skips. Keep optional profiler and sanitizer
logs with the run. Single-call diagnostics are separate from benchmark data.
