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
