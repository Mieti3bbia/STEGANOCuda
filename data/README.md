# Input data

- `synthetic/` holds locally generated experimental inputs and manifests.
- `datasets/` holds external datasets obtained with permission.

Git ignores generated inputs in these directories. Keep small hand-checked
test cases in `tests/fixtures/` and version experiment parameters in
`benchmarks/configs/`. The suite uses `tests/fixtures/tiny.pgm` for file I/O
and insufficient statistical support, and `tests/fixtures/analysis.pgm`
for the [hand-calculated analysis](../documents/guides/algorithm_traceability.md#acceptance-evidence).
No external images are needed. The [M03 trial](../README.md#generare-e-verificare-una-prova-controllata)
uses `tiny.pgm` as its original. Keep each generated PGM and its JSON
manifest together in a fresh directory under `synthetic/` for longer runs.

Record source, version, license, checksums, conversion history and seeds.
Preserve originals. Conversion can alter image statistics. Ground truth
belongs to controlled evaluation and stays separate from single-image analysis.
