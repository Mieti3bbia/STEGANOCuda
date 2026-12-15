# Input data

- `synthetic/` holds locally generated experimental inputs and manifests.
- `datasets/` holds external datasets obtained with permission.

Git ignores generated inputs in these directories. Keep small hand-checked
test cases in `tests/fixtures/` and version experiment parameters in
`benchmarks/configs/`. M01 uses the bundled `tests/fixtures/tiny.pgm` and
temporary test inputs. No external images are needed.

Record source, version, license, checksums, conversion history and seeds.
Preserve originals. Conversion can alter image statistics. Ground truth
belongs to controlled evaluation and stays separate from single-image analysis.
