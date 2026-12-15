# Benchmark configurations

Use `configs/` for versioned parameters. No benchmark executable,
configuration schema or performance data exists yet.

Start with deterministic correctness workloads. Before adding a measured
configuration, record its input manifest and seeds, algorithm version, backend,
device selection, block and batch sizes, warmups, repetitions and timing
boundaries. Follow the [experiment protocol](../docs/experiments.md).

Keep measurements and machine-specific logs in [results/](../results/README.md).
CTest durations do not measure application performance.
