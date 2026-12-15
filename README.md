# SteganoCUDA — Scientific Literature Index

**Destination:** `references/papers/README.md`  
**Project:** MSc Parallel and Distributed Programming, University of Camerino — Track 3, Image Processing and Manipulation (Parallelized).

## 1. Purpose and scope

This directory contains references supporting classical statistical image steganalysis, controlled synthetic test fixtures, and the experimental comparison of sequential CPU, CUDA and multi-GPU computation. The primary contribution is parallel algorithm design, GPU memory optimization, histogram contention, reductions and batch scalability.

**No AI/ML:** no learned classifiers, training, neural networks, pretrained models, inference services or AI-dependent preprocessing. Papers that discuss such methods are background references only; use their classical mathematical, computational or experimental contributions. Controlled test-image generation is exclusively for reproducible evaluation, not general-purpose concealed communication. A statistical indicator is not proof of hidden information.

The index is curated from the preceding project bibliography. Links and bibliographic metadata have not been independently reverified in this revision. A listed filename is a proposed local name, not a claim that the PDF has been downloaded. Obtain the publications lawfully; use university access if needed. If a link is broken, search by title/DOI and record the actual version obtained. Do not treat inaccessible papers as read.

## 2. Directory organization

```text
references/
  papers/
    README.md
    01_classical_steganalysis/     # P01–P05
    02_gpu_steganalysis/           # P06–P10
    03_parallel_computing/         # P11–P16
    04_experimental_evaluation/    # P17–P20
  technical/                     # T01–T07, where downloaded
  lectures/
  notebooks/
```

Keep the identifiers stable even if filenames change. `Essential` means a primary source for the core implementation or performance analysis, not that every method in that publication must be implemented. `Recommended` supports the core; `Optional` and `Background` do not expand the MVP.

## 3. Classical statistical steganalysis

| ID | Publication | Priority | Proposed local filename | Source |
|---|---|---|---|---|
| P01 | Westfeld & Pfitzmann, *Attacks on Steganographic Systems* (1999) | Essential | `P01_1999_Attacks_on_Steganographic_Systems.pdf` | [PDF](https://users.ece.cmu.edu/~adrian/487-s06/westfeld-pfitzmann-ihw99.pdf) |
| P02 | Fridrich, Goljan & Du, *Reliable Detection of LSB Steganography in Color and Grayscale Images* (2001) | Essential | `P02_2001_Reliable_LSB_Detection.pdf` | [PDF](https://ws.binghamton.edu/fridrich/Research/acmwrkshp_version.pdf) |
| P03 | Fridrich, Goljan & Du, *Detecting LSB Steganography in Color and Gray-Scale Images* (2001) | Essential | `P03_2001_Detecting_LSB_Steganography.pdf` | [DOI](https://doi.org/10.1109/93.959097) |
| P04 | Dumitrescu, Wu & Wang, *Detection of LSB Steganography via Sample Pair Analysis* (2003) | Recommended | `P04_2003_Sample_Pair_Analysis.pdf` | [PDF](https://www.ece.mcmaster.ca/~sorina/papers/LSBfinalTSP.pdf) |
| P05 | *A Review of Image Steganalysis Techniques for Digital Forensics* (2018) | Background | `P05_2018_Steganalysis_Review.pdf` | [PDF](https://muhammetbaykara.com/wp-content/uploads/2018/10/ymhgece_stego.pdf) |

P01 provides the background for pairs-of-values and chi-square analysis. The project's current pair diagnostic is not automatically equivalent to the paper's complete test or a p-value. P02/P03 are primary sources to resolve RS group definitions, assumptions, estimators and invalid cases before implementation. P04 is an alternative, not a mandatory algorithm. P05 is for context.

## 4. GPU steganalysis and related image processing

| ID | Publication | Priority | Proposed local filename | Source |
|---|---|---|---|---|
| P06 | *Parallelization of Least Significant Bit Algorithm for Image Steganography in GPU using CUDA* (2017) | Recommended | `P06_2017_CUDA_LSB.pdf` | [PDF](https://www.ijecs.in/index.php/ijecs/article/view/2623/2425) |
| P07 | *Accelerating the DCTR Features Extraction for JPEG Steganalysis Based on CUDA* (2016) | Essential HPC precedent | `P07_2016_CUDA_DCTR.pdf` | [Publisher](https://library.imaging.org/ei/articles/28/8/art00013) |
| P08 | Holub & Fridrich, *Low Complexity Features for JPEG Steganalysis Using Undecimated DCT* (2015) | Optional | `P08_2015_DCTR_Features.pdf` | [PDF](https://ws.binghamton.edu/fridrich/Research/DCTR.pdf) |
| P09 | *Finding Incompatible Blocks for Reliable JPEG Steganalysis* (2024) | Optional | `P09_2024_Incompatible_JPEG_Blocks.pdf` | [arXiv](https://arxiv.org/abs/2402.13660) |
| P10 | *Advancing the JPEG Compatibility Attack: Theory, Performance, Robustness, and Practice* (2023) | Optional | `P10_2023_JPEG_Compatibility.pdf` | [PDF](https://ws.binghamton.edu/fridrich/Research/JCA_IHMMSec23.pdf) |

P07 is the closest GPU steganalysis precedent for memory access, feature extraction and aggregation. Read the computational techniques, not any learned detection pipeline. P06 is relevant only to controlled fixture evaluation. JPEG and DCT are optional; the core uses lossless 8-bit PGM images.

## 5. Parallel computing and optimization

| ID | Publication | Priority | Proposed local filename | Source |
|---|---|---|---|---|
| P11 | *Efficient Histogram Algorithms for NVIDIA CUDA Compatible Devices* (2007) | Recommended | `P11_2007_GPU_Histograms.pdf` | [PDF](https://users.cecs.anu.edu.au/~ramtin/papers/2007/ICSPCS_2007.pdf) |
| P12 | *Compiling Generalized Histograms for GPU* (SC20, 2020) | Essential | `P12_2020_Generalized_GPU_Histograms.pdf` | [PDF](https://hjemmesider.diku.dk/~zgh600/Publications/gen-histo-sc20.pdf) |
| P13 | *Modeling Utilization to Identify Shared-Memory Atomic Bottlenecks* (2025) | Essential | `P13_2025_Atomic_Bottlenecks.pdf` | [arXiv](https://arxiv.org/abs/2503.17893) |
| P14 | *Optimized Parallel Reduction for Regular and Irregular Segments on GPU* (2026) | Recommended | `P14_2026_Parallel_Reduction.pdf` | [DOI](https://doi.org/10.1002/cpe.70715) |
| P15 | *Fast Analysis of Molecular Dynamics Trajectories with Graphics Processing Units* (2011) | Recommended | `P15_2011_Multi_GPU_Histograms.pdf` | [Full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC3085256/) |
| P16 | *CADISHI: Fast Parallel Calculation of Particle-Pair Distance Histograms on CPUs and GPUs* (2019) | Recommended | `P16_2019_CADISHI.pdf` | [Publisher](https://www.sciencedirect.com/science/article/pii/S0010465518303667) |

P11/P12 motivate histogram designs and aggregation. P13 supports analysis of contention and the dependence on input distributions. P14 supports reduction design. P15/P16 concern other application domains: reuse only relevant parallel-computing patterns, not their domain algorithms or unsupported performance claims.

## 6. Datasets and experimental evaluation

| ID | Publication | Priority | Proposed local filename | Source |
|---|---|---|---|---|
| P17 | *Break Our Steganographic System: The Ins and Outs of Organizing BOSS* (2011) | Essential | `P17_2011_BOSS.pdf` | [DOI](https://doi.org/10.1007/978-3-642-24178-9_5) |
| P18 | *REVEAL: A Large-Scale Comprehensive Image Dataset for Steganalysis* (2025) | Essential for extended evaluation | `P18_2025_REVEAL.pdf` | [PDF](https://pure.uva.nl/ws/files/273178780/1-s2.0-S2666281725001465-main.pdf) |
| P19 | *Cover-Source Mismatch in Steganalysis: Systematic Review* (2024) | Background | `P19_2024_Cover_Source_Mismatch.pdf` | [DOI](https://doi.org/10.1186/s13635-024-00171-6) |
| P20 | *State-of-the-Art Image and Video-Based Steganalysis Techniques: A Comprehensive Review, Challenges and Future Recommendations for Digital Forensic Experts* (2026) | Background | `P20_2026_Steganalysis_Review.pdf` | [Publisher](https://www.sciencedirect.com/science/article/pii/S1574013725001285) |

Use deterministic synthetic images for tests; use compatible BOSSbase and, if available, REVEAL images for external evaluation and throughput experiments. Consult [REVEAL repository](https://github.com/NetherlandsForensicInstitute/REVEAL) and [dataset record](https://doi.org/10.17026/PT/DITX0A). Check actual access, license, format, provenance and any transformations. Dataset downloads are not required for the foundation build. Ground truth is evaluation-only, not an input to blind image analysis. Do not convert existing stego JPEGs and assume their original statistical properties survive conversion.

## 7. NVIDIA technical references

These are documentation and technical articles, not scientific papers. Prefer the guide matching the installed CUDA version.

| ID | Resource | Use |
|---|---|---|
| T01 | [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/) | Execution model, runtime and synchronization |
| T02 | [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/) | Memory access, timing and optimization |
| T03 | [Optimizing Parallel Reduction in CUDA — Mark Harris](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf) | Reduction patterns (adapt historical examples to current hardware) |
| T04 | [Fast Histograms Using Shared Atomics on Maxwell](https://developer.nvidia.com/blog/gpu-pro-tip-fast-histograms-using-shared-atomics-maxwell/) | Global versus shared atomics and partial histograms |
| T05 | [Voting and Shuffling to Optimize Atomic Operations](https://developer.nvidia.com/blog/voting-and-shuffling-optimize-atomic-operations/) | Optional warp-level optimization |
| T06 | [Programming Systems with Multiple GPUs](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html) | Device selection, resource ownership and multi-GPU workers |
| T07 | [Nsight Compute](https://docs.nvidia.com/nsight-compute/) | Profiling and bottleneck analysis |

## 8. Implementation traceability

| Area / component | Primary references | Expected contribution |
|---|---|---|
| `FixtureService` | P02, P06 | Controlled synthetic test evaluation only |
| `Histogram256`, pair statistic | P01, P11, P12 | Exact intensity counts and documented pair diagnostic |
| `RsCounts`, `StatisticsInterpreter` | P02, P03 | Primary-source verified RS definitions and interpretation |
| `CpuSerialBackend` | P01–P03 | Correct reference, consistent raw count semantics |
| `CpuThreadedBackend` | P12, P16 | Optional thread-local aggregation |
| `CudaBackend` naive | P12, T01 | Direct global-memory baseline |
| `CudaBackend` optimized | P07, P12–P14, T02–T04 | Shared-memory aggregation, reduction and performance comparisons |
| `CudaWorkspace`, `DeviceRegistry` | T01, T02, T06 | RAII, explicit device ownership, timing |
| `BatchExecutor` | P15, P16, T06 | Independent image jobs, static multi-device scheduling |
| `BenchmarkRunner`, `ResultComparator` | P07, P13, P14, T07 | Fair timings, exact counts, measured results, profiling |
| Dataset evaluation | P17–P20 | Representative input selection and limitations |
| Optional DCT / JPEG analysis | P07–P10 | Future work only; no trained classifier |

## 9. Reading order and instructions for Codex

Start with P01, P02, P03, P12 and T01/T02. Read P07 and P13 when designing GPU experiments, then P14/T03 for reductions, T06 for the multi-GPU milestone, and P17/P18 for dataset evaluation. Do not postpone the CPU foundation because optional references are missing. Do not implement RS if its primary source is unavailable or ambiguous.

Maintain `docs/algorithm_traceability.md`: for each algorithm record ID, actual reference and version, page/section, mathematical definition, assumptions, input/output, boundary conditions, complexity, code path, tests, deviations and validation status. Use statuses `not read`, `reviewed`, `implemented`, `validated`; these are distinct. Maintain `docs/rs_method.md` separately for the exact RS method and hand-checked test vectors. If a source conflicts with the approved scope, report the discrepancy rather than silently expanding the project.

The lecturer's requirements and the approved project architecture take precedence over this index. No reference authorizes invented numerical results, a trained classifier, or an untested performance claim.
