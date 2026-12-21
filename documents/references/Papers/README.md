# SteganoCUDA — Scientific Literature Index

**Destination:** `README.md` inside the existing papers directory (prefer its actual repository location).  
**Repository:** [Mieti3bbia/STEGANOCuda](https://github.com/Mieti3bbia/STEGANOCuda)  
**Project:** MSc Parallel and Distributed Programming, University of Camerino — Track 3, Image Processing and Manipulation (Parallelized).

## 1. Purpose and scope

This directory contains references supporting classical statistical image steganalysis, controlled synthetic test fixtures, and the experimental comparison of sequential CPU, CUDA and multi-GPU computation. The primary contribution is parallel algorithm design, GPU memory optimization, histogram contention, reductions and batch scalability.

**No AI/ML:** no learned classifiers, training, neural networks, pretrained models, inference services or AI-dependent preprocessing. Papers that discuss such methods are background references only; use their classical mathematical, computational or experimental contributions. Controlled test-image generation is exclusively for reproducible evaluation, not general-purpose concealed communication. A statistical indicator is not proof of hidden information.

This index preserves the previously proposed bibliography. The owner has downloaded the sources they could obtain; some publications are unavailable or paywalled. **The current remote repository tree could not be inspected when this revision was prepared.** Therefore the local availability of every entry remains unverified until Codex inspects the workspace. A filename or link below is a bibliographic locator, not evidence that a PDF exists locally. Do not download paid copies without authorization or bypass access restrictions. Most links are carried over from the previous bibliography; additional public routes are provided below where independently located.

## 2. Actual source inventory and directory organization

Use the existing repository layout as authoritative. The following tree is a suggested categorization only; do not rename, move or recreate source directories merely to match it. The IDs remain stable even when filenames differ. Search the entire workspace, including `papers/` or `references/papers/`, and inspect actual titles and document versions rather than relying on filenames. Detect duplicate copies and unreadable files, including PDFs without extractable text. Do not infer the contents of a source from its name.

During the first read-only review, return an inventory with one row per P/T identifier and one row per additional relevant local source. Use these independent fields:

| Field | Allowed values / meaning |
|---|---|
| Local status | present, missing, unreadable, not yet checked |
| Content access | full text inspected, abstract/metadata only, not inspected |
| Actual path | exact workspace-relative path, or `—` if absent |
| Version | publication, author manuscript, preprint, lecture or technical documentation |
| Role | core mathematical authority, technical support, related work, optional extension |
| Impact if missing | none, use verified alternative, defer specific feature, seek approval |

A public substitute is not automatically equivalent to the original paper; cite its own version and explain the relationship. Never mark a missing source as reviewed. Missing PDFs do not prevent repository setup, CPU-only infrastructure, image I/O, or independent algorithms with adequate documentation. Only a source-dependent method with insufficient verified definitions is blocked. Do not create the inventory file until the initial plan is approved; afterwards save it to `documents/guides/source_inventory.md` (or an agreed equivalent).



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

Keep the identifiers stable even if filenames change. `Core mathematical reference` identifies a source needed to establish a particular method, not a requirement to possess every listed version. `Recommended` supports implementation or analysis; `Optional` and `Background` do not expand the MVP. Only lack of sufficient verified mathematical definitions blocks the affected method.

## 3. Classical statistical steganalysis

| ID | Publication | Priority | Proposed local filename | Source |
|---|---|---|---|---|
| P01 | Westfeld & Pfitzmann, *Attacks on Steganographic Systems* (1999) | Core mathematical reference | `P01_1999_Attacks_on_Steganographic_Systems.pdf` | [PDF](https://users.ece.cmu.edu/~adrian/487-s06/westfeld-pfitzmann-ihw99.pdf) |
| P02 | Fridrich, Goljan & Du, *Reliable Detection of LSB Steganography in Color and Grayscale Images* (2001) | Core mathematical reference | `P02_2001_Reliable_LSB_Detection.pdf` | [PDF](https://ws.binghamton.edu/fridrich/Research/acmwrkshp_version.pdf) |
| P03 | Fridrich, Goljan & Du, *Detecting LSB Steganography in Color and Gray-Scale Images* (2001) | Supporting / alternative RS reference | `P03_2001_Detecting_LSB_Steganography.pdf` | [DOI](https://doi.org/10.1109/93.959097) |
| P04 | Dumitrescu, Wu & Wang, *Detection of LSB Steganography via Sample Pair Analysis* (2003) | Recommended | `P04_2003_Sample_Pair_Analysis.pdf` | [PDF](https://www.ece.mcmaster.ca/~sorina/papers/LSBfinalTSP.pdf) |
| P05 | *A Review of Image Steganalysis Techniques for Digital Forensics* (2018) | Background | `P05_2018_Steganalysis_Review.pdf` | [PDF](https://muhammetbaykara.com/wp-content/uploads/2018/10/ymhgece_stego.pdf) |

P01 provides the background for pairs-of-values and chi-square analysis. The project's current pair diagnostic is not automatically equivalent to the paper's complete test or a p-value. P02/P03 are primary sources to resolve RS group definitions, assumptions, estimators and invalid cases before implementation. P04 is an alternative, not a mandatory algorithm. P05 is for context.

## 4. GPU steganalysis and related image processing

| ID | Publication | Priority | Proposed local filename | Source |
|---|---|---|---|---|
| P06 | *Parallelization of Least Significant Bit Algorithm for Image Steganography in GPU using CUDA* (2017) | Recommended | `P06_2017_CUDA_LSB.pdf` | [PDF](https://www.ijecs.in/index.php/ijecs/article/view/2623/2425) |
| P07 | *Accelerating the DCTR Features Extraction for JPEG Steganalysis Based on CUDA* (2016) | Recommended HPC precedent | `P07_2016_CUDA_DCTR.pdf` | [Publisher](https://library.imaging.org/ei/articles/28/8/art00013) · [PDF](https://library.imaging.org/admin/apis/public/api/ist/website/downloadArticle/ei/28/8/art00013) |
| P08 | Holub & Fridrich, *Low Complexity Features for JPEG Steganalysis Using Undecimated DCT* (2015) | Optional | `P08_2015_DCTR_Features.pdf` | [PDF](https://ws.binghamton.edu/fridrich/Research/DCTR.pdf) |
| P09 | *Finding Incompatible Blocks for Reliable JPEG Steganalysis* (2024) | Optional | `P09_2024_Incompatible_JPEG_Blocks.pdf` | [arXiv](https://arxiv.org/abs/2402.13660) |
| P10 | *Advancing the JPEG Compatibility Attack: Theory, Performance, Robustness, and Practice* (2023) | Optional | `P10_2023_JPEG_Compatibility.pdf` | [PDF](https://ws.binghamton.edu/fridrich/Research/JCA_IHMMSec23.pdf) |

P07 is the closest GPU steganalysis precedent for memory access, feature extraction and aggregation. Read the computational techniques, not any learned detection pipeline. P06 is relevant only to controlled fixture evaluation. JPEG and DCT are optional; the core uses lossless 8-bit PGM images.

## 5. Parallel computing and optimization

| ID | Publication | Priority | Proposed local filename | Source |
|---|---|---|---|---|
| P11 | *Efficient Histogram Algorithms for NVIDIA CUDA Compatible Devices* (2007) | Recommended | `P11_2007_GPU_Histograms.pdf` | [PDF](https://users.cecs.anu.edu.au/~ramtin/papers/2007/ICSPCS_2007.pdf) |
| P12 | *Compiling Generalized Histograms for GPU* (SC20, 2020) | Recommended | `P12_2020_Generalized_GPU_Histograms.pdf` | [PDF](https://hjemmesider.diku.dk/~zgh600/Publications/gen-histo-sc20.pdf) |
| P13 | *Modeling Utilization to Identify Shared-Memory Atomic Bottlenecks* (2025) | Recommended | `P13_2025_Atomic_Bottlenecks.pdf` | [arXiv](https://arxiv.org/abs/2503.17893) |
| P14 | *Optimized Parallel Reduction for Regular and Irregular Segments on GPU* (2026) | Recommended | `P14_2026_Parallel_Reduction.pdf` | [DOI](https://doi.org/10.1002/cpe.70715) |
| P15 | *Fast Analysis of Molecular Dynamics Trajectories with Graphics Processing Units* (2011) | Recommended | `P15_2011_Multi_GPU_Histograms.pdf` | [Full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC3085256/) |
| P16 | *CADISHI: Fast Parallel Calculation of Particle-Pair Distance Histograms on CPUs and GPUs* (2019) | Recommended | `P16_2019_CADISHI.pdf` | [Publisher](https://www.sciencedirect.com/science/article/pii/S0010465518303667) · [Public preprint](https://arxiv.org/abs/1808.01478) |

P11/P12 motivate histogram designs and aggregation. P13 supports analysis of contention and the dependence on input distributions. P14 supports reduction design. P15/P16 concern other application domains: reuse only relevant parallel-computing patterns, not their domain algorithms or unsupported performance claims.

## 6. Datasets and experimental evaluation

| ID | Publication | Priority | Proposed local filename | Source |
|---|---|---|---|---|
| P17 | *Break Our Steganographic System: The Ins and Outs of Organizing BOSS* (2011) | Optional dataset reference | `P17_2011_BOSS.pdf` | [DOI](https://doi.org/10.1007/978-3-642-24178-9_5) |
| P18 | *REVEAL: A Large-Scale Comprehensive Image Dataset for Steganalysis* (2025) | Optional extended evaluation | `P18_2025_REVEAL.pdf` | [PDF](https://pure.uva.nl/ws/files/273178780/1-s2.0-S2666281725001465-main.pdf) |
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

## 8. Source-gap resolution and implementation traceability

| Missing or inaccessible source | Proposed response |
|---|---|
| P01 | Check available primary or authoritative full-text sources for the exact proposed pair statistic. The documented pair diagnostic may be implemented as such if mathematically specified; do not call it a validated reproduction of the published chi-square test without evidence. |
| P02 or P03 | Inspect the available RS paper(s). Either may suffice only if the exact method, assumptions and invalid cases can be established. If not, defer the affected RS estimator, retain verified independent functionality, and seek approval for a source-supported alternative. |
| P04–P06 | Do not block the core on optional sample-pair analysis, reviews or a domain-specific CUDA precedent. Keep test fixtures limited to the approved reproducible experiment scope. |
| P07–P10 | Related work / optional frequency-domain work; do not expand the baseline to JPEG/DCT. P07 has a publisher-hosted PDF route in the table above. |
| P11–P14 | Use available lecture examples, CUDA Programming Guide, Best Practices Guide, T03 and T04 for basic histogram, reduction and memory optimization design. Missing research papers reduce literature-review coverage, not implementation feasibility. Never attribute a technical approach to a paper that was not read. |
| P15–P16 | Use T06 and the inspected available scheduling literature; P16 has a public preprint route above. The baseline uses independent image jobs. |
| P17–P18 | Synthetic local workloads remain sufficient for correctness and initial scalability experiments. External datasets are extensions conditional on access and license. |
| P19–P20 | Background only; omit unsupported discussion or replace with actually inspected public literature. |

The alternatives above are proposed routes, not evidence that any particular paper is missing in this repository. Where the scientific report needs recent related work, use actual inspected recent publications and clearly separate technical documentation from peer-reviewed research. Do not represent an abstract-only source as a full-text mathematical authority.

### Paper-to-component mapping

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

Start with the available P01 and P02/P03 full texts and course materials; inspect P12 and T01/T02 for GPU design if accessible. Use P07/P13 where available for related work and GPU experiments, P14 or T03 for reductions, T06 for the multi-GPU milestone, and P17/P18 only for extended dataset evaluation. Do not postpone the CPU foundation because optional references are missing. Do not implement an RS estimator unless its exact definition is supported by a verified full-text source. The initial review must identify specific blockers and not mark the entire project blocked because some papers are paywalled.

Maintain `documents/guides/algorithm_traceability.md`: for each algorithm record ID, actual reference and version, page/section, mathematical definition, assumptions, input/output, boundary conditions, complexity, code path, tests, deviations and validation status. Use statuses `not read`, `reviewed`, `implemented`, `validated`; these are distinct. Maintain `documents/guides/rs_method.md` separately for the exact RS method and hand-checked test vectors. If a source conflicts with the approved scope, report the discrepancy rather than silently expanding the project.

The lecturer's requirements and the approved project architecture take precedence over this index. No reference authorizes invented numerical results, a trained classifier, or an untested performance claim.
