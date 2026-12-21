# Source inventory

Reviewed on 15 December 2026 against the local tree at
`702b05cec8fb6cee5301eb432316b89da40b7344` and the edited bibliography now
preserved in [documents/references/Papers/README.md](../references/Papers/README.md).
This inventory supersedes the reading list's earlier availability assumptions.
Paths now point to the reorganized documents directory. Use a full checkout to
follow local links. The Colab build only needs the engineering files.

Of 20 indexed scientific articles, 17 are local. All 28 local PDFs (546 pages
including project and teaching materials) yielded text. The 32 original files
in `documents/specifications/` and `documents/references/` had distinct SHA-256 digests. No additional
unindexed publication or unreadable local PDF was found.

**Full** means the full text was inspected. **Selected** means the title,
metadata, abstract and relevant passages were checked, with deeper review
still needed before relying on specific results. **Abstract** and **index**
indicate narrower access. A source review establishes neither implementation
nor validation. No redistribution rights are inferred from local possession.

## Project and teaching materials

The lecturer is Umair Ahmed, University of Camerino, A.Y. 2025/2026.
The slide packs were inspected and both notebook sources were read without
running their examples. The course assignment requires sequential and parallel
code, multi-GPU support even with limited hardware, a presentation and a report
of at most ten pages covering configurations and recent related work. The
project-specific design remains a proposal.

| Repository path | Content and review |
| --- | --- |
| [`documents/specifications/SteganoCUDA_Implementation_Context.md`](../specifications/SteganoCUDA_Implementation_Context.md) | Proposed architecture, layer boundaries, numerical contracts and acceptance tests. Reviewed. |
| [`documents/specifications/SteganoCUDA_Preliminary_Project_Proposal.pdf`](../specifications/SteganoCUDA_Preliminary_Project_Proposal.pdf) | Preliminary proposal, 3 pages. Scope, research questions and lecturer discussion points. Reviewed. |
| [`documents/specifications/SteganoCUDA_Project_Specification.pdf`](../specifications/SteganoCUDA_Project_Specification.pdf) | Project specification, 15 December 2026, 11 pages. FR01–FR12 and experiments E1–E6. Reviewed. |
| [`documents/specifications/SteganoCUDA_Use_Case_Definition.pdf`](../specifications/SteganoCUDA_Use_Case_Definition.pdf) | Preliminary use cases, 4 pages. UC-01–UC-05 and failure conditions. Reviewed. |
| [`documents/references/Lectures Slides/Lecture 1.pdf`](../references/Lectures%20Slides/Lecture%201.pdf) | Lecture 1, 37 slides. Parallel and distributed computing, host and device model. |
| [`documents/references/Lectures Slides/Lecture 2.pdf`](../references/Lectures%20Slides/Lecture%202.pdf) | Lecture 2, 27 slides. Hardware hierarchy and thread organization. |
| [`documents/references/Lectures Slides/Lecture 3 - 4.pdf`](../references/Lectures%20Slides/Lecture%203%20-%204.pdf) | Lectures 3–4, 44 slides. CUDA lifecycle and Colab. |
| [`documents/references/Lectures Slides/Lecture 5.pdf`](../references/Lectures%20Slides/Lecture%205.pdf) | Lecture 5, 34 slides. CPU threads, races, joins and device discovery. |
| [`documents/references/Lectures Slides/Lecture 6 - 7.pdf`](../references/Lectures%20Slides/Lecture%206%20-%207.pdf) | Lectures 6–7, 43 slides. Memory hierarchy, barriers, timing and block-size sweeps. |
| [`documents/references/Lectures Slides/Lecture 8 - 9.pdf`](../references/Lectures%20Slides/Lecture%208%20-%209.pdf) | Lectures 8–9, 38 slides. 2D indexing, tiles and shared memory pressure. |
| [`documents/references/Lectures Slides/Lecture 10-11.pdf`](../references/Lectures%20Slides/Lecture%2010-11.pdf) | Lectures 10–11, 37 slides. Image processing on slides 31–36 and the assignment on slide 37. |
| [`documents/references/Lectures Code/Lecture_4_5_6_7.ipynb`](../references/Lectures%20Code/Lecture_4_5_6_7.ipynb) | 44 cells. Memory, synchronization, timing, block sizes and an intentional race example. |
| [`documents/references/Lectures Code/Lecture_8_9_10_11.ipynb`](../references/Lectures%20Code/Lecture_8_9_10_11.ipynb) | 22 cells. Matrix addition, naive and tiled multiplication, block geometry and timing. |

## Scientific papers

| ID | Work and version | Local path | Review | Use or gap |
| --- | --- | --- | --- | --- |
| P01 | Westfeld & Pfitzmann, *Attacks on Steganographic Systems*. IH 1999, proceedings 2000, local 16-page copy. | [`documents/references/Papers/1 - classical_steganalysis/01-Attacks_on_Steganographic_Systems.pdf`](../references/Papers/1%20-%20classical_steganalysis/01-Attacks_on_Steganographic_Systems.pdf) | Full | Pair-of-values background, §4.1. |
| P02 | Fridrich, Goljan & Du, *Reliable Detection of LSB Steganography in Color and Grayscale Images*. ACM workshop 2001, 4-page manuscript. | [`documents/references/Papers/1 - classical_steganalysis/02-Reliable_Detection_of_LSB Steganography_in_Color.pdf`](../references/Papers/1%20-%20classical_steganalysis/02-Reliable_Detection_of_LSB%20Steganography_in_Color.pdf) | Full | Primary RS source, §§2–3.1. |
| P03 | Fridrich, Goljan & Du, *Detecting LSB Steganography in Color and Gray-Scale Images*. IEEE MultiMedia 8(4), 2001, pp. 22–28. | Missing | [Full, external](https://staff.emu.edu.tr/alexanderchefranov/Documents/CMSE492/Fridrich%20Steganalysis%202001.pdf) | RS cross-check. Gap resolved with this version and P02. |
| P04 | Dumitrescu, Wu & Wang, *Detection of LSB Steganography via Sample Pair Analysis*. IEEE 2003, local copy marked draft. | [`documents/references/Papers/1 - classical_steganalysis/04-Detection_of_LSB Steganography_via_Sample.pdf`](../references/Papers/1%20-%20classical_steganalysis/04-Detection_of_LSB%20Steganography_via_Sample.pdf) | Selected | Optional alternative requiring a separate decision. |
| P05 | Karampidis, Kavallieratou & Papadourakis, *A review of image steganalysis techniques for digital forensics*. JISA 40, 2018. | [`documents/references/Papers/1 - classical_steganalysis/05-A_Review_of_Image_Steganalysis_Techniques_for_Digital_Forensics.pdf`](../references/Papers/1%20-%20classical_steganalysis/05-A_Review_of_Image_Steganalysis_Techniques_for_Digital_Forensics.pdf) | Selected | Historical context. |
| P06 | Sabareesh K & Divya M, *Parallelization of Least Significant Bit Algorithm for Image Steganography in GPU using CUDA*. IJECS 6(11), 2017. | [`documents/references/Papers/2 - gpu_steganalysis/01-Parallelization_of_Least_Significant_Bit_Algorithm_for_Image_Steganography.pdf`](../references/Papers/2%20-%20gpu_steganalysis/01-Parallelization_of_Least_Significant_Bit_Algorithm_for_Image_Steganography.pdf) | Selected | Parallel processing precedent for controlled experiments only. |
| P07 | Xia, Guan, Zhao & Deng, *Accelerating the DCTR Features Extraction for JPEG Steganalysis Based on CUDA*. Electronic Imaging 2016, MWSF-077. | [`documents/references/Papers/2 - gpu_steganalysis/02-Accelerating_the_DCTR_Features_Extraction.pdf`](../references/Papers/2%20-%20gpu_steganalysis/02-Accelerating_the_DCTR_Features_Extraction.pdf) | Selected | GPU aggregation and memory access. |
| P08 | Holub & Fridrich, *Low Complexity Features for JPEG Steganalysis Using Undecimated DCT*. 2015 manuscript. | [`documents/references/Papers/2 - gpu_steganalysis/03-Low_Complexity_Features_for_JPEG_Steganalysis.pdf`](../references/Papers/2%20-%20gpu_steganalysis/03-Low_Complexity_Features_for_JPEG_Steganalysis.pdf) | Selected | Optional numerical descriptors. |
| P09 | Levecque, Butora & Bas, *Finding Incompatible Blocks for Reliable JPEG Steganalysis*. arXiv:2402.13660v2, 2024. | [`documents/references/Papers/2 - gpu_steganalysis/04-Finding_Incompatible_Blocks_for_Reliable_JPEG_Steganalysis.pdf`](../references/Papers/2%20-%20gpu_steganalysis/04-Finding_Incompatible_Blocks_for_Reliable_JPEG_Steganalysis.pdf) | Selected | Optional JPEG background. |
| P10 | Dworetzky, Kaziakhmedov & Fridrich, *Advancing the JPEG Compatibility Attack: Theory, Performance, Robustness, and Practice*. IH&MMSec 2023. | [`documents/references/Papers/2 - gpu_steganalysis/05-Advancing_the_JPEG_Compatibility_Attack_theory_and_Performance.pdf`](../references/Papers/2%20-%20gpu_steganalysis/05-Advancing_the_JPEG_Compatibility_Attack_theory_and_Performance.pdf) | Selected | Optional JPEG background. |
| P11 | Shams & Kennedy, *Efficient Histogram Algorithms for NVIDIA CUDA Compatible Devices*. 2007, 5-page paper. | [`documents/references/Papers/3 - parallel_computing/01-Efficient_Histogram_Algorithms_for_NVIDIA_CUDA_Compatible_Devices.pdf`](../references/Papers/3%20-%20parallel_computing/01-Efficient_Histogram_Algorithms_for_NVIDIA_CUDA_Compatible_Devices.pdf) | Selected | Histogram designs and collision cases. |
| P12 | Henriksen, Hellfritzsch, Sadayappan & Oancea, *Compiling Generalized Histograms for GPU*. SC20, 2020. | Missing | [Selected, external](https://hjemmesider.diku.dk/~zgh600/Publications/gen-histo-sc20.pdf) | Public manuscript available. P11 and T04 also cover histogram strategies. |
| P13 | Dong & Pai, *Modeling Utilization to Identify Shared-memory Atomic Bottlenecks*. arXiv:2503.17893v1, 2025 preprint. | [`documents/references/Papers/3 - parallel_computing/03-Modeling_Utilization_to_Identify_Shared_memory.pdf`](../references/Papers/3%20-%20parallel_computing/03-Modeling_Utilization_to_Identify_Shared_memory.pdf) | Selected | Contention and input distributions. |
| P14 | Cordeiro & Zola, *Optimized Parallel Reduction for Regular and Irregular Segments on GPU*. Concurrency and Computation 38, e70715, 2026. | [`documents/references/Papers/3 - parallel_computing/04-Optimized_Parallel_Reduction_for_Regular_and_Irregular_Segments_on_GPU.pdf`](../references/Papers/3%20-%20parallel_computing/04-Optimized_Parallel_Reduction_for_Regular_and_Irregular_Segments_on_GPU.pdf) | Selected | Reduction strategies and tuning. |
| P15 | Levine, Stone & Kohlmeyer, *Fast Analysis of Molecular Dynamics Trajectories with Graphics Processing Units—Radial Distribution Function Histogramming*. 2011 NIH author manuscript. | [`documents/references/Papers/3 - parallel_computing/05-Fast_Analysis_of_Molecular_Dynamics_Trajectories_with_GPU.pdf`](../references/Papers/3%20-%20parallel_computing/05-Fast_Analysis_of_Molecular_Dynamics_Trajectories_with_GPU.pdf) | Selected | Worker lifetime and load balancing in another domain. |
| P16 | Reuter & Köfinger, *CADISHI: Fast parallel calculation of particle-pair distance histograms on CPUs and GPUs*. Computer Physics Communications 236, 2019, journal article. | [`documents/references/Papers/3 - parallel_computing/06-CADISHI_Fast_Parallel_Calculation_of_Particle_Pair_Distance_Histograms_on_CPUs_and_GPUs.pdf`](../references/Papers/3%20-%20parallel_computing/06-CADISHI_Fast_Parallel_Calculation_of_Particle_Pair_Distance_Histograms_on_CPUs_and_GPUs.pdf) | Selected | Parallel aggregation and independent jobs in another domain. |
| P17 | Bas, Filler & Pevný, *Break Our Steganographic System: The Ins and Outs of Organizing BOSS*. IH 2011, pp. 59–70. | Missing | [Publisher abstract only](https://link.springer.com/chapter/10.1007/978-3-642-24178-9_5) | Full text restricted at publisher. Optional dataset context. Use synthetic inputs first. |
| P18 | Kombrink et al., *REVEAL: A large-scale comprehensive image dataset for steganalysis*. FSI Digital Investigation, 2025, UvA final published version. | [`documents/references/Papers/4 - experimental_evaluation/02-A_Large-Scale_Comprehensive_Image_Dataset_for_Steganalysis.pdf`](../references/Papers/4%20-%20experimental_evaluation/02-A_Large-Scale_Comprehensive_Image_Dataset_for_Steganalysis.pdf) | Selected | Extended evaluation subject to separate dataset access. |
| P19 | Mallet, Beneš & Cogranne, *Cover-source mismatch in steganalysis: systematic review*. EURASIP Journal on Information Security, 2024:26. | [`documents/references/Papers/4 - experimental_evaluation/04-Cover_Source_Mismatch_in_Steganalysis_Systematic_Review.pdf`](../references/Papers/4%20-%20experimental_evaluation/04-Cover_Source_Mismatch_in_Steganalysis_Systematic_Review.pdf) | Selected | Source variation and limitations. |
| P20 | Mittal, Kaur & Dalal, *State-of-the-art image and video-based steganalysis techniques*. Computer Science Review 59, 2026, online 2025. | [`documents/references/Papers/4 - experimental_evaluation/05-State_of_the_Art_Image_and_Video_Based_Steganalysis_Techniques.pdf`](../references/Papers/4%20-%20experimental_evaluation/05-State_of_the_Art_Image_and_Video_Based_Steganalysis_Techniques.pdf) | Selected | Review background. Learned methods excluded. |

## Technical material

The local URL list is [`documents/references/Papers/5 - ADDITIONAL NVIDIA technical references/URLS_(no pdf).txt`](../references/Papers/5%20-%20ADDITIONAL%20NVIDIA%20technical%20references/URLS_%28no%20pdf%29.txt). A numbered line in this file is a locator
only. T03 is the only locally held NVIDIA document. Match the online manuals
to the installed toolkit before GPU work. These are engineering references,
separate from the research literature.

| ID | NVIDIA resource | Local file or line | Access and use |
| --- | --- | --- | --- |
| T01 | [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/) | URL list, line ID 01 | Overview inspected. Execution model and synchronization. |
| T02 | [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/) | URL list, line ID 02 | Selected guidance inspected. Memory and timing. |
| T03 | Harris, *Optimizing Parallel Reduction in CUDA*, 38-slide NVIDIA deck (PDF metadata 2010) | [`documents/references/Papers/5 - ADDITIONAL NVIDIA technical references/03-Optimizing_Parallel_Reduction_in_CUDA.pdf`](../references/Papers/5%20-%20ADDITIONAL%20NVIDIA%20technical%20references/03-Optimizing_Parallel_Reduction_in_CUDA.pdf) | Full. Historical reduction examples. Recheck warp assumptions on the target architecture. |
| T04 | [Sakharnykh, Fast Histograms Using Shared Atomics on Maxwell](https://developer.nvidia.com/blog/gpu-pro-tip-fast-histograms-using-shared-atomics-maxwell/), 2015 | URL list, line ID 04 | Selected sections. Two-stage histograms and hardware dependence. |
| T05 | [Westphal, Voting and Shuffling to Optimize Atomic Operations](https://developer.nvidia.com/blog/voting-and-shuffling-optimize-atomic-operations/), 2015 | URL list, line ID 05 | Selected sections. Optional warp-level tuning. |
| T06 | [Programming Systems with Multiple GPUs](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html) | URL list, line ID 06 | Selected sections. Device selection and per-thread resource ownership. |
| T07 | [Nsight Compute documentation](https://docs.nvidia.com/nsight-compute/) | URL list, line ID 07 | Index and [Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) occupancy section inspected. The [M05 Colab run](algorithm_traceability.md#m05-colab-validation) recorded active warp percentages on a Tesla T4. |

For the [configuration design](execution_configuration.md) the engineering
review also covered T01 on [launch coordinates](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html)
and [warps](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html),
T02 §10.1.2 on [copy and compute overlap](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#asynchronous-and-overlapping-transfers-with-computation),
and the CUDA Runtime API entries for [device properties](https://docs.nvidia.com/cuda/cuda-runtime-api/structcudaDeviceProp.html),
[kernel attributes](https://docs.nvidia.com/cuda/cuda-runtime-api/structcudaFuncAttributes.html),
[occupancy](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__OCCUPANCY.html)
and [free memory](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY.html).
These sources describe API semantics. Device and kernel limits must still
be queried on the execution host.

The M04 implementation review also checked the runtime calls for
[kernel attributes](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EXECUTION.html)
and [device management](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__DEVICE.html).
The optional memory check uses the [Compute Sanitizer command reference](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)
for memcheck and the error exit code. The M04 evidence covers
[offline compilation](algorithm_traceability.md#m04-local-validation)
and [execution on a Tesla T4](algorithm_traceability.md#m04-colab-validation).

For [M05](algorithm_traceability.md#m05-optimized-cuda) the implementation
review revisited P11, P13, P14 and T03 and checked the [warp mask rules](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#warp-vote-functions),
[shared memory opt-in](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EXECUTION.html),
[CUDA events](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html),
[asynchronous transfers](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#asynchronous-and-overlapping-transfers-with-computation)
and [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html).
Historical hardware limits and reported speedups are specific to those publications.

## Other cited material and gaps

| Source | Access | Decision |
| --- | --- | --- |
| [He et al., GPU polar coding architecture](https://link.springer.com/article/10.1186/s13635-026-00249-3), 2026, specification reference 9 | External metadata and abstract only | Optional related work outside the baseline |
| [Netpbm PGM format](https://netpbm.sourceforge.net/doc/pgm.html) and [comment rules](https://netpbm.sourceforge.net/doc/pbm.html) | External format descriptions inspected | M01 supports a single P5 image with maxval 255 |
| NIST Digital Library of Mathematical Functions, [§8.4](https://dlmf.nist.gov/8.4) and [§8.8](https://dlmf.nist.gov/8.8) | Selected equations 8.4.5, 8.4.6 and 8.8.2 inspected | M02 chi-square upper tail for integer degrees of freedom |
| C++ draft [predefined engines](https://eel.is/c%2B%2Bdraft/rand.predef) and [Mersenne Twister](https://eel.is/c%2B%2Bdraft/rand.eng.mers) | Selected definitions inspected | M03 deterministic generator parameters, seeding and reference output |
| [RFC 9923](https://www.rfc-editor.org/rfc/rfc9923.html) | Sections 2 and 5 inspected | M03 FNV-1a 64-bit fingerprints for accidental mixups |
| [BOSSbase 1.01](https://dde.binghamton.edu/download/) | No local dataset, access and terms unverified | Optional evaluation |
| [REVEAL](https://doi.org/10.17026/PT/DITX0A) | Paper available, dataset absent and terms unverified | Optional evaluation |
| [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) | No local dataset, access and terms unverified | Optional throughput workloads |

For M02 the local P01 §4.1 and P02 §§2–3.1 were checked again against the
working tree based on `080724791a2fc42912910b2c51dca2faf7991597`. P03 page
25 confirms the polynomial and root rule in P02. The [RS specification](rs_method.md)
records the model, limitations and hand calculations. No missing paper
blocks the selected M02 methods. P04 remains outside the baseline.

For M03 the local use cases on page 2 and the project specification on
pages 3 and 8 supply the trial requirements and fidelity formulas. P06
PDF page 2 provides background on parallel image processing. The
[trial definition](algorithm_traceability.md#m03-controlled-experiments)
records which sequence and file format decisions belong to this project.
