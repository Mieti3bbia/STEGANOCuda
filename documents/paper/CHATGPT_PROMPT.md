# Continue the SteganoCUDA paper in ChatGPT

Create a conversation in **Distributed & Parallel Programming**. Attach [SteganoCUDA.tex](SteganoCUDA.tex), the [traceability guide](../guides/algorithm_traceability.md) and the [experimental protocol](../guides/experiments.md). For numerical checks, attach the original diagnostic ZIPs or the corresponding CSVs and reports. The run IDs on the final page identify the archives. The standalone notebook contains the implementation if you need to trace a kernel.

Copy the text below into the conversation.

---

I am writing an English MSc paper for Parallel and Distributed Programming at the University of Camerino. Help me develop the attached **SteganoCUDA** LaTeX draft into an evidence-based paper. Preserve the editable LaTeX and keep the writing, code comments, tables, figure labels and captions in English.

The central question is **when does dynamic GPU tile scheduling help, and how does claim size constrain useful parallelism?** Connect this to the CPU scheduling experiment, the size at which CUDA overtakes serial CPU and the effect of optimizing kernels. Explain the algorithms before discussing performance. A reader should be able to follow a pixel and a four-pixel group from the image to the block, worker and final count.

## Implementation and measurements

- Compare serial CPU, threaded CPU, naive CUDA and optimized CUDA on identical 8-bit rasters. Explain the 256-bin histogram, adjacent even/odd pairs, pooling for chi-square and the horizontal Regular/Singular estimator. Distinguish algorithm correctness from detection accuracy. Use the local P01 and P02 references for the statistical methods.
- Explain private CPU counters, static and dynamic chunks, global GPU atomics, shared-memory aggregation and warp reduction. Compare one block per tile, contiguous ranges, cyclic assignment and dynamic claims of K tiles. Show why the histogram and RS have different work domains. Reconstruct the 132-tile example with nine successful claims and 71 idle blocks.
- Use medians and Q1–Q3. Report the scope of each timer. Single-image analysis includes transfers and returns a result in host memory. Batch timing also covers the pipeline. Separate kernel-only, profile, assignment and control launches from measured wall time.
- Use the paired serial median divided by the variant median for speedup over serial. To compare GPU variants, divide naive CUDA time directly by optimized CUDA time. For fixed-work CPU scaling, use the same threaded implementation, schedule and chunk size at one and p workers. Define S(p) = T(1)/T(p) and E(p) = S(p)/p. Logical threads per block, occupied SMs and parallel efficiency answer different questions. One T4 provides no measured multi-GPU scaling.
- For scheduling, compute min(contiguous median, cyclic median) / dynamic median within a matched 80-block group. Treat the one-block-per-tile grid separately. A value above one favors the queue. Explain dispersion, near ties, queue overhead and idle blocks. Mark causal explanations as hypotheses unless the measurements isolate them.

## Evidence to use

Use the **21 December M09 T4** session as the main study. Its 3,500 measured samples include the smoke replay. The 2,160 control samples are separate. Match rows by run ID, case ID and raster identity. Check `samples.csv`, `cases.csv`, `comparison.csv`, `break-even.csv`, `scheduling.csv`, `blocks.csv`, `controls.csv` and `report.json` where available. Use the separate M09 CPU run to discuss reproducibility.

Keep the **20 December M07B, M08A and M08B** sessions distinct. The source snapshots and runtimes differ. Both GPU scheduling runs show five wins against both static policies in 18 dynamic cases. The winning configurations changed. Discuss the reversal on the mixed raster with 64 × 16 tiles and K = 4. Give the 128–256 pixel crossover as a bracket for the tested square images. A single measured session cannot establish a universal cutoff.

Use only results supported by the attachments. Preserve IDs, units, timing scopes, exclusions, sample counts and uncertainty. If a file is missing, identify what remains unverified. Keep proposed experiments separate from observations. Exclude personal image uploads. No new benchmark evidence was collected by translating the notebooks.

## First response and deliverables

First audit the draft against the evidence. List discrepancies and give a section outline that puts scheduling at the center. Then revise the LaTeX, preserving compilability and traceable captions. Include a compact figure comparing the scheduling policies and a crossover plot for each distribution. If the underlying data are available, provide reproducible plotting code with explicit input columns. End with threats to validity and a short conclusion that answers the research question. Keep author information blank until I supply it. Do not invent references, p-values, hardware measurements or experiments.
