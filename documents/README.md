# SteganoCUDA documents

Start with the [quick start](../README.md#1-quick-start). To read the implementation in a single file, open the [standalone notebook](../notebooks/SteganoCUDA_Standalone.ipynb). Groups A–D in section 05 follow the CUDA backend through to the kernels.

## Guides

| Goal | Document |
| --- | --- |
| Start, repeat and export a run | [Colab workflow](guides/colab_workflow.md) |
| Trace a pixel from the grid to a thread | [Execution configuration and work partitioning](guides/execution_configuration.md) |
| Understand the Regular/Singular method | [RS analysis](guides/rs_method.md) |
| Connect requirements, algorithms, tests and past validations | [Algorithm traceability](guides/algorithm_traceability.md) |
| Prepare experiments and plots for the paper | [Experimental protocol](guides/experiments.md) |
| Review completed and planned activities | [Milestones](guides/milestones.md) |

## Paper

The [LaTeX draft](paper/SteganoCUDA.tex) summarizes earlier runs. The [writing prompt](paper/CHATGPT_PROMPT.md) gives the research context for continuing the paper in ChatGPT.

## Specifications

The [specifications](specifications/) directory contains the
[proposal](specifications/SteganoCUDA_Preliminary_Project_Proposal.pdf),
[specification](specifications/SteganoCUDA_Project_Specification.pdf),
[use cases](specifications/SteganoCUDA_Use_Case_Definition.pdf) and
[implementation context](specifications/SteganoCUDA_Implementation_Context.md).

## References

The [references](references/) directory contains [lecture slides](references/Lectures%20Slides/),
[course examples](references/Lectures%20Code/) and [research papers](references/Papers/README.md).
The [source inventory](guides/source_inventory.md) maps each source to its identifier in the guides. These materials remain separate from the two runnable notebooks.
