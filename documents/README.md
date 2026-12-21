# Documenti di SteganoCUDA

Per eseguire il progetto apri la [guida rapida](../README.md#1-prima-prova).
Per leggere il codice in un unico file usa il [notebook con i sorgenti inclusi](../notebooks/SteganoCUDA_Standalone.ipynb).
Nella sezione 05 i gruppi A–D seguono il percorso dal backend ai kernel CUDA.

## Guide

| Obiettivo | Documento |
| --- | --- |
| Avviare una prova, ripeterla ed esportare i risultati | [Workflow Colab](guides/colab_workflow.md) |
| Seguire un pixel dalla griglia al thread | [Configurazione e suddivisione del lavoro](guides/execution_configuration.md) |
| Capire il metodo Regular/Singular | [Analisi RS](guides/rs_method.md) |
| Collegare requisiti, algoritmi, test e convalide storiche | [Tracciabilità](guides/algorithm_traceability.md) |
| Preparare esperimenti e grafici per il paper | [Protocollo sperimentale](guides/experiments.md) |
| Consultare le attività completate e quelle previste | [Milestone](guides/milestones.md) |

## Specifiche

La cartella [specifications](specifications/) contiene la
[proposta](specifications/SteganoCUDA_Preliminary_Project_Proposal.pdf),
la [specifica](specifications/SteganoCUDA_Project_Specification.pdf),
i [casi d'uso](specifications/SteganoCUDA_Use_Case_Definition.pdf) e il
[contesto di implementazione](specifications/SteganoCUDA_Implementation_Context.md).

## Riferimenti

In [references](references/) trovi le [slide](references/Lectures%20Slides/),
gli [esempi del corso](references/Lectures%20Code/) e gli
[articoli scientifici](references/Papers/README.md).
L'[inventario delle fonti](guides/source_inventory.md) associa a ogni riferimento
una sigla usata nelle guide. Questi materiali restano separati dai due notebook
di esecuzione.
