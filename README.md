# SteganoCUDA

SteganoCUDA analizza immagini in scala di grigi e confronta le prestazioni
di CPU seriale, CPU multithread e CUDA. Cerca regolarità statistiche compatibili con la
sostituzione del bit meno significativo dei pixel (LSB). **Un singolo
indicatore non dimostra la presenza di un messaggio nascosto.**

Progetto di *Parallel and Distributed Programming*, MSc in Computer Science,
Università di Camerino · Track 3, Image Processing and Manipulation.

[Prima prova](#1-prima-prova) · [Architettura UML](#2-architettura-uml) ·
[CPU multithread](#cpu-multithread-m08a) · [Blocchi e thread](#3-dove-si-divide-il-lavoro) · [CUDA](#4-configurare-cuda) ·
[Batch e multi-GPU](#elaborare-una-raccolta-con-batch) · [Altri comandi](#5-altri-comandi) · [Prestazioni](#6-speedup-ed-efficienza) ·
[Confronto CPU e GPU](#confronto-cpu-e-gpu-m07b) · [Scheduling GPU](#scheduling-gpu-m08b) · [Roadmap](#roadmap-e-riferimenti)

## 1. Prima prova

### Su Google Colab

Scegli **uno** dei due notebook. Entrambi compilano il progetto ed eseguono
gli stessi test e benchmark.

| Notebook | Da dove viene il codice |
| --- | --- |
| [Con sorgenti inclusi](notebooks/SteganoCUDA_Standalone.ipynb) | Tutto il codice è leggibile nella sezione 05. Puoi usarlo senza accesso al repository e senza caricare altri file. |
| [Da GitHub](notebooks/SteganoCUDA_Colab.ipynb) | Scarica `main`. Per riprodurre una revisione pubblicata imposta `COMMIT_SHA` con i 40 caratteri del commit. |

In Colab scegli un runtime con una GPU e imposta `MODE = "cuda"` per le prove
complete su una scheda, oppure `MODE = "cpu"` per quelle CPU. Esegui le celle
in ordine. Per leggere il codice usato nella prova scegli `MOSTRA = "naive"`
o `MOSTRA = "ottimizzato"` in **06a**.

- **10** esegue i test. Cerca eventuali `Skipped` nei controlli CUDA.
- **11a** accetta una matrice sintetica oppure un PGM. Con `MATRIX_BACKEND = "cpu-threaded"` scegli i worker in `CPU_OPTIONS`. Per CUDA scegli la geometria in `LAUNCH`.
- **11d** verifica una raccolta su CPU e sulle GPU effettivamente disponibili.
- **12** ripete il benchmark breve con `--replay`, misura 16 configurazioni CPU e genera grafici, JSON e CSV. `EXTRA_CONFIG` aggiunge una configurazione a scelta.
- **12b** confronta i quattro backend da 32² a 8192² pixel. Per il confronto completo scegli una GPU e `MODE = "cuda"` nella sezione 01.
- **12c** misura lo [scheduling delle tile](#scheduling-gpu-m08b) su una GPU. Per concentrarti su M08B puoi lasciare `RUN_COMPARISON = False` in 12b.
- **13** verifica lo ZIP e avvia il download. Se il browser lo blocca, apri **File** e scarica lo ZIP dal percorso indicato. Con `DOWNLOAD = False` il file resta nel runtime.

**Come riconoscere una prova riuscita.** In `export.json` cerca `complete: true` e
`integration_validation: passed`. Controlla `integration.tests` e
`integration.campaigns` per vedere cosa hai effettivamente misurato.
Con una T4 è previsto che `cuda.multi_gpu` venga saltato. Per verificare
il file scaricato usa `python scripts/evidence.py percorso.zip` dalla stessa
versione del progetto. [Come ripetere una prova da zero](documents/guides/colab_workflow.md#validate-m09-on-colab).

La [guida Colab](documents/guides/colab_workflow.md) spiega come ripetere una prova e
conservare i risultati. Dopo una modifica ai sorgenti, `python scripts/make_standalone.py --package`
rigenera il notebook autonomo e crea `build/SteganoCUDA-Consegna.zip` con i soli due notebook.

### In locale con la CPU

Servono CMake e CTest 3.24 o successivi, un compilatore C++17 e uno
strumento di build come Ninja. Dalla radice del repository esegui

```sh
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release -DSTEGANO_ENABLE_CUDA=OFF
cmake --build build/cpu --config Release --parallel
ctest --test-dir build/cpu -C Release --output-on-failure --no-tests=error
./build/cpu/steganocuda analyze --input tests/fixtures/analysis.pgm
```

In PowerShell usa `.\build\cpu\steganocuda.exe` con Ninja oppure
`.\build\cpu\Release\steganocuda.exe` con Visual Studio. Per il comando
`benchmark` serve Python 3.9 o successivo, rilevato da CMake. Con Python
la suite CPU comprende 26 test. Senza Python restano disponibili 21 test.

### Come leggere il primo risultato

`analysis.pgm` è un'immagine di prova di 5 × 6 pixel. La CPU esegue gli stessi
calcoli statistici finali anche quando si sceglie un backend CUDA.

| Risultato atteso | Come leggerlo |
| --- | --- |
| `0=12 1=3 254=3 255=12` | L'istogramma conta i 30 pixel. Il testo mostra solo le intensità presenti. |
| `Q=10.8` | Il programma confronta le frequenze delle coppie di valori adiacenti, qui (0, 1) e (254, 255). |
| `Chi-square=5.4`, `df=1`, `p≈0.02014` | Probabilità di coda superiore secondo il modello del [test chi-quadro](documents/guides/algorithm_traceability.md#chi-square-statistic-and-upper-tail). |
| `RS estimate≈0.38197` bit/pixel | L'[analisi Regular/Singular](documents/guides/rs_method.md) usa un gruppo di quattro pixel per riga. I sei pixel residui contribuiscono solo all'istogramma. |

Ripeti il comando con `tests/fixtures/tiny.pgm`. Le righe di tre pixel
non contengono gruppi RS completi. Il programma segnala `insufficient_groups`.
Anche il chi-quadro ha dati insufficienti. Nel JSON i valori mancanti sono
`null`. Una misura inconcludente è un esito valido dell'analisi.

## 2. Architettura UML

### Quali classi collaborano?

Parti da [`run()`](src/cli/main.cpp). Per `analyze`, `generate` e `verify` la CLI
legge le [opzioni](src/cli/options.cpp), crea il backend con
[`make_backend()`](src/compute/backend_factory.cpp) e carica i pixel.
Poi chiama uno dei due servizi applicativi. Entrambi usano la stessa
interfaccia di calcolo.

```mermaid
classDiagram
    direction TB
    class AnalysisService {
        +analyze() AnalysisResult
    }
    class FixtureService {
        +generate() GeneratedFixture
        +verify() FidelityResult
    }
    class BenchmarkRunner {
        +run()
    }
    class IComputeBackend {
        <<interface>>
        +analyze_raw() RawAnalysis
        +generate_fixture() Image
        +verify_fixture() RawFidelity
    }
    class StatisticsInterpreter {
        +interpret() AnalysisResult
        +interpret_fidelity() FidelityResult
    }
    AnalysisService ..> BenchmarkRunner
    FixtureService ..> BenchmarkRunner
    AnalysisService ..> StatisticsInterpreter
    FixtureService ..> StatisticsInterpreter
    BenchmarkRunner ..> IComputeBackend
    IComputeBackend <|.. CpuSerialBackend
    IComputeBackend <|.. CpuThreadedBackend
    IComputeBackend <|.. CudaBackend
```

Le frecce tratteggiate indicano dipendenze. Il triangolo punta all'interfaccia
implementata dalle tre classi concrete. Entrambe le varianti CUDA usano `CudaBackend`.

| `--backend` | Dove avviene il calcolo | Strategia |
| --- | --- | --- |
| `cpu` o `cpu-serial` | [CpuSerialBackend](src/compute/cpu/cpu_serial_backend.cpp) | Scorre i pixel e i gruppi RS in sequenza. È il riferimento e la scelta predefinita. |
| `cpu-threaded` | [CpuThreadedBackend](src/compute/cpu/cpu_threaded_backend.cpp) | Divide il lavoro fra thread CPU e somma i conteggi locali alla fine. Nei batch distribuisce immagini intere. |
| `cuda-naive` | [Kernel di base](src/compute/cuda/kernels/naive.cuh) | Lavora sull'immagine intera e aggiorna direttamente i contatori globali con operazioni atomiche. |
| `cuda-optimized` | [Kernel ottimizzati](src/compute/cuda/kernels/optimized.cuh) | Può aggregare conteggi locali, ridurre i risultati, elaborare fasce e riutilizzare i buffer. |

### Cosa succede durante `analyze`?

Il diagramma parte dalla chiamata della CLI a
[`AnalysisService::analyze()`](src/application/analysis_service.cpp) e segue
**una singola esecuzione senza misure ripetute**. Il servizio passa al
[`BenchmarkRunner`](src/application/benchmark_runner.hpp) due funzioni,
una per calcolare i conteggi e una per interpretarli.

```mermaid
sequenceDiagram
    participant A as AnalysisService
    participant R as BenchmarkRunner
    participant B as Backend
    participant CPU as CPU seriale
    participant S as Interprete
    A->>R: run()
    R->>B: analyze_raw()
    B-->>R: Istogramma e RS
    opt CPU multithread o CUDA
        R->>CPU: analyze_raw() sulla stessa immagine
        CPU-->>R: Conteggi di riferimento
        R->>R: require_agreement
    end
    R->>S: interpret(conteggi)
    S-->>R: AnalysisResult
    R-->>A: AnalysisResult
```

Il [confronto](src/statistics/result_comparator.cpp) richiede conteggi interi
identici. Se fallisce, il comando si interrompe prima di scrivere i risultati.
[`StatisticsInterpreter`](src/statistics/statistics_interpreter.cpp) calcola Q,
chi-quadro e stima RS. La CLI affida a `ReportWriter` il
[risultato scientifico](src/io/report_writer.cpp) e, se richiesto, il
[report di esecuzione](src/io/execution_report.cpp).

## 3. Dove si divide il lavoro?

### CPU multithread (M08A)

Prova con 2 thread, 30 pixel e un *chunk* (porzione di lavoro) da 4 elementi.

```sh
./build/cpu/steganocuda analyze --input tests/fixtures/analysis.pgm --backend cpu-threaded --cpu-threads 2 --schedule static --chunk-size 4 --execution-output build/static.json
```

Lo [scheduler](src/execution/cpu_schedule.cpp) divide ogni fase in chunk.
Nel file `build/static.json`, leggi `effective.stages` per vedere il lavoro
assegnato a ciascun thread nell'ultima ripetizione.

| Fase | Unità | Thread 0 | Thread 1 |
| --- | --- | --- | --- |
| Istogramma | 30 pixel | 16 pixel | 14 pixel |
| RS | 6 gruppi di 4 pixel | 4 gruppi | 2 gruppi |

Con `static` ciascun thread conosce i suoi chunk prima di iniziare. Ripeti
con `--schedule dynamic` e un nuovo file di uscita. Ora chi termina un chunk
prende il prossimo disponibile. L'ordine può cambiare, i conteggi devono
restare identici. I sei pixel a fine riga esclusi da RS restano nell'istogramma.

Per un [batch](src/application/batch_executor.cpp), `--chunk-size 2` assegna
due **immagini** per volta. Ogni thread ne elabora una alla volta in serie.
`--batch-size` limita il numero di immagini in memoria contemporaneamente.
Usa `workers[].claimed_ids` per ricostruire chi ha elaborato ogni immagine.

### GPU

Parti da [`CudaBackend::analyze_raw()`](src/compute/cuda/cuda_backend.cu).
La CPU interroga la scheda, [legge i limiti del kernel](src/compute/cuda/launch_plan.cuh)
e [calcola griglia e blocchi](src/execution/launch.cpp). Sulla GPU il
[percorso degli indici](include/stegano/execution/traversal.hpp) stabilisce
quale elemento visita ciascun thread.

| Percorso | Dove parte il lancio sulla CPU | Cosa confrontare nel kernel GPU |
| --- | --- | --- |
| Naive | [`naive_pipeline.cuh`](src/compute/cuda/naive_pipeline.cuh) | [`cursor` e `histogram`](src/compute/cuda/kernels/naive.cuh) aggiornano i contatori globali per ogni pixel. |
| Ottimizzato | [`Chunk::dispatch`](src/compute/cuda/optimized_pipeline.cuh) | [`shared_histogram` e `reduce`](src/compute/cuda/kernels/optimized.cuh) aggregano i dati prima di scrivere in memoria globale. |
| Scheduling M08B | [`tiles::execute`](src/compute/cuda/tile_pipeline.cuh) | [`tasks`](src/compute/cuda/kernels/scheduled.cuh) assegna tile ai blocchi con una regola fissa o con una coda dinamica. |

Per vedere cosa rimane uguale, leggi [`gpu::observe_group`](src/compute/cuda/kernels/pixel_ops.cuh).
Tutti i percorsi classificano gli stessi gruppi RS di quattro pixel.
Cambia dove accumulano e come combinano i conteggi.

```mermaid
classDiagram
    direction LR
    class ExecutionConfig {
        +backend
        +defaults
        +overrides
        +tuning
        +memory
    }
    class Launch {
        +kernel
        +block
        +grid
        +work_items
    }
    class Mapping {
        +columns
        +rows
        +tile_width
        +tile_height
        +visit()
        +visit_tile()
    }
    class TileRange {
        +fixed()
        +claim()
    }
    class WorkCursor {
        +valid()
        +index()
        +advance()
    }
    ExecutionConfig ..> Launch : resolve
    Launch *-- Mapping : mapping
    TileRange ..> Mapping : selezione tile in M08B
    Mapping ..> WorkCursor : visita tile ed elementi
```

1. **Fascia.** [`partition()`](src/execution/optimization.cpp) divide l'immagine in gruppi di righe intere. Con uno stream e senza `--chunk-rows` si elabora una sola fascia.
2. **Blocco.** `resolve_block()` sceglie i thread per blocco, tenendo conto dei limiti del dispositivo e del kernel.
3. **Griglia.** `make_mapping()` calcola la regione coperta in una visita, detta *tile*. `resolve_grid()` stabilisce quanti blocchi visitano le tile.
4. **Tile.** Nella versione ottimizzata standard `Mapping::visit()` segue la griglia. In [M08B](#scheduling-gpu-m08b), [`tasks()`](src/compute/cuda/kernels/scheduled.cuh) assegna gli ID con `TileRange::fixed()` o `TileRange::claim()`.
5. **Thread.** Il ciclo `item` di `Mapping::visit_tile()` assegna gli elementi ai thread del blocco. Nel backend di base [`cursor()`](src/compute/cuda/kernels/naive.cuh) percorre direttamente gli elementi.

### Segui un pixel di un'immagine 570 × 428

In 2D **X indica le colonne e Y le righe**. Con `--block-dim 16,16` ogni
blocco contiene 256 thread. Con un elemento per visita e la griglia automatica
il programma calcola due griglie diverse.

| Kernel | Cosa rappresenta un elemento | Dominio | Griglia | Blocchi |
| --- | --- | ---: | ---: | ---: |
| Istogramma | Un pixel | 570 × 428 | 36 × 27 | 972 |
| RS | Quattro pixel adiacenti sulla stessa riga | 142 × 428 | 9 × 27 | 243 |

Il thread `(3,4)` del blocco `(2,1)` parte da
`(2 × 16 + 3, 1 × 16 + 4) = (35,20)`. Nell'istogramma legge il pixel
`20 × 570 + 35 = 11.435`. In RS legge le colonne da 140 a 143 della riga 20.

Con `--grid-mode manual --grid-dim 32,8` la griglia contiene 256 blocchi.
Lo stesso thread dell'istogramma raggiunge anche `(547,20)`, perché il passo
orizzontale è `32 × 16 = 512` pixel. I blocchi possono visitare più tile
per coprire tutta l'immagine.

Anche senza GPU puoi mettere un breakpoint in [`image_example()`](tests/unit/optimization.cpp)
ed eseguire `test_optimization` in Debug. La [guida agli indici](documents/guides/execution_configuration.md#dai-pixel-ai-thread)
segue tutte le visite e mostra come verificarne la copertura.

## 4. Configurare CUDA

Per compilare servono un toolkit CUDA con `nvcc` e un compilatore host
compatibile. Su una macchina con GPU visibile puoi scegliere l'architettura
locale con `-DCMAKE_CUDA_ARCHITECTURES=native`.

```sh
cmake -S . -B build/cuda -DCMAKE_BUILD_TYPE=Release -DSTEGANO_ENABLE_CUDA=ON
cmake --build build/cuda --config Release --parallel
ctest --test-dir build/cuda -C Release --verbose --no-tests=error
```

La build CUDA aggiunge sei test. Su una sola GPU devono passare
`build.cuda`, `cuda.agreement`, `cuda.optimized`, `cuda.tile_schedule` e `cuda.batch`.
In questo caso è previsto che `cuda.multi_gpu` risulti `Skipped`.

### Prova la griglia dell'esempio

In Bash esegui il comando seguente. In PowerShell usa il percorso dell'eseguibile
Windows e scrivi il comando su una sola riga, togliendo i `\` di continuazione.

```bash
./build/cuda/steganocuda analyze --synthetic gradient --width 570 --height 428 \
  --backend cuda-optimized --device 0 --geometry 2d --block-dim 16,16 \
  --grid-mode auto --aggregation-strategy block --reduction-strategy shuffle \
  --output build/analisi.json --execution-output build/esecuzione.json
```

Per la griglia manuale sostituisci `--grid-mode auto` con
`--grid-mode manual --grid-dim 32,8`. Scegli due nuovi nomi di file.
Confronta `effective.kernels` nei report di esecuzione. Cambiano le griglie
e la distribuzione del lavoro. I conteggi scientifici devono coincidere.

| Parametro | Effetto |
| --- | --- |
| `--geometry 1d` o `2d` | Percorre una lista lineare oppure conserva righe e colonne. |
| `--block-dim 16,16` | Imposta X e Y dei thread nel blocco. `--rs-block-dim 8,8` cambia solo RS. |
| `--grid-dim 2,auto` | In modalità ibrida 2D fissa due blocchi in X e calcola Y. In 1D usa `--grid-limit` per limitare i blocchi. |
| `--elements-per-thread 2` | Con `stride` raddoppia la larghezza coperta per visita. Con `tiled` scegli `--tile-width` e `--tile-height`. |
| `--aggregation-strategy` | Per l'istogramma, `global` e `warp` aggiornano i contatori globali. `block` e `partial` accumulano in memoria condivisa. `partial` aggiunge un kernel di fusione. |
| `--reduction-strategy` | Per RS e verifica, `thread` pubblica i totali dei thread, `shared` li combina in memoria condivisa e `shuffle` li scambia nei sottogruppi del warp. |

Le ultime tre opzioni richiedono `cuda-optimized`. Vedi la
[guida completa](documents/guides/execution_configuration.md#m05-optimized-execution)
per vincoli, memoria, stream e precedenza delle opzioni.

### Quando avviene `cudaMalloc`?

Nel percorso ottimizzato la CPU prepara i buffer prima di lanciare i kernel.
Il notebook avvia l'eseguibile. La chiamata a `cudaMalloc` è nel codice C++
di [`Slot::allocate()`](src/compute/cuda/workspace.cuh).

```mermaid
sequenceDiagram
    participant H as CPU
    participant W as Workspace
    participant C as Chunk
    participant G as GPU
    H->>H: partition e prepare_band
    H->>W: prepare
    opt Spazio assente o insufficiente
        W->>G: cudaMalloc
    end
    loop Per ogni fascia su uno stream
        H->>C: upload
        C->>G: Copia i pixel
        H->>C: compute
        C->>G: Azzera i contatori e lancia histogram
        opt Aggregazione partial
            C->>G: merge dei conteggi per blocco
        end
        opt Almeno un gruppo RS completo
            C->>G: rs
        end
        H->>C: download e finish
        G-->>C: Contatori della fascia
        C-->>H: Accumula nei totali
    end
    opt Riuso disattivato
        H->>W: release
        W->>G: cudaFree
    end
```

Per una sola fascia nell'esempio, i 243.960 pixel e i 268 contatori da
8 byte richiedono **246.104 byte** di memoria globale. I 2.048 byte di
memoria condivisa dell'istogramma sono invece riservati per blocco al lancio.
Con `--buffer-reuse on` lo stesso backend può riutilizzare i buffer fra
ripetizioni. In `esecuzione.json` controlla `effective.reused_slots` per
sapere quanti buffer sono stati riusati nell'ultima chiamata.

Con più stream [`process_wave()`](src/compute/cuda/optimized_pipeline.cuh)
gestisce più fasce alla volta. Prova `--host-memory pinned --transfer-strategy async --streams 2`.
La sovrapposizione effettiva di copie e calcolo va verificata con un profiler.

## 5. Altri comandi

`--help` mostra le opzioni della build. I comandi che scrivono file
richiedono una cartella esistente e **non sovrascrivono file esistenti**.

### Elaborare una raccolta con batch

Per provare M06 senza GPU, esegui dalla radice del progetto

```sh
./build/cpu/steganocuda batch --input-dir tests/fixtures --backend cpu --output build/raccolta.json
```

In `raccolta.json` trovi prima `analysis.pgm` e poi `tiny.pgm`, in ordine
alfabetico. Ogni voce di `jobs` contiene lo stesso risultato di `analyze`.
Puoi anche usare `--input-list elenco.txt` con un percorso PGM per riga
relativo alla cartella dell'elenco.

Da una shell nella radice del progetto prova `--devices 0` con una sola GPU.
Il secondo comando richiede due GPU fisiche.

```sh
./build/cuda/steganocuda batch --input-dir tests/fixtures --backend cuda-optimized --devices 0
./build/cuda/steganocuda batch --synthetic uniform --width 570 --height 428 --seed 42 --matrix-count 7 --backend cuda-optimized --devices 0,1 --batch-size 4 --schedule round-robin --output build/batch.json
```

**Ogni immagine resta su una GPU.** Il [pianificatore](src/execution/batch.cpp)
decide a chi assegnarla. Il [BatchExecutor](src/application/batch_executor.cpp)
avvia un thread per GPU e conserva i risultati nell'ordine degli input.
Solo dopo l'assegnazione entrano in gioco i blocchi e i thread descritti nella sezione 3.

| Strategia con sette immagini | GPU 0 | GPU 1 |
| --- | --- | --- |
| `contiguous` (predefinita) | 0, 1, 2, 3 | 4, 5, 6 |
| `round-robin` | 0, 2, 4, 6 | 1, 3, 5 |

Confronta `planned_ids` e `completed_ids` in `workers`. Un file illeggibile
lascia una diagnosi nella sua posizione e le altre immagini proseguono.
Vedi [opzioni e diagramma di sequenza](documents/guides/execution_configuration.md#m06-image-batches)
e [verifica su Colab](documents/guides/colab_workflow.md#validate-m06-on-colab).

### Ispezionare e copiare un PGM

```sh
./build/cpu/steganocuda info --input tests/fixtures/tiny.pgm
./build/cpu/steganocuda copy --input tests/fixtures/tiny.pgm --output build/copia.pgm
```

[`PgmCodec`](src/io/pgm_codec.cpp) accetta una sola immagine binaria
[PGM P5](https://netpbm.sourceforge.net/doc/pgm.html) con dimensioni
positive, `maxval 255` ed esattamente un byte per pixel. `copy` conserva
i pixel e riscrive l'intestazione in forma canonica. Entrambi i comandi
saltano il backend di calcolo.

<details>
<summary>Dettagli del formato e dei controlli</summary>

Il lettore verifica dimensioni e lunghezza prima dell'allocazione. Accetta
commenti nell'intestazione prima del separatore finale. Dopo il separatore,
spazi, NUL e `#` sono dati. CR seguito da LF vale come singolo separatore
solo se restano esattamente i byte previsti. Il lettore rifiuta dati
troncati, byte in eccesso e immagini concatenate.

</details>

### Analizzare un'immagine o una matrice sintetica

```sh
./build/cpu/steganocuda analyze --input tests/fixtures/analysis.pgm --format json
./build/cpu/steganocuda analyze --synthetic uniform --width 37 --height 11 --seed 42
```

Per un tuo file sostituisci il percorso dopo `--input`. La CLI mantiene
le dimensioni originali. Se converti da JPEG o da un'immagine a colori,
la conversione può cambiare i bit che stai analizzando.

Le matrici `uniform`, `mixed`, `binary` e `skewed` richiedono `--seed`.
A parità di seme e dimensioni, `mixed` riordina i pixel di `uniform`
e ne conserva l'istogramma globale.
`constant` accetta `--intensity 0..255`. `gradient` e `checkerboard`
dipendono solo dalle dimensioni.

### Generare e verificare una prova controllata

```sh
./build/cpu/steganocuda generate --input tests/fixtures/tiny.pgm --output build/prova.pgm --manifest build/prova.json --rate 0.5 --seed 42
./build/cpu/steganocuda verify --cover tests/fixtures/tiny.pgm --input build/prova.pgm --manifest build/prova.json
```

[`FixtureService`](src/application/fixture_service.cpp) genera bit sintetici
riproducibili. Il manifest identifica l'originale e la prova. `verify` usa
entrambi per misurare gli errori sui bit (BER) e la distorsione dei pixel
(MSE e PSNR). Con questi parametri sono selezionati 3 pixel su 6 e si
ottengono **BER = 0, MSE = 0,5 e PSNR ≈ 51,14 dB**.

`--rate` accetta da 0 a 1 bit/pixel con al massimo nove decimali. Il numero
di bit viene arrotondato per difetto. Un tasso positivo deve selezionare
almeno un pixel. Con tasso zero si ottiene un controllo pulito, con BER
non applicabile e PSNR infinito. Vedi il [protocollo M03](documents/guides/algorithm_traceability.md#m03-controlled-experiments).

| Codice di uscita | Significato |
| ---: | --- |
| 0 | Comando completato, anche con una statistica inconcludente. |
| 1 | Errore di esecuzione, file, capacità o riferimento. |
| 2 | Comando, opzioni, backend o configurazione di lancio non validi. |
| 3 | `verify` ha rilevato una discrepanza oppure `batch` ha registrato errori. |

## 6. Speedup ed efficienza

Nell'[esempio CUDA](#prova-la-griglia-dellesempio) i due file rispondono a domande diverse.

| File | Cosa cercare |
| --- | --- |
| `analisi.json` | Istogramma, Q, chi-quadro, gruppi RS e stato delle stime. |
| `esecuzione.json` | Opzioni richieste, configurazione effettiva, confronto CPU, tempi e lavoro per thread. |

`analyze` e `verify` scrivono testo sul terminale e JSON con `--output`.
Puoi scegliere esplicitamente `--format text` o `--format json`.
Per `generate` il file indicato da `--output` è l'immagine di prova.

### Come vengono misurati i tempi?

Con `--execution-output` la CLI esegue **1 riscaldamento e 10 misure**.
Puoi scegliere ad esempio `--warmup 2 --repetitions 20`. Per una chiamata
diagnostica senza speedup usa `--repetitions 1` senza `--warmup`.

A ogni ripetizione CUDA il runner esegue anche la CPU seriale, alternando
l'ordine. Cronometra dall'immagine in RAM al risultato in RAM, inclusi
allocazioni ricorrenti, trasferimenti, sincronizzazione e interpretazione.
Confronta i risultati fuori dal cronometro, anche durante il riscaldamento.
Lettura e scrittura dei file sono escluse.

**Speedup = mediana CPU / mediana CUDA**. Usa le due serie nello stesso
report. `performance.cpu_ms` e `performance.cuda_ms` contengono i campioni,
la mediana e lo scarto interquartile. `effective.timing_ms` riguarda
solo l'ultima chiamata.

Nella [prova Performance su Tesla T4](documents/guides/algorithm_traceability.md#performance-colab-validation)
la matrice era di soli 37 × 11 pixel. Per ciascun backend CUDA il programma
ha raccolto una nuova serie di misure sulla stessa CPU.

| Backend | Mediana CPU | Mediana CUDA | Speedup |
| --- | ---: | ---: | ---: |
| `cuda-naive` | 9,6975 µs | 344,632 µs | 0,02814× |
| `cuda-optimized` | 6,0105 µs | 225,459 µs | 0,02666× |

Su questo input entrambi i percorsi CUDA hanno impiegato più tempo della CPU.
Il tempo CUDA ottimizzato è sceso del 34,58% rispetto al naive. Lo speedup
è diminuito perché la sua mediana CPU è scesa in proporzione ancora di più.

### Come si distribuisce il lavoro?

Nel kernel RS ottimizzato di quella prova, 3 blocchi di 8 × 4 thread
si dividono 99 gruppi. 77 thread elaborano un gruppo, 11 ne elaborano due
e 8 rimangono senza lavoro.

| Campo in `effective.kernels` | Calcolo | Esempio RS |
| --- | --- | ---: |
| `thread_efficiency` | Thread con lavoro / thread lanciati | 88 / 96 = 91,67% |
| `load_balance_efficiency` | Elementi totali / (thread lanciati × massimo elementi per thread) | 99 / (96 × 2) = 51,56% |

Queste [metriche](src/execution/performance.cpp) descrivono gli indici assegnati.
Per un kernel senza lavoro sono `null`. L'occupancy effettiva richiede
una misura separata. L'efficienza parallela su `p` GPU si calcola a lavoro
costante come `T(1 GPU) / (p × T(p GPU))`. Con una GPU il report lascia
`parallel_efficiency` a `null` e indica `single_gpu`. Con almeno due GPU,
la sezione 11d del notebook calcola speedup ed efficienza sullo stesso
insieme di immagini. Usa il tempo dell'intero batch, inclusi lettura e
controllo CPU, separato dalle misure sul singolo input.

## 7. Benchmark M07

### Confronto CPU e GPU (M07B)

Per capire quando conviene la GPU, esegui la sezione **12b** di
[Colab](documents/guides/colab_workflow.md#validate-m07b-on-colab) con `RUN_COMPARISON = True`.
Lascia `RUN_SCALING = False`. In locale, con la build CUDA, usa

```sh
./build/cuda/steganocuda benchmark --config benchmarks/configs/comparison.json --output build/prova-m07b
```

Il [confronto](benchmarks/README.md#confronto-m07b) analizza gli stessi pixel
con CPU seriale, CPU a due worker, CUDA naive e CUDA ottimizzata.
Apri `comparison.csv` per confrontare i tempi. In `break-even.csv` cerca
`optimized_vs_serial` e `optimized_vs_threaded`. Nella [prova su Tesla T4](documents/guides/algorithm_traceability.md#m07b-colab-validation),
entrambe le varianti CUDA hanno superato la CPU seriale **tra 128×128 e
256×256 pixel** per entrambe le distribuzioni. A 256×256 lo speedup di CUDA
ottimizzata è stato 1,95× su dati uniformi e 1,60× su dati sbilanciati.
Il confronto include i trasferimenti. Per individuare meglio il punto di
pareggio servono altre misure tra le due dimensioni.

### Scheduling GPU (M08B)

**Quando un blocco termina il lavoro, conviene fargli chiedere altre tile?**
Una *tile* è un rettangolo dell'immagine. I thread di un blocco CUDA
collaborano per elaborarlo. Se l'immagine ha 7 tile e si usano 3 blocchi,
le quattro strategie si distinguono così.

| Strategia | Assegnazione delle tile |
| --- | --- |
| `per-tile` | Lancia 7 blocchi, ciascuno con una tile. |
| `contiguous` | Il blocco 0 riceve 0, 1, 2. Il blocco 1 riceve 3, 4. Il blocco 2 riceve 5, 6. |
| `cyclic` | I tre blocchi ricevono rispettivamente 0, 3, 6 · 1, 4 · 2, 5. |
| `dynamic` | Con K = 2, ogni blocco libero prenota la prossima coppia. L'ultima richiesta utile ottiene solo la tile 6. |

Il [diagramma di sequenza](documents/guides/algorithm_traceability.md#m08b-validation)
mostra quando un blocco chiede altre tile e quando si misurano i tempi.
Per l'istogramma ogni elemento è un pixel, per RS è un gruppo di quattro
pixel della stessa riga.

Su [Colab](documents/guides/colab_workflow.md#validate-m08b-on-colab) esegui **12c**
con `RUN_SCHEDULING = True`. In locale, con la build CUDA, usa

```sh
./build/cuda/steganocuda benchmark --config benchmarks/configs/scheduling.json --output build/prova-m08b
```

In [`scheduling.csv`](benchmarks/README.md#scheduling-gpu-m08b), leggi
`speedup_vs_contiguous` e `speedup_vs_cyclic`. Sopra **1×** la coda dinamica
è più veloce della strategia indicata. Apri `blocks.csv` per vedere chi ha
lavorato e `controls.csv` per stimare il costo delle richieste. Questi due
file provengono da lanci separati dalle misure di velocità.

Nella [prova su Tesla T4](documents/guides/algorithm_traceability.md#m08b-colab-validation),
a parità di 80 blocchi, la coda dinamica ha battuto entrambe le strategie
statiche in **5 configurazioni su 18**. Il vantaggio maggiore si vede
sull'immagine costante con tile 64 × 16. Prenotando 4 tile alla volta,
il tempo mediano è sceso da 2,235 a 2,026 ms rispetto alla contigua.
Con tile 128 × 32 e K = 16, invece, i 132 task di RS formano solo 9 lotti.
Nella traccia, 71 blocchi su 80 sono rimasti senza lavoro.

### Scalabilità CPU e prove rapide

Per misurare la scalabilità CPU di M08A, dalla radice esegui

```sh
./build/cpu/steganocuda benchmark --config benchmarks/configs/cpu-threaded.json --output build/prova-m08a
```

In `cases.csv`, **`speedup`** confronta il codice seriale con la variante
scelta. **`strong_scaling_speedup`** misura $S(p)=T(1)/T(p)$ con lo stesso
codice multithread, la stessa politica e la stessa dimensione dei chunk.
**`parallel_efficiency`** vale $E(p)=S(p)/p$. Qui $p$ conta i worker CPU
richiesti. Con un worker si ottiene $E(1)=1$ anche se il codice seriale è più veloce.
La [guida alle misure](benchmarks/README.md#cpu-multithread) spiega come leggere i grafici.

Per confrontare più configurazioni con un solo comando, dalla radice esegui

```sh
./build/cpu/steganocuda benchmark --config benchmarks/configs/smoke.json --output results/benchmarks/prova-01
```

Scegli una cartella nuova a ogni esecuzione. Per misurare anche la GPU usa
l'eseguibile della build CUDA. La prova breve usa immagini di 37 × 11 pixel.
Serve a verificare il metodo. Per studiare dimensioni, blocchi, thread e
trasferimenti su GPU scegli [scaling.json](benchmarks/configs/scaling.json).

1. Apri **`cases.csv`**. Ogni riga identifica una richiesta. Sulla T4, 128 thread e 4 warp lineari danno lo stesso blocco. La seconda riga rimanda alla prima con `duplicate_of`.
2. Guarda i **grafici SVG**. Un punto indica la mediana dei tempi e il segmento va dal primo al terzo quartile. Uno speedup inferiore a 1 indica che la CPU è stata più veloce.
3. Per ricostruire il risultato, cerca lo stesso `id` in **`samples.csv`** per le ripetizioni, **`kernels.csv`** per i lanci e **`report.json`** per il piano completo e i controlli.

Il tempo di `analyze` parte dall'immagine in memoria. Quello di `batch` include
lettura o generazione, distribuzione del lavoro e creazione del JSON in memoria.
M07 confronta i risultati fuori dagli intervalli cronometrati.
Per ripetere le stesse richieste in una nuova cartella usa

```sh
./build/cpu/steganocuda benchmark --replay results/benchmarks/prova-01/report.json --output results/benchmarks/prova-02
```

Conserva `config.json` e `report.json` insieme. La
[guida ai benchmark](benchmarks/README.md#ripetere-un-benchmark-m09) spiega come
riconoscere una replica e variare un parametro alla volta.

## Roadmap e riferimenti

L'[indice dei documenti](documents/README.md) raccoglie guide, specifiche e fonti.

[M08A](documents/guides/milestones.md#m08a-cpu-threading-and-scheduling) ha superato **22 test CPU**
in locale e su Colab. La [verifica del 20 dicembre 2026](documents/guides/algorithm_traceability.md#m08a-colab-validation)
ha confermato 16 configurazioni e 160 misure. Con due worker l'analisi di una
singola immagine ha raggiunto 1,216× rispetto alla CPU seriale. Il batch di
sette immagini piccole è rimasto vicino alla parità. Con `MODE = "cpu"` il
notebook esclude i test CUDA anche quando Colab assegna una GPU.

La [validazione M07 su Colab](documents/guides/algorithm_traceability.md#m07-colab-validation)
del 18 dicembre 2026 ha superato **20 test CPU e 4 test CUDA** su una Tesla T4.
La prova breve ha misurato cinque configurazioni e riconosciuto una richiesta
equivalente. Il 20 dicembre la [validazione M07B](documents/guides/algorithm_traceability.md#m07b-colab-validation)
ha confermato la concordanza dei quattro backend su 18 immagini sintetiche
con **72 configurazioni e 2.160 misure**.
La scalabilità su più GPU resta da misurare. Il test `cuda.multi_gpu`
richiede due GPU fisiche ed è stato saltato.

| Fase | Stato |
| --- | --- |
| [M08B.1–M08B.7](documents/guides/milestones.md#m08b-gpu-workload-distribution-and-dynamic-scheduling) | [Validata su una T4](documents/guides/algorithm_traceability.md#m08b-colab-validation) con 36 configurazioni e 1.080 misure. Consulta il [protocollo per il paper](documents/guides/experiments.md#m08b-scheduling-study). |
| [M09](documents/guides/milestones.md#m09-final-integration) | [Validata su CPU e una Tesla T4](documents/guides/algorithm_traceability.md#m09-colab-cuda-validation) con 26 test CPU, 5 CUDA e 3.500 misure, incluso il [replay](benchmarks/README.md#ripetere-un-benchmark-m09). [Come ripetere la verifica su Colab](documents/guides/colab_workflow.md#validate-m09-on-colab). |

- **Codice** · [Interfacce](include/stegano/) · [Implementazioni](src/) · [Test](tests/) · [Script di build](scripts/)
- **Esperimenti** · [Configurazioni](benchmarks/README.md) · [Dati locali](data/README.md) · [Risultati](results/README.md)
- **Ricerca** · [Specifiche](documents/specifications/) · [Bibliografia](documents/references/Papers/README.md) · [Fonti verificate](documents/guides/source_inventory.md) · [Tracciabilità degli algoritmi](documents/guides/algorithm_traceability.md)
