# SteganoCUDA

A research project for the MSc in Computer Science at the University of Camerino,
**Parallel and Distributed Programming · Track 3 — Image Processing and Manipulation**.

**Inizia qui** · [Come leggere il codice](#come-leggere-il-codice) · [Dove si divide il lavoro?](#3-dove-si-divide-il-lavoro) · [Build and test](#build-and-test) · [Colab](notebooks/SteganoCUDA_Colab.ipynb) · [Repository map](#architecture-and-repository-map)

The project will compare equivalent sequential CPU, naive CUDA, optimized CUDA
and multi-GPU implementations of classical image statistics. Research questions
include the cost of data transfers, histogram contention, reductions and batch
scaling. The CLI analyzes a single image without a cover image or
annotations. Statistical indicators alone cannot establish that an image
contains hidden information. Ground truth belongs only to controlled, reproducible
experiments. All application processing is classical, with no AI or ML.

**M05 · Optimized CUDA.** The
`cuda-optimized` backend adds configurable histogram and reduction variants,
tile traversal, reusable buffers and pinned multi-stream transfers on one GPU.
The [17 December 2026 Colab run on one Tesla T4](docs/algorithm_traceability.md#m05-colab-validation)
passed all 16 CPU and three CUDA tests without skips. Optimized results
matched serial CPU and naive CUDA. Speedup remains unmeasured.
See the [local checks](docs/algorithm_traceability.md#m05-local-validation)
and [Colab reproduction steps](docs/colab_workflow.md#validate-m05-on-colab).
That run identifies the original M05 snapshot. The subsequent refactoring
shares one work mapping between the planner, GPU launch and host tests.

<details>
<summary>Earlier milestones and validation records (M01–M04)</summary>

**M04 · Naive CUDA validated on one Tesla T4.** On 17 December 2026 the
[independent Colab run](docs/algorithm_traceability.md#m04-colab-validation)
passed all 15 CPU tests and both CUDA tests without skips. The four GPU
kernels matched the serial reference for histogram counts, RS tallies,
controlled fixtures and fidelity. The CLI checks every GPU result against
the CPU before publishing it. See the [local checks](docs/algorithm_traceability.md#m04-local-validation)
and [Colab reproduction steps](docs/colab_workflow.md#validate-m04-on-colab).

**M03 · Controlled experiments.** The sequential CPU generates reproducible
synthetic PGM fixtures and verifies saved samples against the matching cover
and manifest. [All 12 CPU tests passed locally](docs/algorithm_traceability.md#m03-local-validation)
in Release, Debug and a sanitizer build. The [independent Colab CPU run](docs/algorithm_traceability.md#m03-colab-validation)
also passed all 12 tests on 15 December 2026.

**M02 · Sequential CPU analysis.** The C++17 CLI validates, inspects, copies
and analyzes 8-bit grayscale PGM files. The CPU reference computes a histogram,
the pair score Q, a chi-square statistic and upper tail, and regular/singular
(RS) counts with an estimated rate when admissible. All eight CPU tests passed
locally and in an [independent Colab Release run](docs/algorithm_traceability.md#m02-colab-validation)
on 15 December 2026. Both fixtures matched their expected results.

**M01 independently validated on Google Colab.** Commit
`080724791a2fc42912910b2c51dca2faf7991597` passed 4/4 CPU tests and
5/5 tests in the CUDA-enabled build on one Tesla T4. Both CLIs ran.
See the [validation record](docs/algorithm_traceability.md#m01-validation)
for the environment and scope.

</details>

## Come leggere il codice

**Parti da `analyze`.** Data un'immagine in scala di grigi, il programma cerca
regolarità statistiche che possono essere compatibili con la sostituzione del
bit meno significativo dei pixel. Il risultato da solo non dimostra che ci sia
un messaggio nascosto.

Il *backend* è l'implementazione che esegue i conteggi. Puoi cambiare chi
conta (CPU o GPU) e come si divide il lavoro. A parità di immagine i
conteggi devono restare identici.

| Che cosa osserviamo | Lavoro da distribuire | Risultato calcolato sulla CPU |
| --- | --- | --- |
| Istogramma | Ogni pixel incrementa uno dei 256 contatori di intensità. Per esempio, un pixel di valore 42 incrementa la casella 42. | Confrontando coppie di caselle come 42 e 43 si ricavano Q, chi-quadrato e p-value. |
| Analisi RS | Per ogni gruppo di quattro pixel consecutivi sulla stessa riga si misura se una modifica controllata fa aumentare, diminuire o lascia invariata la variazione tra pixel vicini. | Da quattro serie di tre conteggi si ricava, quando possibile, una stima in bit per pixel. |

**Percorso di lettura** · [Scelta del backend](#1-quale-codice-viene-eseguito) · [Ordine delle chiamate](#2-quando-interviene-la-cpu) · [Suddivisione del lavoro](#3-dove-si-divide-il-lavoro) · [Esempio con immagine](#4-segui-un-pixel) · [Opzioni avanzate](#5-cosa-cambia-con-cuda-optimized)

### 1. Quale codice viene eseguito?

Il notebook prepara il comando. [`main.cpp`](src/cli/main.cpp) legge gli argomenti,
[`parse_config`](src/execution/config.cpp) controlla le opzioni e
[`make_backend`](src/compute/backend_factory.cpp) sceglie l'implementazione.
Anche un eseguibile compilato con CUDA usa la CPU se ometti `--backend`.

```mermaid
flowchart TD
    A["analyze · immagine PGM o matrice sintetica"] --> B{"Backend selezionato"}
    B -->|cpu / cpu-serial| C["CpuSerialBackend"]
    B -->|cuda-naive| D["CudaBackend · percorso diretto"]
    B -->|cuda-optimized| E["CudaBackend · percorso a fasce"]
    C --> F["Cicli sui pixel e sui gruppi RS"]
    D --> G["Buffer e kernel naive"]
    E --> H["Workspace e kernel optimized"]
    G --> I{"Conteggi uguali alla CPU?"}
    H --> I
    I -->|No| X["Errore di confronto"]
    I -->|Sì| J["StatisticsInterpreter"]
    F --> J
    J --> K["Report statistico"]
```

| Backend | Dove iniziare | Come conta |
| --- | --- | --- |
| `cpu` | [`CpuSerialBackend::analyze_raw`](src/compute/cpu/cpu_serial_backend.cpp) | Un ciclo sull'intera sequenza di pixel, poi un ciclo per righe e gruppi. Nessun blocco CUDA. |
| `cuda-naive` | [`CudaBackend::analyze_raw`](src/compute/cuda/cuda_backend.cu) → [`naive::cursor`](src/compute/cuda/kernels/naive.cuh) | Carica l'immagine intera. I thread aggiornano direttamente i contatori globali con operazioni atomiche, che impediscono di perdere incrementi simultanei. |
| `cuda-optimized` | [`gpu::execute`](src/compute/cuda/optimized_pipeline.cuh) → [`optimized::traverse`](src/compute/cuda/kernels/optimized.cuh) | Può dividere l'immagine in fasce e combinare i risultati locali prima di aggiornare i contatori globali. Con le impostazioni predefinite usa una fascia, un istogramma condiviso per blocco e la riduzione RS `shuffle`. |

### 2. Quando interviene la CPU?

Segui le frecce dall'alto in basso. [`AnalysisService`](src/application/analysis_service.cpp)
chiede al backend i **conteggi interi** (`RawAnalysis`). Solo se il backend è
CUDA, riesegue i conteggi sulla CPU e li [confronta](src/statistics/result_comparator.cpp).
Il diagramma prosegue fino al report per le esecuzioni che superano il controllo.

```mermaid
sequenceDiagram
    participant CLI as main.cpp
    participant S as AnalysisService
    participant G as CudaBackend
    participant C as CpuSerialBackend
    participant I as StatisticsInterpreter
    CLI->>S: analyze(immagine, backend)
    alt Backend CPU
        S->>C: analyze_raw(immagine)
        C-->>S: Istogramma e conteggi RS
    else Backend CUDA naive o optimized
        S->>G: analyze_raw(immagine)
        G-->>S: Conteggi GPU
        S->>C: analyze_raw(stessa immagine)
        C-->>S: Conteggi di riferimento
        S->>S: require_agreement sui conteggi
    end
    S->>I: interpret(dimensioni, backend, conteggi)
    I-->>S: Statistiche e stati di validità
    S-->>CLI: AnalysisResult
```

È per questo che in `esecuzione.json` puoi leggere insieme
`effective.backend = cuda-optimized` e `comparison.reference = cpu-serial`.
Il tempo `kernel_event_sum` riguarda i kernel. La verifica CPU e
[l'interpretazione statistica](src/statistics/statistics_interpreter.cpp)
avvengono dopo il ritorno del backend CUDA.

### 3. Dove si divide il lavoro?

**Apri prima [`resolve_grid()`](src/execution/launch.cpp#L132)** per vedere
quanti blocchi la CPU decide di lanciare. **Poi apri
[`Mapping::visit()`](include/stegano/execution/traversal.hpp#L48)** per vedere
quali pixel o gruppi elabora ogni thread sulla GPU con `cuda-optimized`.
Con `cuda-naive` quel secondo passaggio è in [`cursor()`](src/compute/cuda/kernels/naive.cuh#L20).

Nel percorso ottimizzato ci sono tre livelli. **Una fascia** contiene righe
intere dell'immagine. **Un blocco** è un gruppo di thread che collabora
su una o più regioni della fascia. **Un thread** elabora gli elementi che
gli spettano in ciascuna regione. Un elemento è un pixel per l'istogramma
oppure un gruppo di quattro pixel per RS.

```mermaid
flowchart TD
    A["partition · divide le righe in fasce"] --> B["prepare_band · pianifica i kernel"]
    B --> C{"Quale dominio?"}
    C -->|Istogramma| D["Larghezza in pixel"]
    C -->|RS| E["Gruppi completi per riga"]
    D --> F["resolve_block · thread per blocco"]
    E --> F
    F --> G["resolve_grid chiama make_mapping per calcolare la copertura"]
    G --> H{"Come scegliere la griglia?"}
    H -->|auto| I["Calcola entrambi gli assi"]
    H -->|manual| J["Usa la griglia richiesta"]
    H -->|hybrid| K["Fissa un asse in 2D o limita X in 1D"]
    I --> L["Chunk::launch · lancia il kernel"]
    J --> L
    K --> L
    L --> M["GPU · Mapping::visit assegna gli indici ai thread"]
```

Il diagramma segue i due kernel principali quando hanno lavoro da svolgere.
Per immagini larghe meno di quattro pixel RS registra `no_work` e salta il lancio.

| Passo | Componente da aprire | Cosa cercare |
| --- | --- | --- |
| 1 · Fasce | [`partition()`](src/execution/optimization.cpp#L148) | Con uno stream e senza `--chunk-rows`, l'unica fascia è l'immagine intera. |
| 2 · Piano | [`resolve()`](src/execution/launch.cpp#L197) | Calcola `columns` e `rows`. Poi [`resolve_block()`](src/execution/launch.cpp#L55) decide i thread e [`resolve_grid()`](src/execution/launch.cpp#L132) decide i blocchi. |
| 3 · Lancio | [`Chunk::launch()`](src/compute/cuda/optimized_pipeline.cuh#L152) | In `<<<grid, block, bytes, stream>>>` riconosci la griglia, il blocco, i byte di memoria condivisa dinamica per blocco e lo stream. |
| 4 · Assegnazione | [`Mapping::visit()`](include/stegano/execution/traversal.hpp#L48) | Il ciclo `tile` sceglie le regioni del blocco. Il ciclo `item` sceglie gli elementi del thread. La chiamata `fn(...)` usa ogni indice valido. |
| 5 · Calcolo | [`shared_histogram()`](src/compute/cuda/kernels/optimized.cuh#L64) e [`rs()`](src/compute/cuda/kernels/optimized.cuh#L178) | Cerca `traverse(work, ...)` per vedere quale operazione viene eseguita sull'indice assegnato. |

Vedi anche la [guida per seguire le chiamate in VS Code](docs/execution_configuration.md#dai-pixel-ai-thread).

### 4. Segui un pixel

Riproduci la geometria di un'immagine **570 × 428** con una matrice sintetica.
Il contenuto dei pixel cambia, la suddivisione dipende dalle dimensioni.
Usa la [build CUDA](#optional-cuda-build) e un percorso di output libero.

```bash
./build/cuda/steganocuda analyze --synthetic gradient --width 570 --height 428 \
  --backend cuda-optimized --geometry 2d --block-dim 16,16 --grid-mode auto \
  --aggregation-strategy block --reduction-strategy shuffle --elements-per-thread 1 \
  --execution-output build/griglia-auto.json
```

In 2D **X indica le colonne e Y le righe**. `THREAD_X × THREAD_Y` determina
i thread **dentro** un blocco, qui 16 × 16 = 256. `BLOCCHI_X × BLOCCHI_Y`
determina i blocchi **nella griglia**. In modalità `auto` il notebook omette
questi ultimi due valori. La CLI calcola una griglia per ciascun *kernel*,
cioè la funzione che i thread eseguono sulla GPU.

| Kernel | Elementi da contare | Griglia automatica | Blocchi |
| --- | ---: | ---: | ---: |
| Istogramma | 570 × 428 = 243.960 pixel | 36 × 27 | 972 |
| RS | 142 × 428 = 60.776 gruppi | 9 × 27 | 243 |

Per l'istogramma servono 36 blocchi in X perché 35 × 16 coprono solo 560
colonne. Per RS bastano 9 blocchi in X perché 570 pixel formano 142 gruppi
completi. I due pixel residui di ogni riga contano solo per l'istogramma.

**Prova a cambiare una sola impostazione.** Sostituisci `--grid-mode auto`
con `--grid-mode manual --grid-dim 32,8` e salva in `build/griglia-manual.json`.
Ora la CPU lancia ciascun kernel con 256 blocchi. Seguiamo il primo elemento
del thread `(3,4)` del blocco `(2,1)`. Le coordinate partono da zero.

| Nel codice CUDA | Valore | Significato |
| --- | --- | --- |
| `gridDim` | `(32,8)` | Numero di blocchi lungo X e Y |
| `blockIdx` | `(2,1)` | Posizione del blocco nella griglia |
| `blockDim` | `(16,16)` | Numero di thread lungo X e Y nel blocco |
| `threadIdx` | `(3,4)` | Posizione del thread nel blocco |

Con queste impostazioni, la prima coordinata è
`(2×16 + 3, 1×16 + 4) = (35,20)`. Per l'**istogramma**, il thread legge
il pixel di indice `20×570 + 35 = 11.435`. Nel [gradiente di prova](src/domain/matrix.cpp)
quel pixel vale 15, quindi incrementa il contatore 15. Per **RS**, la stessa
coordinata indica il gruppo 35 della riga 20, che comprende le colonne da
`35×4 = 140` a `143`.

**Come fa una griglia più piccola a coprire tutta l'immagine?** Il ciclo
`tile` di `Mapping::visit()` fa avanzare il blocco di una griglia alla volta.
Per questo `ELEMENTI_PER_THREAD = 1` indica un elemento per visita. Uno stesso
thread può fare più visite.

| Modalità | Pixel dell'istogramma assegnati a quel thread |
| --- | --- |
| Automatica | Solo `(35,20)`. Il passo successivo supera il bordo. |
| Manuale | X = 35 e 547, su ognuna delle righe Y = 20, 148, 276 e 404. Il passo è 32×16 = 512 in X e 8×16 = 128 in Y. |

Apri `effective.kernels` nei due JSON e confronta `grid_dim`, `block_dim` e
`work_items`. Cambiano le griglie, mentre i conteggi restano identici.
**Senza GPU**, puoi mettere un breakpoint in [`image_example()`](tests/unit/optimization.cpp#L91)
ed eseguire `test_optimization` in Debug. `check_coverage()` verifica che
ogni elemento sia visitato esattamente una volta in entrambe le configurazioni.

### 5. Cosa cambia con cuda-optimized?

Nell'esempio, `AGGREGAZIONE = block` fa contare i pixel di ciascun blocco
in un istogramma locale. `shared_histogram` somma i risultati nell'istogramma
globale. Se scegli `partial`, i blocchi salvano i risultati separatamente e
un kernel aggiuntivo, `merge`, li somma. La scelta `RIDUZIONE = shuffle`
riguarda invece RS e stabilisce come i thread combinano i loro conteggi.

Questo diagramma entra nella chiamata `CudaBackend::analyze_raw` vista sopra.
Mostra **una fascia e uno stream**. La CPU prepara i buffer e avvia i kernel.
La GPU conta, poi restituisce alla CPU 256 contatori per l'istogramma e 12 per RS.

```mermaid
sequenceDiagram
    participant H as CPU · execute
    participant W as Workspace
    participant B as Chunk
    participant G as GPU
    H->>H: partition e prepare_band
    H->>W: prepare per lo stream
    opt Spazio assente o insufficiente
        W->>G: Slot::allocate chiama cudaMalloc
    end
    H->>B: upload
    B->>G: Copia la fascia sulla GPU
    H->>B: compute
    B->>G: Azzera i contatori e lancia histogram
    opt Aggregazione partial
        B->>G: merge dei 256 contatori di ogni blocco
    end
    opt Almeno un gruppo completo
        B->>G: Lancia rs
    end
    H->>B: download e finish
    G-->>B: Conteggi della fascia
    B-->>H: Aggiorna i totali
    opt Riuso disattivato
        H->>W: release
        W->>G: cudaFree
    end
```

Nell'esempio con `block`, [`Slot::allocate`](src/compute/cuda/workspace.cuh#L92)
riserva **246.104 byte** di memoria globale per lo stream, dati da 243.960
byte di immagine e 268 contatori da 8 byte. I **2.048 byte per blocco** di
memoria condivisa servono all'istogramma locale e vengono richiesti al lancio.
Il notebook avvia l'eseguibile C++ che chiama `cudaMalloc`. Nel JSON trovi
`effective.reserved_device_bytes` per la memoria riservata e
`effective.kernels[].dynamic_shared_bytes` per la memoria condivisa per blocco.

<details>
<summary>Quali funzioni attivano le opzioni del notebook?</summary>

| Parametro | Effetto nel codice |
| --- | --- |
| `GEOMETRIA` | `1d` tratta gli elementi come una lista, `2d` conserva righe e colonne. Entrambi i backend CUDA usano [`resolve()`](src/execution/launch.cpp). |
| `GRIGLIA` | `auto` ricava i blocchi dalla copertura. `manual` usa il numero indicato. `hybrid` permette ad esempio `--grid-dim 2,auto` in 2D o `--grid-limit 64` in 1D. `--rs-block-dim 8,8` modifica solo RS. |
| `ELEMENTI_PER_THREAD` | Con `stride`, il valore 2 raddoppia la larghezza della regione per visita. Con `tiled` si specificano invece larghezza e altezza della regione. [`make_mapping()`](src/execution/launch.cpp#L101) traduce la scelta in coordinate. |
| `AGGREGAZIONE` | [`global_histogram`](src/compute/cuda/kernels/optimized.cuh) raggruppa valori uguali consecutivi per thread. `warp_histogram` combina i contributi dello stesso valore tra thread di un sottogruppo. `block` usa `shared_histogram` e aggiorna i contatori globali per blocco. `partial` usa lo stesso kernel, salva una riga di 256 totali per blocco e aggiunge `merge`. |
| `RIDUZIONE` | [`reduce()`](src/compute/cuda/kernels/optimized.cuh) combina i risultati di RS o della verifica. `thread` pubblica i totali di ciascun thread, `shared` li combina nella memoria condivisa del blocco, `shuffle` li scambia tra i thread di un sottogruppo tramite registri. |
| `EXTRA` | Con `--host-memory pinned --transfer-strategy async --streams 2` e senza limite di righe, [`partition()`](src/execution/optimization.cpp#L148) divide le 428 righe in due fasce da 214. [`process_wave()`](src/compute/cuda/optimized_pipeline.cuh#L235) coordina i trasferimenti e i kernel. `--overlap on` consente la sovrapposizione quando supportata. Per misurarla serve un profilo temporale. |

Le opzioni di aggregazione, riduzione, attraversamento e gestione degli stream
sono specifiche del backend ottimizzato. La [guida alle opzioni](docs/execution_configuration.md#m05-optimized-execution)
descrive vincoli e combinazioni valide.

</details>

<details>
<summary>Che percorso seguono info, copy, generate e verify?</summary>

| Comando | Componenti coinvolti | Risultato |
| --- | --- | --- |
| `info` e `copy` | [`PgmCodec`](src/io/pgm_codec.cpp) legge e valida il file. `copy` scrive anche il nuovo PGM. Entrambi saltano i backend di calcolo. | Dimensioni e formato, più il file per `copy`. |
| `generate` | [`FixtureService::generate`](src/application/fixture_service.cpp) chiama `generate_fixture`. La CPU determina le posizioni e i bit di prova dal seme. Con CUDA il kernel `fixture` applica le modifiche e il servizio confronta l'immagine con il risultato CPU. | [`FixtureFiles`](src/io/fixture_files.cpp) salva immagine di prova e manifest. |
| `verify` | `FixtureService::verify` controlla originale e manifest, poi chiama `verify_fixture`. Con CUDA il kernel `fidelity` calcola i conteggi, confrontati con quelli CPU. | [`interpret_fidelity`](src/statistics/fidelity.cpp) ricava BER, MSE e PSNR. |

`analyze` riceve soltanto l'immagine da esaminare. `verify` richiede anche
l'originale e il manifest perché misura gli errori rispetto a una prova nota.
Vedi [come generare e verificare una prova](#generate-and-verify-a-controlled-trial).

</details>

## Build and test

Use CMake 3.24 or newer with CTest, a C++17 compiler and a compatible build tool
such as Make, Ninja or Visual Studio. Run from the repository root. The tests
use two bundled PGM fixtures and require no external datasets or test framework.

### CPU only (default)

```sh
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release -DSTEGANO_ENABLE_CUDA=OFF
cmake --build build/cpu --config Release --parallel
ctest --test-dir build/cpu -C Release --output-on-failure --no-tests=error
```

This path works without a CUDA toolkit or GPU. Expect 16 passing tests.
The host suite covers execution policies, mapping, reduction indices and
error handling independently of the hardware tests.

### Analyze a synthetic matrix

Use the same inputs with either build. Run from the repository root and use
fresh paths for the optional scientific report and execution record.

```sh
./build/cpu/steganocuda analyze --synthetic uniform --width 37 --height 11 --seed 42 --execution-output build/cpu-run.json
```

Choose `uniform`, `binary` or `skewed` with an unsigned 32-bit seed,
`constant` with an optional `--intensity 0..255`, or `gradient` or
`checkerboard` without a seed. External PGM input retains its original
dimensions. For 37 × 11 expect 407 samples, 99 RS groups and 11 ignored pixels.

### Generate and verify a controlled trial

Use the bundled 3 × 2 cover for a deterministic check. Choose fresh paths for
the sample, manifest and optional report. Their parent directories must exist.

```sh
./build/cpu/steganocuda generate --input tests/fixtures/tiny.pgm --output build/trial.pgm --manifest build/trial.json --rate 0.5 --seed 42 --backend cpu
./build/cpu/steganocuda verify --cover tests/fixtures/tiny.pgm --input build/trial.pgm --manifest build/trial.json
./build/cpu/steganocuda verify --cover tests/fixtures/tiny.pgm --input build/trial.pgm --manifest build/trial.json --output build/fidelity.json
```

In PowerShell with Ninja use `.\build\cpu\steganocuda.exe`. The example
selects three pixels. All three test bits should match after reloading the
PGM. Expect BER = 0, MSE = 0.5, PSNR ≈ 51.1411 dB, a changed fraction of
0.5 and a maximum absolute difference of 1.

- `generate` accepts a decimal rate from 0 to 1 bit per pixel with at most
  nine decimal places and an unsigned 32-bit decimal seed. It generates
  only synthetic test bits. The count is the floor of rate × pixel count.
  A positive rate that selects no pixels is rejected. Rate 0 produces a
  clean control. Use `--format json` to print the saved manifest.
- `verify` reads the saved files and checks reference identity, recovery and
  distortion. The default report is text on stdout or JSON with `--output`.
  Override with `--format text` or `--format json`. A clean control has
  `ber: null` with `ber_status: not_applicable`. Identical rasters have
  `psnr_db: null` with `psnr_status: infinite`.
- `analyze` still takes the image alone. Ground truth stays in the two
  experiment commands. Fidelity and recovery establish correctness only.

See the [M03 experiment specification](docs/algorithm_traceability.md#m03-controlled-experiments)
for the exact sequence, manifest format, measurement denominators and limits.

| Exit code | Meaning |
| --- | --- |
| 0 | Command completed. A verified fixture matched exactly. |
| 1 | Image, I/O, capacity or reference error. Invalid references yield a diagnostic without scores. |
| 2 | Invalid CLI options, unsupported backend or rejected launch configuration. |
| 3 | Verification completed with `recovery_mismatch` or `fixture_mismatch`. The report contains measured errors. |

### Analyze one image

```sh
./build/cpu/steganocuda analyze --input tests/fixtures/analysis.pgm
./build/cpu/steganocuda analyze --input tests/fixtures/analysis.pgm --backend cpu --format json
./build/cpu/steganocuda analyze --input tests/fixtures/tiny.pgm --output build/tiny.json
```

In PowerShell with Ninja use `.\build\cpu\steganocuda.exe`. Both `cpu`
(default) and `cpu-serial` select the sequential implementation. Unsupported
backends are rejected. Text is the default on stdout. With `--output` the
default is JSON. Override either with `--format text` or `--format json`.
Reports use exclusive file creation. Choose a fresh file for every export.

| Check on `analysis.pgm` | Expected result |
| --- | --- |
| Histogram | 30 pixels, counts 12, 3, 3, 12 at intensities 0, 1, 254, 255 |
| Pair diagnostic | Q = 10.8 over two nonempty pairs |
| Chi-square | χ² = 5.4, one degree of freedom, upper tail ≈ 0.02013675155 |
| RS | Six complete groups, six excluded pixels, ≈ 0.38196601125 bits/pixel |

This tiny synthetic example checks the arithmetic. Its rate and p-value
cannot establish that any information is hidden. Q uses all nonempty pairs.
The [chi-square model](docs/algorithm_traceability.md#chi-square-statistic-and-upper-tail)
uses one representative per category and pools sparse counts. The
[RS estimator](docs/rs_method.md) assumes spatially scattered replacement.
Small images, noise and the original image structure can bias the estimate.

The `steganocuda.analysis.v1` JSON report contains the source path, backend,
dimensions, all 256 bins, pair support, chi-square results, four RS count
triples and validity statuses. The text view omits empty bins. Successful
analysis returns 0 even when a metric is inconclusive. For example,
`tiny.pgm` gives Q = 6, `insufficient_categories` for chi-square and
`insufficient_groups` for RS. Unavailable values are JSON `null`.

### Inspect or copy an image

```sh
./build/cpu/steganocuda --help
./build/cpu/steganocuda info --input tests/fixtures/tiny.pgm
./build/cpu/steganocuda copy --input tests/fixtures/tiny.pgm --output build/copy.pgm
```

In PowerShell use `.\build\cpu\steganocuda.exe` with Ninja or
`.\build\cpu\Release\steganocuda.exe` with a Visual Studio Release build.
Both commands validate the entire image and print its format, width, height,
maxval and pixel count. The fixture is 3 × 2 with six samples. `copy` writes
the same pixels under a standard LF-delimited header. Header comments and
spacing are discarded. Choose a new output path on every run. The parent
directory must exist and existing files, including the input, are protected.

The codec accepts one [raw PGM (P5)](https://netpbm.sourceforge.net/doc/pgm.html)
with positive decimal dimensions and maxval 255. It checks for overflow and
requires exactly `width × height` raster bytes before allocating the image.
[Header comments](https://netpbm.sourceforge.net/doc/pbm.html) are allowed
before the final whitespace delimiter. From then on, whitespace, NUL and
`#` are data. A CR followed by LF counts as a single delimiter only if
consuming both leaves exactly the required raster length. Truncated rasters,
trailing bytes and concatenated images are rejected.

### Optional CUDA build

First check the compiler with `nvcc --version` and driver visibility with
`nvidia-smi -L`. Use a CUDA C++17 toolkit with a compatible host compiler.
Configuration fails if CUDA is requested and its compiler is unavailable.

```sh
cmake -S . -B build/cuda -DCMAKE_BUILD_TYPE=Release -DSTEGANO_ENABLE_CUDA=ON
cmake --build build/cuda --config Release --parallel
ctest --test-dir build/cuda -C Release --verbose --no-tests=error
```

CMake uses its toolchain default unless you supply
`-DCMAKE_CUDA_ARCHITECTURES=native` on a machine with a supported GPU, or an
explicit target list supported by your compiler. Use separate build directories
for different toolchains. The CUDA build adds `build.cuda` for runtime device
discovery, `cuda.agreement` for the naive kernels and `cuda.optimized`
for comparisons with both baselines. Missing devices or an insufficient
driver skip the hardware tests. All three must run and pass for M05.

### Configure one CUDA device

Use the CUDA-enabled binary. The default backend remains serial CPU.
For example, vary the launch without recompiling.

```sh
cli=./build/cuda/steganocuda
"$cli" analyze --input tests/fixtures/analysis.pgm --backend cuda-naive --device 0 --threads-per-block 33 --num-blocks 3
"$cli" analyze --synthetic uniform --width 37 --height 11 --seed 42 --backend cuda-naive --geometry 2d --block-dim 8,4 --grid-mode auto --output build/gpu.json --execution-output build/gpu-run.json
"$cli" analyze --synthetic checkerboard --width 37 --height 11 --backend cuda-naive --geometry 2d --block-dim 8,4 --grid-dim 2,auto --rs-grid-dim 1,1
"$cli" generate --backend cuda-naive --input tests/fixtures/tiny.pgm --output build/gpu-trial.pgm --manifest build/gpu-trial.json --rate 0.5 --seed 42 --warps-per-block 4
"$cli" verify --backend cuda-naive --cover tests/fixtures/tiny.pgm --input build/gpu-trial.pgm --manifest build/gpu-trial.json --grid-mode hybrid --grid-limit 2
```

For the automatic 8 × 4 example, the histogram grid is 5 × 3 and the RS
grid is 2 × 3. The [launch contract](docs/execution_configuration.md#m04-launch-contract)
explains overrides, the three grid modes and coverage for short grids.
The optional `--execution-output` JSON records requested options, actual
geometry, hardware limits and theoretical occupancy. Achieved occupancy
remains unmeasured. M04 includes a CPU comparison in every CUDA command.
These runs provide correctness evidence only.

### Compare optimized CUDA strategies

These commands use the same host-generated pixels with three execution
policies. Run from the repository root with a CUDA-enabled build.

```bash
cli=./build/cuda/steganocuda
matrix=(--synthetic uniform --width 37 --height 11 --seed 42)
"$cli" analyze "${matrix[@]}" --backend cpu
"$cli" analyze "${matrix[@]}" --backend cuda-naive
"$cli" analyze "${matrix[@]}" --backend cuda-optimized --geometry 2d \
    --block-dim 8,4 --elements-per-thread 2 --aggregation-strategy partial \
    --partial-histograms 2 --padding 1 --reduction-strategy shuffle \
    --execution-output build/optimized-run.json
```

The last command requests two shared histograms per block and a separate
merge. Expect 407 samples, 99 complete RS groups and 11 excluded pixels.
The same backend supports `generate` and `verify`. See the
[M05 options](docs/execution_configuration.md#m05-optimized-execution)
for algorithm choices, per-kernel overrides, streaming and memory limits.
The execution JSON includes single-call diagnostics. Profiling and
controlled benchmarking have separate evidence requirements.

### Bash and Google Colab

On Linux the same build and test commands are available through the scripts.

```bash
bash scripts/check_environment.sh
bash scripts/build.sh --cpu --release
bash scripts/run_tests.sh --cpu
# On a compatible GPU host
bash scripts/build.sh --cuda --release --cuda-architectures native
bash scripts/run_tests.sh --cuda
```

Use `--debug` on both scripts for a Debug build. `--build-dir DIR` overrides
the per-mode paths. The test script selects the requested CTest label.
`--all` runs the default CPU suite and the CUDA suite if configured.

Edit locally in VS Code with Codex. After an authorized commit and push to
GitHub, open [SteganoCUDA_Colab.ipynb](notebooks/SteganoCUDA_Colab.ipynb) in
the browser or the VS Code Colab extension. Select the branch, full commit
SHA and mode in section 01, then run the cells in order. Download the
diagnostic archive before the runtime expires. An authorized source snapshot
also works. See the [Colab workflow](docs/colab_workflow.md) for private
access, reruns, tests and recovery. Python is limited to orchestration and
future result analysis.

## Architecture and repository map

The [design proposal](Documents/SteganoCUDA_Implementation_Context.md) separates
application services, numerical computation, execution policy and host-side
interpretation. See [execution configuration](docs/execution_configuration.md)
and [milestone checks](docs/milestones.md). The CLI calls `AnalysisService` for a single image and
`FixtureService` for controlled trials. Both use `IComputeBackend`.
`StatisticsInterpreter` interprets analysis and verification counts.
`FixtureFiles` handles manifest I/O and paired
output. `ReportWriter` exports results. CPU and domain headers remain
independent of CUDA.

| Path | Responsibility |
| --- | --- |
| [Documents/](Documents/) | Original proposal, project specification, use cases and architecture |
| [docs/](docs/) | Engineering decisions, source review, numerical traceability and workflows |
| `include/stegano/` | Public domain, application, compute, statistics, execution and I/O headers |
| `src/cli/`, `src/application/` | Command handling and use-case orchestration |
| `src/domain/`, `src/statistics/`, `src/io/` | Value types, interpretation and comparison, codecs and export |
| [src/compute/cpu/](src/compute/cpu/), [src/compute/cuda/](src/compute/cuda/) | Sequential reference, device discovery, memory, streams and kernel launches |
| [src/execution/](src/execution/), [traversal.hpp](include/stegano/execution/traversal.hpp) | Plan the block and grid on the host, then assign work to individual threads |
| [scripts/](scripts/), [notebooks/](notebooks/) | Build, test and remote orchestration |
| [tests/](tests/) | Unit tests, integration checks and small deterministic fixtures |
| [benchmarks/](benchmarks/README.md) | Versioned experiment configurations and procedures |
| [References/](References/) | Original scientific papers, NVIDIA material, lecturer slides and example notebooks |
| [data/](data/README.md), [results/](results/README.md), `build/` | Local inputs, generated outputs and out-of-source builds |

## Research and validation

The [scientific bibliography](References/Papers/README.md) preserves the
original reading list. The [source inventory](docs/source_inventory.md)
records the actual local files, versions, access limits and external sources.
See [algorithm traceability](docs/algorithm_traceability.md) and the
[RS method notes](docs/rs_method.md) before numerical work.

The [experiment plan](docs/experiments.md) requires matching workloads on
the same host and revision, exact integer checks and documented tolerances.
Report warmed Release timings separately for kernels, transfers, host compute
and the full pipeline. Physical scaling requires distinct accessible GPUs.
No benchmark results are available yet.
