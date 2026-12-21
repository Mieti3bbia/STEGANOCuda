# SteganoCUDA · Confrontare più configurazioni

Usa `benchmark` per rispondere a una domanda per volta. Per esempio, quanto cambia
il tempo di analisi passando da 128 a 256 thread per blocco, a parità di griglia?
Il programma conserva sia la richiesta sia il lancio che la GPU può eseguire.

## Prima prova

Compila in [Release](../README.md#1-prima-prova) con Python 3.9 o successivo
disponibile durante la configurazione di CMake. È sufficiente la libreria
standard. L'eseguibile richiama gli script in questa cartella usando i percorsi
rilevati da CMake. Se sposti il progetto, riconfigura la build.

Dalla radice del progetto usa una cartella di destinazione nuova.

```sh
./build/cpu/steganocuda benchmark --config benchmarks/configs/smoke.json --output results/benchmarks/prima-prova
```

Per CUDA usa l'eseguibile della build CUDA. Su Colab la sezione **12** del
[notebook](../notebooks/SteganoCUDA_Colab.ipynb) sceglie la build dopo i test.

| Configurazione | Cosa osservare |
| --- | --- |
| [smoke.json](configs/smoke.json) | 6 richieste su matrici 37 × 11. Su CPU sono misurabili due riferimenti. Su T4 si attendono cinque misure e un duplicato. |
| [comparison.json](configs/comparison.json) | 72 richieste M07B. Confronta quattro backend su 9 dimensioni e 2 distribuzioni. |
| [scheduling.json](configs/scheduling.json) | 36 richieste M08B. Confronta quattro strategie di assegnazione delle tile su una GPU. |
| [scaling.json](configs/scaling.json) | 45 richieste CUDA. Varia dimensioni, distribuzioni, griglie, blocchi, tile, memoria, stream e assegnazione dei batch. Su una GPU i casi che ne richiedono due restano `unavailable`. |
| [cpu-threaded.json](configs/cpu-threaded.json) | 16 configurazioni CPU. Misura una matrice 1025 × 513 e un batch di sette matrici 257 × 129 con uno e due worker. |

La prima prova controlla il funzionamento. Per il paper usa carichi rappresentativi,
un'unica versione e lo stesso host. Ricontrolla le differenze tra i lanci
effettivi prima di attribuire un effetto a un singolo parametro.

## Scheduling GPU (M08B)

La [sezione 12c di Colab](../documents/guides/colab_workflow.md#validate-m08b-on-colab)
e il seguente comando eseguono lo stesso studio.

```sh
./build/cuda/steganocuda benchmark --config benchmarks/configs/scheduling.json --output build/prova-m08b
```

Il file [scheduling.json](configs/scheduling.json) fissa l'immagine a 2049 × 1027
e il blocco a 32 × 8 thread. Il campo `scheduling.tiles` elenca coppie di
dimensioni, `chunks` il numero di tile per richiesta dinamica e `blocks`
il numero di blocchi persistenti. La configurazione varia un parametro
alla volta all'interno di ciascun confronto.

| Fattore | Valori |
| --- | --- |
| Immagine | `constant` con valore 0, `uniform` e `mixed` con seme 42 |
| Tile | 64 × 16 oppure 128 × 32 elementi. Un elemento è un pixel per l'istogramma, un gruppo di quattro pixel per RS. |
| Politica | `per-tile`, `contiguous`, `cyclic`, `dynamic` con K = 1, 4, 16 |
| Risorse | Una GPU, 80 blocchi persistenti oppure uno per tile. Un solo stream, riuso dei buffer, istogramma condiviso e riduzione shuffle. |
| Misure | 3 riscaldamenti e 30 ripetizioni per caso. Il driver ruota l'ordine delle sei varianti fra i gruppi. |

**Come leggere una riga di `scheduling.csv`.** Seleziona `policy=dynamic`
e fissa dimensioni delle tile e distribuzione. Confronta le tre righe al
variare di `chunk`. Per studiare la dimensione delle tile fissa invece K.

- `speedup_vs_contiguous` e `speedup_vs_cyclic` dividono la mediana statica
  per la mediana dinamica del tempo in memoria, inclusi i trasferimenti.
  La stessa GPU esegue entrambe le versioni. Il campo `speedup` di
  `cases.csv` conserva il confronto CPU seriale / GPU.
- `wall_delta_vs_…_ms` sottrae il tempo statico dal dinamico. Un valore
  positivo indica un rallentamento. `histogram_ms_median` e `rs_ms_median`
  aiutano a localizzarlo. Controlla la dispersione con Q1, Q3 e IQR.
- `blocks.csv` conserva anche i blocchi inattivi. Per risalire al blocco
  che ha ricevuto la tile *i*, leggi `owners[i]` in
  `cases[].measurement.effective.assignment_traces[]` del file `report.json`.
  La traccia descrive un solo lancio diagnostico per kernel.
- `controls.csv` contiene le durate dei kernel di controllo senza letture
  dei pixel. Le colonne `*_control_delta_vs_*_ms` stimano la differenza
  nel costo di assegnazione. Evita di sottrarre questa stima dai tempi reali.
- `samples.csv` contiene 1.080 misure e `kernels.csv` i piani effettivi.
  Ogni coppia distribuzione e dimensione produce tre SVG per tempo,
  speedup e lavoro per blocco. Per griglie personalizzate oltre 512 blocchi
  persistenti usa il CSV completo per il grafico del lavoro.

La conferma dello studio è `scheduling.status = passed` nel report. Se una
baseline manca, il rapporto corrispondente resta vuoto. La configurazione
richiede CUDA. Con la sola CPU i casi sono `unavailable`. Per provare un
solo caso consulta [le opzioni CLI](../documents/guides/execution_configuration.md#m08b-gpu-tile-scheduling).

## Confronto M07B

Per il confronto completo basta una GPU. Compila in Release e usa la stessa
build CUDA per tutti i backend.

```sh
./build/cuda/steganocuda benchmark --config benchmarks/configs/comparison.json --output build/prova-m07b
```

Su Colab scegli `MODE = "cuda"` nella sezione 01 e lascia attivo
`RUN_COMPARISON` nella **12b**. Con l'eseguibile CPU ottieni 36 casi CPU e
36 richieste CUDA `unavailable`. Le curve GPU restano assenti.

### Come leggere il confronto

1. Controlla `comparison.status` in `report.json`. Il valore `passed` indica
   che i quattro backend hanno completato il confronto. `cpu_only` identifica
   la prova CPU e `incomplete` indica una copertura parziale. Un vantaggio
   della GPU non è necessario per superare la verifica.
2. In `comparison.csv` ogni riga identifica una distribuzione, un lato e un
   `raster_id`. Le colonne con suffisso `_id` rimandano ai casi e ai campioni
   tramite `run_id` e `id`. I tempi sono espressi in ms. Le curve dei tempi
   mostrano mediana e intervallo Q1–Q3. Entrambi gli assi sono logaritmici.
3. In `break-even.csv` leggi i passaggi in `transitions`. `gain` indica il
   passaggio da un rapporto ≤ 1 a uno > 1 e `loss` quello inverso.
   Gli estremi sono lati in pixel di due quadrati consecutivi. `ties` elenca
   le parità osservate. Se mancano misure, nessun intervallo attraversa il vuoto.

| Rapporto | Numeratore / denominatore, entrambi mediani |
| --- | --- |
| `threaded_vs_serial`, `naive_vs_serial`, `optimized_vs_serial` | CPU seriale misurata nella stessa serie / variante |
| `naive_vs_threaded`, `optimized_vs_threaded` | CPU a più worker / variante CUDA |
| `optimization_speedup` | CUDA naive / CUDA ottimizzata, dall'input in RAM al risultato sull'host |
| `kernel_optimization_speedup` | CUDA naive / CUDA ottimizzata, soli kernel |

Un valore superiore a 1 favorisce il denominatore. Il caso `serial` traccia
una curva indipendente. Per i rapporti rispetto alla CPU seriale usa la
colonna `*_paired_cpu_ms` della variante scelta. Le curve per fase separano
allocazione, copia verso la GPU (H2D), kernel, copia di ritorno (D2H) e tempo
complessivo. I tempi possono sovrapporsi e le mediane non sono additive.

Il campo `first_faster_side` riporta il primo lato misurato con vantaggio.
`sustained_from_side` richiede che il vantaggio prosegua fino all'ultimo
lato per almeno due misure di dimensione diversa. Entrambi restano vuoti
se la curva è incompleta. `always_faster` e `no_win` indicano che manca un
passaggio osservabile. Con `multiple_crossings` esamina tutte le inversioni.
Ripeti la prova vicino agli estremi prima di proporre una soglia nel paper.

### Modificare la prova

Per affinare la risoluzione, copia [comparison.json](configs/comparison.json)
e modifica `comparison.sides`, per esempio in `[128, 160, 192, 224, 256]`.
Usa almeno due lati positivi, distinti e crescenti. Ogni lato genera una
sola immagine quadrata per distribuzione. Puoi scegliere `uniform`, `binary`,
`skewed`, `gradient`, `checkerboard` e `constant`. Solo le prime tre usano
`comparison.seed`. I quattro casi fissano i parametri di ciascun backend
per tutte le dimensioni. Il driver ruota l'ordine dei backend tra gli input.

In questa modalità dedicata ad `analyze` puoi variare da CLI i limiti,
`--warmup` e `--repetitions`. Per studiare varie politiche di lancio usa
il normale `sweep` del [benchmark esteso](configs/scaling.json). Conserva
gli ID della prova e la configurazione originale come descritto nel
[protocollo](../documents/guides/experiments.md#m07b-crossover-study).

## Costruire un esperimento

Salva ad esempio questo file come `benchmarks/configs/threads.json`.
Mantiene fissi la matrice, il seme, i 128 blocchi e il backend.

```json
{
  "schema": "steganocuda.benchmark.v1",
  "limits": {"max-cases": 8, "max-seconds": 90, "max-bytes": 134217728},
  "defaults": {
    "algorithm": "analyze", "backend": "cuda-optimized",
    "synthetic": "uniform", "width": 1024, "height": 1024, "seed": 42,
    "warmup": 2, "repetitions": 10
  },
  "cases": [
    {
      "id": "threads",
      "options": {"num-blocks": 128},
      "sweep": {"threads-per-block": [128, 256, 512], "warps-per-block": [4]}
    }
  ]
}
```

Su una GPU con warp da 32 thread il quarto caso equivale al primo.
Per confrontare blocchi di forma diversa a pari numero di thread, usa
`"geometry": "2d"`, una griglia fissa come `"grid-dim": "16,16"` e
`"sweep": {"block-dim": ["16,16", "32,8"]}`. Entrambi i casi restano distinti.

### Regole del file

- `schema` e un array `cases` non vuoto sono obbligatori. Ogni caso ha un
  `id` univoco di 1–60 lettere ASCII, cifre, trattini o underscore.
  `options` contiene valori fissi. Senza `sweep` si ottiene un caso esplicito.
- I parametri usano i nomi della [CLI](../documents/guides/execution_configuration.md)
  senza `--`. I valori sono stringhe o numeri. I percorsi sono relativi alla
  directory di esecuzione. Le voci di `input-list` sono relative alla lista.
- `sweep` contiene array di alternative. Il prodotto cartesiano varia per
  primo l'ultimo asse. Nello stesso ambito, `block-dim`, `threads-per-block`
  e `warps-per-block` formano un unico asse. Lo stesso vale per `grid-dim`,
  `num-blocks` e `grid-limit`. Una coppia di alias fissi in conflitto o una
  chiave JSON ripetuta rende il file non valido.
- La priorità cresce da valori predefiniti a `defaults`, `options`, `sweep`
  e argomenti CLI. Un nuovo blocco o una nuova griglia sostituisce la scelta
  intera, anche per gli ambiti subordinati. Il kernel `merge` ha dimensioni
  indipendenti. Per cambiare la durata di ogni serie aggiungi per esempio
  `--warmup 3 --repetitions 20`. I limiti sulla CLI prevalgono su `limits`.
- `repeat` nel caso ripete intenzionalmente **l'intera serie**. L'ID
  `threads.2.1` identifica la seconda combinazione e la prima serie.
  Ogni serie comprende da 1 a 100 riscaldamenti esclusi dai dati e da 10 a
  1000 ripetizioni misurate. I valori iniziali sono 1 e 10.
- `algorithm` seleziona `analyze` (predefinito), `generate`, `verify` o
  `batch`. Il backend iniziale è `cpu`. Per `generate` usa `input`, `rate`
  e `seed`. La prova resta in memoria. Per `verify` usa `cover`, `input`
  e `manifest`. Per `batch` usa `input-dir`, `input-list` o matrici
  sintetiche con `matrix-count`. Il comando gestisce tutti i file in uscita.

### Dal file alle misure

```mermaid
sequenceDiagram
    participant U as Terminale o Colab
    participant C as CLI C++
    participant D as Driver Python
    participant R as CPU seriale
    participant G as Backend CUDA
    U->>C: steganocuda benchmark
    alt Nuova prova
        C->>D: --config FILE e opzioni
        D->>D: Espandi i casi e applica le priorità
    else Replica di una prova
        C->>D: --replay DIR/report.json
        D->>D: Verifica config.json e ricostruisci le richieste
    end
    D->>C: Risolvi richiesta con input e limiti reali
    C-->>D: Piano per dispositivo e kernel
    alt Piano già misurato
        D->>D: Conserva richiesta e duplicate_of
    else Nuovo piano CUDA
        D->>C: Ricontrolla il piano e avvia la serie
        loop Riscaldamento e ripetizioni
            C->>R: Riferimento sullo stesso input
            C->>G: Esecuzione fino al risultato host
            C->>C: Confronta fuori dai tempi misurati
        end
        C-->>D: Campioni verificati o motivo dello scarto
    end
    D-->>U: Nuova cartella con configurazione, risultati, CSV e grafici
```

Il diagramma segue un caso CUDA. La replica ricalcola il piano sulla GPU
disponibile e controlla l'identità dei dati. Il [runner](../src/application/benchmark_runner.hpp)
alterna CPU e GPU per le coppie successive. [sweep.py](sweep.py) espande il
file. [benchmark_point.cpp](../src/cli/benchmark_point.cpp) richiama il parser
ordinario e il pianificatore CUDA. [run.py](run.py) riconosce le equivalenze
all'interno della stessa esecuzione usando carico, metodo, hardware, piano
effettivo, politica temporale e numero di serie. [report.py](report.py)
esporta i dati. Il tempo impiegato da Python è esterno alle misure.

## CPU multithread

```sh
./build/cpu/steganocuda benchmark --config benchmarks/configs/cpu-threaded.json --output build/m08a
```

Nei grafici confronta prima le righe con lo stesso `p` e lo stesso `chunk`.
Se `dynamic` riduce lo squilibrio ma aumenta il tempo, verifica il costo
delle richieste alla coda variando solo la dimensione dei chunk. Nei CSV
i tempi sono in millisecondi. Usa le mediane delle serie della stessa riga.

| Grandezza | Rapporto | Domanda |
| --- | --- | --- |
| `speedup` | `cpu_ms / wall_ms` | Quanto guadagno rispetto al codice seriale? |
| `strong_scaling_speedup` | `one_worker_ms / wall_ms` | Quanto guadagno passando da un worker a p worker? |
| `parallel_efficiency` | `strong_scaling_speedup / cpu_threads` | Quale frazione dello scaling lineare osservo? |

Il tempo include avvio, assegnazione, attesa e aggregazione. Il riferimento a
un worker usa la stessa configurazione e gli stessi dati. Per p = 1 riusa
la misura stessa. La distribuzione effettiva compare in `samples.csv` nei
campi `cpu_stages` per immagini singole e `workers` per batch.

Per confrontare **dimensioni diverse nello stesso batch**, salva un file JSON
con questa struttura. Usa `input-dir` con una tua cartella di PGM oppure
`input-list` con un percorso per riga per fissare l'ordine dei file.

```json
{
  "schema": "steganocuda.benchmark.v1",
  "defaults": {"backend": "cpu-threaded", "algorithm": "batch", "input-dir": "tests/fixtures"},
  "cases": [{"id": "mixed", "sweep": {"cpu-threads": [1, 2], "schedule": ["static", "dynamic"], "chunk-size": [1, 2]}}]
}
```

## Leggere i risultati

| File | Contenuto |
| --- | --- |
| `config.json` | Copia esatta della configurazione fornita, da conservare accanto al report per il replay |
| `report.json` | Schema `steganocuda.benchmark-report.v1`, sorgenti, compilazione, host, limiti, configurazione, richieste e loro provenienza, piani, risultati, conteggi e grafici |
| `cases.csv` | Una riga per richiesta visitata, stato, motivo, riferimento al duplicato, tempi mediani e quartili in ms, immagini/s, pixel/s, speedup ed efficienza |
| `samples.csv` | Un record per ripetizione verificata, con tempi host, allocazione, trasferimenti H2D e D2H, kernel e dettagli dei worker per batch |
| `kernels.csv` | Lanci dell'ultima ripetizione, gruppi di immagini, dimensioni effettive, lavoro e occupazione teorica. `instances` conta le bande uguali quando presenti. |
| `*.svg` | Grafici distinti per operazione e tempo misurato. Il segmento indica Q1–Q3. La linea a 1× indica parità. Sono inclusi solo i rapporti verificati. |

Collega le tabelle con `run_id` e `id`. I valori mancanti sono celle vuote
nei CSV e `null` o campi non applicabili nel JSON. In uno snapshot Colab
il notebook passa `--source-sha256` e `--source-dirty true|false` dopo la
verifica dello ZIP. In un checkout il driver registra il commit e lo stato Git.

**Tempo e rapporti.** `compute_wall` parte dai dati residenti sull'host e
comprende copie e interpretazione. `pipeline_wall` per i batch include lettura
o generazione, avvio e attesa dei worker e serializzazione JSON in memoria.
I controlli numerici sono esterni. `setup_ms` e `preparation_ms` descrivono
il lavoro iniziale. I tempi CUDA sommati su stream o worker possono
sovrapporsi. Per i rapporti usa le mediane di `wall_ms` e `cpu_ms`.

- `speedup` = mediana CPU seriale / mediana della variante per la stessa operazione.
- Per CUDA, `strong_scaling_speedup` = mediana su una GPU / mediana su p GPU a lavoro
  fisso. `parallel_efficiency` = questo rapporto / p. Il [runner batch](../src/application/batch_benchmark.cpp)
  richiede almeno due GPU fisiche attive con impostazioni equivalenti e
  misura il riferimento sul primo dispositivo. Le efficienze dei thread
  in `kernels.csv` descrivono la distribuzione logica del lavoro.

### Ripetere un benchmark (M09)

Ogni cartella generata da M09 conserva il file originale `config.json` e
un `report.json` con le opzioni da riga di comando, la loro provenienza e
i limiti effettivi. Per provare dalla radice con una build CPU puoi eseguire

```sh
./build/cpu/steganocuda benchmark --config benchmarks/configs/cpu-threaded.json --max-cases 4 --repetitions 20 --output build/prima
./build/cpu/steganocuda benchmark --replay build/prima/report.json --output build/replica
```

Ottieni due serie indipendenti di 80 campioni. In entrambe, i 12 casi oltre il
limite figurano in `omitted`. Cambiano l'ID e i tempi. `replay_of` collega il
nuovo report all'ID e allo SHA-256 del precedente. Per variare i parametri
usa `--config`. Con `--replay` puoi indicare solo una nuova destinazione e la
provenienza dei **sorgenti attuali** tramite `--source-sha256` e `--source-dirty`.

Conserva i due JSON insieme. Il driver controlla i byte della configurazione,
ricostruisce le richieste e interroga di nuovo l'hardware. Il replay riparte
dal primo caso, anche se il primo tentativo era terminato per scadenza del
tempo. Per input esterni ripristina i file sotto i percorsi originali.
Un raster cambiato rispetto a una misura valida genera `mismatch` e il caso
resta fuori dai grafici. Gli archivi precedenti a M09 richiedono anche il
file di configurazione originale con lo stesso SHA-256.

### Limiti ed esiti

Per impostazione predefinita il driver visita al massimo 64 richieste
(duplicati inclusi, massimo configurabile 10 000), concede 120 secondi
alla serie di processi e stima fino a 512 MiB di dati contemporanei per
caso. Il file è limitato a 1 MiB e il batch a 4096 immagini. Il prodotto
viene controllato su 64 bit prima di iniziare. Il limite di tempo può
interrompere un punto in corso. L'esportazione finale è esterna al limite.
`max-bytes` considera raster, risultati, buffer, staging e memoria dei kernel.
È una stima del carico, con esclusione del contesto CUDA, dell'interprete e
della memoria di sistema. Controlla `omitted` per la coda non visitata.

`passed` indica una misura valida, `duplicate` un alias, `unavailable`
una risorsa assente, `unsupported` una combinazione non supportata,
`skipped` un limite raggiunto, `failed` un
errore di esecuzione e `mismatch` una discordanza. Solo `passed` entra
nelle serie. Un riferimento CPU da solo lascia vuoto lo speedup.

Il codice di uscita è 0 con almeno una misura valida e nessun errore
o discordanza, 2 per argomenti, file di configurazione o destinazione
non validi, 3 se manca una misura valida o ci sono errori o discordanza.
Anche con codice 0 controlla gli stati e i casi omessi.
