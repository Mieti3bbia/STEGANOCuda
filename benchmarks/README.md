# M07 e M08A · Confrontare più configurazioni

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
| [scaling.json](configs/scaling.json) | 45 richieste CUDA. Varia dimensioni, distribuzioni, griglie, blocchi, tile, memoria, stream e assegnazione dei batch. Su una GPU i casi che ne richiedono due restano `unavailable`. |
| [cpu-threaded.json](configs/cpu-threaded.json) | 16 configurazioni CPU. Misura una matrice 1025 × 513 e un batch di sette matrici 257 × 129 con uno e due worker. |

La prima prova controlla il funzionamento. Per il paper usa carichi rappresentativi,
un'unica versione e lo stesso host. Ricontrolla le differenze tra i lanci
effettivi prima di attribuire un effetto a un singolo parametro.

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
- I parametri usano i nomi della [CLI](../docs/execution_configuration.md)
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
    participant D as Driver Python
    participant C as CLI C++
    participant R as CPU seriale
    participant G as Backend CUDA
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
    D->>D: Scrivi JSON, CSV e grafici
```

Il diagramma mostra il primo ordine. Il [runner](../src/application/benchmark_runner.hpp)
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
una risorsa assente, `unsupported` una combinazione non supportata
(inclusi i controlli futuri M08B), `skipped` un limite raggiunto, `failed` un
errore di esecuzione e `mismatch` una discordanza. Solo `passed` entra
nelle serie. Un riferimento CPU da solo lascia vuoto lo speedup.

Il codice di uscita è 0 con almeno una misura valida e nessun errore
o discordanza, 2 per argomenti, file di configurazione o destinazione
non validi, 3 se manca una misura valida o ci sono errori o discordanza.
Anche con codice 0 controlla gli stati e i casi omessi.
