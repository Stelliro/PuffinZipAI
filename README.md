# PuffinZipAI

**AI-driven compression research.** Two things live in this repository:

1. **PuffinZip** ([`puffinzip/`](puffinzip)) — a compressor that *learns while it compresses*. It predicts every bit of a file with many small models whose opinions are combined by an online-trained neural mixer, and the model designs ("recipes") were found by evolutionary search. On five public benchmark sets it produces smaller files than gzip, bzip2, xz, zstd and brotli on **every one of the 45 files**, and smaller than the strongest archive programs (7-Zip, zpaq, lrzip, bzip3, zstd's long mode) on 38 of them. On the other seven, four long English texts and three of the Silesia files, zpaq at its strongest setting is up to 1.6 % smaller (and on one of them bzip3 3.2 %).
2. **The original research platform** ([`puffinzip_ai/`](puffinzip_ai), with its own Web UI) — populations of Q-learning and Dueling-DQN agents that explore compression strategies, breed across dual gene pools, and are scored against real baselines. It is described [further down](#the-original-research-platform).

> [PolyForm Noncommercial 1.0.0](LICENSE)

## PuffinZip: the compressor

Compressed size as a percentage of the original (lower is better):

| benchmark set | gzip -9 | bzip2 -9 | xz -9e | zstd -22 | brotli 11 | **PuffinZip** | saving against the best other |
|---|---:|---:|---:|---:|---:|---:|---:|
| Canterbury | 25.9 % | 19.3 % | 17.5 % | 18.4 % | 17.5 % | **12.1 %** | 30.7 % smaller |
| Calgary | 32.6 % | 26.6 % | 27.2 % | 28.3 % | 26.3 % | **20.6 %** | 21.9 % smaller |
| Large Canterbury | 28.7 % | 23.2 % | 22.9 % | 22.8 % | 22.4 % | **19.1 %** | 14.7 % smaller |
| Silesia | 31.9 % | 25.7 % | 22.9 % | 24.7 % | 23.4 % | **18.1 %** | 20.9 % smaller |
| enwik8 | 36.5 % | 29.0 % | 24.8 % | 25.3 % | 25.7 % | **19.8 %** | 20.3 % smaller |

The same against the strongest archive programs, each at its strongest setting:

| benchmark set | 7-Zip LZMA2 | 7-Zip PPMd | bzip3 | zstd --long | lrzip | zpaq -m4 | zpaq -m5 | **PuffinZip** | PuffinZip smallest on |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Canterbury | 17.6 % | 20.5 % | 16.3 % | 18.5 % | 13.6 % | 15.5 % | 12.9 % | **12.1 %** | 11 of 11 files |
| Calgary | 27.3 % | 24.9 % | 24.7 % | 28.4 % | 22.5 % | 23.6 % | 22.1 % | **20.6 %** | 18 of 18 files |
| Large Canterbury | 22.9 % | 20.8 % | 20.2 % | 22.8 % | 19.9 % | 20.1 % | 19.3 % | **19.1 %** | 2 of 3 files |
| Silesia | 23.0 % | 22.5 % | 21.9 % | 24.8 % | 20.4 % | 20.1 % | 18.5 % | **18.1 %** | 7 of 12 files |
| enwik8 | 24.8 % | 23.2 % | 20.7 % | 25.3 % | 19.9 % | 20.7 % | 19.6 % | **19.8 %** | 0 of 1 files |

Sizes in bytes, every file, speed, and how the numbers were obtained: **[docs/RESULTS.md](docs/RESULTS.md)**.

The price is time. PuffinZip handles roughly half a megabyte per second per processor core, for compressing *and* for decompressing, and needs up to 512 MiB of memory. zpaq at its strongest setting, the archive program that comes closest in size, is a little slower still; bzip3 is twenty times faster for files 15 % larger, and 7-Zip compresses three times and unpacks 160 times faster for files 26 % larger (all 45 files, one core each). Use it when size matters more than speed.

### Try it

On Linux (Pop!_OS, Ubuntu, Debian, ...), in a terminal inside this folder:

```bash
python3 -m venv .venv            # once: a private Python environment for this project
source .venv/bin/activate        # in every new terminal, before using it
pip install -e .                 # once: installs NumPy, Numba and the "puffinzip" command

puffinzip selftest               # check that everything works on this machine
puffinzip compress myfile        # writes myfile.pz
puffinzip decompress myfile.pz   # restores myfile
puffinzip bench some_folder      # compare with gzip, bzip2 and xz on your own files
puffinzip bench some_folder --archivers   # ... and with 7-Zip, zpaq, lrzip, bzip3 and zstd, if installed
puffinzip evolve some_folder     # evolve a model for your own kind of data
puffinzip evolve some_folder --continue   # later: go on with that search where it stopped
puffinzip show text-code         # look inside a built-in model
puffinzip web                    # all of this in your browser, with buttons and charts
```

Nothing has to be compiled by hand: it is all Python, and Numba translates the inner loop to machine code the first time it runs (a few seconds, once). If the first line complains that `venv` is missing, run `sudo apt install python3-venv` and repeat it. The private environment is needed because current Pop!_OS and Ubuntu versions refuse a plain `pip install` (the message says *externally-managed-environment*). Without the `pip install -e .` step, `python3 -m puffinzip compress myfile` does the same from inside this folder, given `pip install numpy numba`; without Numba the code still runs, about 1000 times slower.

It needs Python 3.8 or newer. It was tested with 3.8, 3.9, 3.10, 3.12, 3.13 and 3.14 on Linux (Pop!_OS 22.04 comes with 3.10, Pop!_OS 24.04 with 3.12). It is written to run on Windows and macOS too but has not been tried there, which is what `selftest` is for: it tells you in a few seconds whether your machine computes exactly what it should. Big files take a while: a progress display shows how far it is, Ctrl-C stops it at once, and the output file only appears under its final name when it is complete (until then it is called `myfile.pz.part`).

### In the browser

`puffinzip web` opens a page in your browser where the compressor works with buttons instead of commands:

<p align="center">
  <img src="docs/assets/puffinzip-web-compress.png" alt="PuffinZip in the browser: a file was compressed to a fraction of its size, and a bar chart compares the result with gzip, bzip2, xz, zstd and brotli" width="820">
</p>

| tab | what it does |
|-----|--------------|
| **Compress** | drop a file, download the `.pz` file, and see what gzip, bzip2 and xz make of the same file |
| **Unpack** | drop a `.pz` file, download the original |
| **Compare** | several files at once: every compressor on every file, as a table and charts of size and speed; also the strongest archive programs (7-Zip, zpaq, lrzip, bzip3, zstd) if they are installed; with a model of your own, *Automatic* beside it |
| **Evolve** | let the search look for a model that fits your own kind of files, and watch its population improve generation by generation; the model is kept only if it really beats the built-in models on your files, and the search itself is kept too, so it can be continued later |
| **Models** | the built-in models and your own, how fast each is on your computer, and what is inside; *Train further* and *Benchmark* for a model, and the searches you can continue |

It is a program on your own computer, not a website: nothing is sent anywhere, it listens on this computer only and answers only to the link it prints in the terminal. Keep the terminal open while you use the page, and stop it with the page's Quit button or Ctrl-C. **[docs/PUFFINZIP_WEB.md](docs/PUFFINZIP_WEB.md)** has the details. (The files in the picture are from this repository; the picture of the Evolve tab is in that document.)

From Python:

```python
import puffinzip

blob = puffinzip.compress(data)              # bytes in, bytes out
assert puffinzip.decompress(blob) == data

puffinzip.compress_file("report.txt", "report.txt.pz", threads=4)
puffinzip.interrupt()                        # from another thread: stop all running work (a "Cancel" button)
```

### How it works, in four sentences

Compression is prediction: whatever can be predicted does not have to be written down. PuffinZip runs a dozen predictors side by side (the last few bytes, the current word, the column in a table, long repeats, ...) and a small neural network learns, bit by bit, which of them to trust for the file at hand. An arithmetic coder turns the predictions into the shortest possible output. Which predictors to run is a piece of data called a *recipe*, and an evolutionary search improves recipes by measuring real compressed bytes.

**[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)** explains all of it from the beginning, with no background assumed, including why the original system could not get files below half their size. [docs/FORMAT.md](docs/FORMAT.md) specifies the file format.

### What is in the package

| file | what it does |
|------|--------------|
| `kernel.py` | the predictor and the arithmetic coder (compiled by Numba) |
| `recipe.py`, `presets.py` | recipes: models described as data, and the built-in ones |
| `codec.py` | file format and the automatic choice of model and options |
| `analysis.py`, `filters.py`, `primer.py` | record detection, the filter for x86 machine code, the built-in primer |
| `evolve.py` | the evolutionary search over recipes |
| `bench.py` | honest benchmarks against the standard compressors |
| `cli.py` | the `python -m puffinzip` command line |
| `webui.py`, `web/` | the page in the browser (`puffinzip web`): a small local server and the page it serves |

Tests: `pip install pytest`, then `python -m pytest tests -k pz` (about three minutes; `-k pz` selects the compressor's tests, the Web UI of the original platform has its own).

---

## The original research platform

> **Working Prototype · v0.9.10**
>
> Experimental research project. The strategies this platform discovers do **not** beat established compressors ([why](docs/HOW_IT_WORKS.md#2-why-the-first-puffinzipai-could-not-get-below-half)); it remains a testbed for whether RL + evolutionary search can learn useful compression behaviours. The compressor above is a separate package and does not use it.

<p align="center">
  <img src="docs/assets/webui-dashboard.png" alt="PuffinZipAI WebUI dashboard — KPIs, generation progress chart, run presets" width="920">
</p>

<p align="center"><sub>WebUI dashboard — live training metrics, complexity scaling, Test / Medium / Max presets</sub></p>

---

## Why this exists

Classical compressors are hand-designed and extremely strong. PuffinZipAI asks a different question: *can a population of agents invent and refine invertible pipelines through evolution and reinforcement learning?*

The answer so far is “interesting research, not competitive compression.” Gold-standard wins (beating every baseline on every item) have **not** been achieved. Progress is measured generation-over-generation against those baselines, not claimed as production-ready algorithms.

## Features at a glance

| Area | What you get |
|------|----------------|
| **Agents** | Tabular Q-learning, CuPy GPU Q-tables, Dueling DQN + NoisyNet + PER (optional PyTorch) |
| **Dual gene pools** | 50/50 **compression** vs **anti-corruption** agents; dual fitness; specialised breeding |
| **Recipe evolution** | Incremental novel-method recipes (not one-shot random pipelines); strength, maturity, vault, registry/graveyard, rare resurrection |
| **Evolution** | Selection, crossover, mutation, elitism, “grandpapi” heritage, diversity-collapse boost |
| **Primitives** | RLE (simple/advanced), BWT, MTF, Delta, BPE, discovery transforms (XOR / permute / block-shuffle, …) |
| **Heterogeneous eval** | Pipelined population scoring: batched GPU inference + CPU/GPU RLE split; optional batched CUDA RLE (UTF-32 safe) |
| **Benchmarking** | Head-to-head vs gzip / bz2 / lzma / zlib / zstd; continuous complexity (0–100%); gold-standard checkpoints |
| **WebUI** | Dashboard + **Evolution Deep Dive** (gene grid, lineage, breeding network, recipe stats) |
| **Deploy** | `start.bat` / `start.sh` hardware auto-detect, run presets, multi-GPU scaling, Cloudflare Tunnel, RunPod-aware ports |

<p align="center">
  <img src="docs/assets/webui-deep-dive.png" alt="PuffinZipAI Evolution Deep Dive — gene pool grid, lineage, breeding network" width="920">
</p>

<p align="center"><sub>Evolution Deep Dive — gene pools, top agents, lineage, breeding network, pool×pool matrix</sub></p>

## Quick start

### 1. Clone & install

```bash
git clone https://github.com/Stelliro/PuffinZipAI.git
cd PuffinZipAI
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Launch the Web UI

This is the dashboard of the original platform. (The compressor has a page of its own, started with `puffinzip web` - see [In the browser](#in-the-browser) above.)

```bash
# Windows
start.bat

# Linux / macOS
bash start.sh
```

Then open **http://localhost:5001** (port may differ on cloud pods).

The launcher:

- Detects CPU / RAM / GPU (and can auto-install CuPy when CUDA is present)
- Creates `webui_credentials.json` with login credentials on first run
- Honours optional `.env` for host, port, auth, and tunnel settings
- Surfaces **Test / Medium / Max** run presets in the dashboard

### 3. Other entry points

```bash
python run_gui.py    # Tkinter desktop GUI
python main_cli.py   # CLI
```

### Optional dependencies

Core install is **CPU-only**. For extras:

```bash
pip install cupy-cuda12x   # GPU (CUDA 12.x); launchers may auto-install when a GPU is detected
pip install torch          # Dueling DQN agents
pip install zstandard      # zstd baseline in benchmarks
```

### Useful environment variables

| Variable | Purpose |
|----------|---------|
| `PUFFIN_HOST` / `PUFFIN_PORT` | Bind address and port |
| `PUFFIN_WORKERS` | CPU worker count (default: auto) |
| `PUFFIN_GPUS` | Comma-separated GPU IDs (Linux/macOS) |
| `PUFFIN_USERNAME` / `PUFFIN_PASSWORD` | Primary WebUI login |
| `PUFFIN_ADMIN_USERNAME` / `PUFFIN_ADMIN_PASSWORD` | Admin / remote login |
| `PUFFIN_CUSTOM_URL` | Banner URL (e.g. public tunnel) |
| `GITHUB_TOKEN` | Higher rate limits for real-world file fetch |

Put these in a local `.env` (git-ignored) or export them in the shell.

### Remote access

To publish the WebUI without opening ports (laptop, RunPod, etc.):

**[docs/CLOUDFLARE_TUNNEL_GUIDE.md](docs/CLOUDFLARE_TUNNEL_GUIDE.md)**

Launchers can install `cloudflared` and attach a tunnel token when configured.

## How it works

```
┌─────────────┐    evaluate     ┌──────────────────┐    breed     ┌─────────────┐
│  Population │ ──────────────► │ Fitness + gold   │ ───────────► │ Next gen    │
│  (dual pool)│   CPU ∥ GPU     │ standard baselines│  recipes +  │ + heritage  │
└─────────────┘                 └──────────────────┘  diversity   └─────────────┘
       ▲                                                              │
       └──────────────── continuous complexity scaling ───────────────┘
```

1. **Initialise** — Balanced compression / anti-corruption population (tabular or DQN). Recipe vault can seed proven pipelines from prior runs.
2. **Evaluate** — Dynamic benchmarks; fitness mixes compression, round-trip / robustness, speed, and diversity. GPU hosts use a **pipelined** path (batched inference + split RLE).
3. **Benchmark** — Best agent vs gzip / bz2 / lzma / zlib / zstd every generation. Gold-standard checkpoint only if *all* baselines lose on *every* item (not yet achieved).
4. **Evolve recipes** — Small mutations, strength up on real gains, decay when stagnant, archive to graveyard, rare resurrection when breeding.
5. **Breed** — Selection / crossover / mutation with per-type elitism and heritage. Diversity-collapse detection can raise mutation when the population converges too hard.
6. **Scale difficulty** — Continuous complexity (0–100%) with dwell/hysteresis so the curriculum does not thrash.
7. **Loop** — Until generation limit, infinite-mode stop, or user halt. WebUI **Continue** resumes without discarding the population.

## Project layout

```
PuffinZipAI/
├── start.bat / start.sh         # Universal launchers
├── webui_server.py              # Flask dashboard + deep-dive API
├── main_cli.py / run_gui.py     # CLI & Tkinter entry points
├── puffinzip/                   # PuffinZip compressor (see above)
├── tests/                       # Tests for the compressor
├── puffinzip_ai/                # Core package of the original platform
│   ├── evolution_core/          # Optimiser, breeding, agents
│   ├── gpu_core/                # CuPy / CUDA agents & RLE
│   ├── nn_core/                 # Dueling DQN
│   ├── novel_compression_generator.py  # Pipelines + recipes
│   └── utils/                   # Pipelined evaluator, fetcher, …
├── webui_static/ · webui_templates/
├── data/                        # Runtime vault / registry / caches
├── docs/                        # Guides + screenshot assets
└── CODEBASE_INDEX.md            # Full architecture reference
```

## Documentation

| Document | Description |
|----------|-------------|
| [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) | PuffinZip explained from the beginning |
| [docs/RESULTS.md](docs/RESULTS.md) | PuffinZip benchmark results and how they were measured |
| [docs/FORMAT.md](docs/FORMAT.md) | The `.pz` file format |
| [CODEBASE_INDEX.md](CODEBASE_INDEX.md) | Architecture & API map of the original platform |
| [docs/WEBUI_GUIDE.md](docs/WEBUI_GUIDE.md) | Web UI usage |
| [docs/CLOUDFLARE_TUNNEL_GUIDE.md](docs/CLOUDFLARE_TUNNEL_GUIDE.md) | Public HTTPS tunnel |
| [docs/HYBRID_COMPRESSION_GUIDE.md](docs/HYBRID_COMPRESSION_GUIDE.md) | Hybrid engine notes |
| [docs/changelog.md](docs/changelog.md) | Development history |

Screenshots in `docs/assets/` are captures of the live WebUI. To re-take them (server must be running on port 5001):

```bash
# terminal 1
python webui_server.py

# terminal 2
python docs/assets/_render_shots.py
```

## License

Licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE).  
Use, modify, and share freely for **non-commercial** purposes.  
Commercial use requires a separate written agreement from the licensor.
