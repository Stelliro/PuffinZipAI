# PuffinZip in the browser

`puffinzip web` opens a page in your browser where the compressor works with
buttons instead of commands: drop a file to make it smaller, see how the result
compares with gzip, bzip2 and xz on that very file, and let the evolution
search look for a model that fits your own kind of files while you watch it
improve.

This is the page of the **compressor** (`puffinzip/`). The dashboard of the
original research platform is a different program; it is started with
`start.sh` and described in [WEBUI_GUIDE.md](WEBUI_GUIDE.md).

<p align="center">
  <img src="assets/puffinzip-web-compress.png" alt="The Compress tab after compressing a file: the size as a percentage of the original, and a bar chart comparing PuffinZip with the other compressors" width="820">
</p>

## Starting it

On Linux (Pop!_OS, Ubuntu, ...), in a terminal inside the project folder:

```bash
source .venv/bin/activate     # the private Python environment, see the README
puffinzip web
```

The terminal prints a link and the page opens in your browser. If no browser
opens (for example when you are connected to the machine over SSH), copy the
link from the terminal into a browser on that machine. Keep the terminal open:
the page works as long as the program in it runs. Stop it with the **Quit**
button of the page or with Ctrl-C in the terminal.

Closing the terminal window, logging out or `kill` end it in the same orderly
way: the running job is stopped (a search keeps the best model it has found)
and the copies of your files are removed. Only when the program gets no chance
to do that - `kill -9`, a crash, a power cut - do they stay behind in the
temporary folder; the next start of `puffinzip web` removes them and says so.
(On Windows, end it with Quit or Ctrl-C: closing the window there leaves the
folder behind, and nothing removes it later.)

The first start takes a few seconds longer than the following ones: Numba
translates the inner loop to machine code once and keeps the result. The page
says "warming up" during that time; a job you start meanwhile begins as soon
as the engine is ready.

## The tabs

| tab | what you do there |
|-----|-------------------|
| **Compress** | Drop one file. You get a `.pz` file to download, the size before and after, and a chart of what gzip, bzip2 and xz (and zstd and brotli, if their Python packages are installed) make of the same file. With *Check the result* ticked - the default - the file is only offered after it has been unpacked again and compared with the original. |
| **Unpack** | Drop a `.pz` file and download the original. The page shows what is inside the file before you start. |
| **Compare** | Drop several files. Every compressor runs on every file at its strongest setting, packing and unpacking; you get a table with all sizes in bytes and the time each took, a chart of the total sizes, and a chart of size against time (*Size and speed*), once for packing and once for unpacking. Every result is unpacked and compared with the original before it counts. Under *Archive programs* you can add the strongest compressors there are as separate programs - 7-Zip, zpaq, lrzip, bzip3 and zstd's long-range mode - if they are installed (see *The archive programs* below). Under *Model* you can choose another model than *Automatic* - one of your own, for example; then *Automatic* is measured beside it (unless you untick that), so you see at once whether your model pays off. |
| **Evolve** | Drop a handful of files of the kind you want to compress, say how many minutes the search may take, and start it. Under *What to do* you start a new search or continue one that is kept from before; *Population* is how many recipes the search keeps and breeds from (8 unless you change it). One chart shows the size of your samples with the best recipe found so far, a second one the population generation by generation: its best recipe, its average, and the range from its best to its worst. Below them are the population itself and the way from a starting model to the best recipe, change by change. At the end the best recipes are put to the test: your samples are compressed as files, with each of them and with what you would use otherwise (*Automatic* and the built-in models). Only a recipe that beats all of those is saved under the name you gave; then it can be chosen under *Compress → Options → Model*. The search itself is kept too: *Continue this search* goes on with it, see *Continuing a search* below. |
| **Models** | The built-in models and your own: what each is for, how fast it is on your computer, and what is inside it. Models can be saved as a file, deleted, and added from a file (for example `best.json` written by `puffinzip evolve`). *Benchmark* measures a model on files of your choice, with *Automatic* beside it; *Train further* lets the search go on from a model of your own. Below the models are the searches that can be continued, to continue or to delete. |
| **Files** | Everything the page currently keeps - what you gave it and what it made - to download or remove. |
| **Help** | The short version of this document. |

One job runs at a time; a second one waits for the first. Every job can be
stopped. A compression that is stopped leaves nothing behind; a search that is
stopped puts the best recipe it has found to the same test and keeps it if it
wins.

Every chart has a *Show as a table* button with the same numbers, and pointing
at a bar or at the line (or reaching it with the Tab key) shows the exact
value.

## What the numbers mean

- **Sizes are those of complete files**, in bytes, headers and check values
  included. "gzip" is the deflate method at level 9 as the zlib library writes
  it (a real `.gz` file is 12 bytes longer); bzip2 is level 9; xz is level 9
  "extreme"; zstd is levels 19 and 22; brotli is quality 11 with a 16 MiB
  window.
- **"x % smaller than the best of the others"** compares PuffinZip's file with
  the smallest file any of the other compressors produced. When another
  compressor wins, the page says so in the same words.
- **The Evolve tab shows two kinds of numbers.** While the search runs, the
  chart and the tiles show the search's own measure: the bytes a recipe needs
  for the content of your samples, plus what a model of your own adds to every
  file it compresses (the recipe travels inside the file, a few hundred
  bytes; a sample that is a piece of a larger file is charged its share). The
  number that decides comes at the end: your samples compressed as files, the
  way the Compress tab does it - with the three recipes that the search rates
  best, and with everything you could use instead: *Automatic* and each of the
  built-in models the search started from, or the model you chose under
  *Start from*. The two kinds of numbers can differ, in either direction,
  because the compressor does more than the search: Automatic picks the
  built-in model that suits each file best, files of up to 1 MB get a head
  start (a short built-in text that the model reads first; results list it as
  "primer"), and a file that no model makes smaller is stored as it is. Only a
  recipe that beats every alternative on the files is saved - and it is the
  one that does best on the files, which is not always the one the search
  rated best. The chart of the generations, the population and the way to the
  best recipe show what the search itself goes by: the content of your samples
  alone, without what a model of your own adds to every file.
- **Both are measured on your samples**, the same data the search learned
  from. On files it has not seen the gain is usually smaller. To find out what
  a new model is worth, compare it on other files of the same kind:
  *Compare → Options → Model*.
- **Speed.** PuffinZip handles roughly half a megabyte per second on one
  processor core (the small models `fast` and `tiny` about three times as
  much), and unpacking takes as long as compressing. Several cores share the
  work: the models that *Automatic* tries run side by side, and a file larger
  than 64 MiB is cut into blocks that are packed side by side - the result is
  the same byte for byte, whatever the number of cores.
  The page measures the speed of your computer when it starts and uses it for
  the "this will take about ..." estimates. The others are faster: when
  compressing, gzip and bzip2 20 to 30 times and xz about 5 times (brotli at
  its strongest setting hardly at all); when unpacking, all of them by a
  factor of about a hundred to a thousand, because PuffinZip has to make every
  prediction a second time (measured on a 4 MB text file, see
  [RESULTS.md](RESULTS.md)). The smaller file is paid for with time. The
  closest relatives among the archive programs, zpaq at `-m5` and lrzip, work
  the same way and are about as slow, in both directions.
- **Times in the Compare tab** are measured on this computer, with as many
  threads for every program as the page uses for PuffinZip (the number is in
  the caption of the chart). The *Size and speed* chart puts every compressor
  at its total time (across, on a scale where each step is ten times longer)
  and its total size (up and down; lower is better), so that you see which
  ones are small *and* fast. Every time includes reading the file and
  writing the result; for the archive programs also starting the program,
  which shows on small files only.

## The archive programs

<p align="center">
  <img src="assets/puffinzip-web-compare.png" alt="The Compare tab after comparing three files of this project with every compressor, the archive programs included: a bar chart of the total sizes, in which PuffinZip's is the shortest, and two charts of size against time, for compressing and for unpacking, in which PuffinZip is the lowest dot and one of the slowest" width="820">
</p>

The compressors that come with Python are not the strongest there are. The
page can compare PuffinZip with these programs as well, once they are
installed (on Pop!_OS, Ubuntu and Debian):

```bash
sudo apt install 7zip zpaq lrzip bzip3 zstd
```

(On older systems the 7-Zip package is called `p7zip-full`, and bzip3 may be
missing; leave out what `apt` cannot find.) The page notices a program
installed while it runs within half a minute. Each one runs at its strongest
setting:

| program | how it works | setting |
|---|---|---|
| 7-Zip LZMA2 | dictionary (LZ), like xz | `-mx=9`, dictionary as large as the file (64 to 256 MiB) |
| 7-Zip PPMd | context modelling (PPM) | `-m0=PPMd -mx=9` |
| bzip3 | block sorting (BWT) | the whole file in one block (up to 511 MiB) |
| zstd --long | dictionary (LZ), long range | `--ultra -22 --long=31` |
| lrzip | long-range matches, then ZPAQ | `-z -L 9` |
| zpaq -m4, -m5 | context mixing, like PuffinZip | `-m4`, `-m5` |

Each program gets a copy of the file called `data`, in a private folder that
is removed afterwards; it is started directly with a fixed list of arguments
(no shell, and no name or path from the page is ever handed to it). Its
archive is unpacked again and compared with the original byte for byte
before the size counts. If a program fails, the table says "failed" in its
place, what the program said is shown below the table, and the other results
still count.

## What a search can and cannot do

<p align="center">
  <img src="assets/puffinzip-web-evolve.png" alt="The Evolve tab after a search of three minutes on the source folders of this project, packed with tar: the tiles show what the samples take as compressed files with the new model and with Automatic, and a step chart shows the best size found so far over time" width="820">
</p>

The search keeps a *population* of recipes - at first the built-in ones. Again
and again it picks the better of two of them at random, changes it a little
(now and then it gives it models of a second one instead), and measures the
new recipe on your samples. If the new recipe beats the worst member of the
population, it takes that one's place. Every *population* new recipes make a
*generation*. At the end the search compresses your samples as files - with
its best three recipes, with *Automatic*, and with each built-in model it
started from - and saves the best recipe only if it beats all of the others.

Do not expect much from a short search on ordinary files. The built-in models
are themselves the result of long searches on text, source code and binary
data, so there is little left to find in minutes, and a model of your own has
to earn the bytes it adds to every file. Two measurements on the files of
this project, with the default settings:

| samples | search | by the search's own measure | as compressed files |
|---------|--------|-----------------------------|---------------------|
| the five largest Python files (77 to 156 KB each) | 1 minute | 0.04 % smaller than the best built-in model | 0.19 % *larger* than with Automatic: nothing saved |
| the six source folders, each packed with `tar` (0.1 to 1 MB) | 3 minutes | 0.46 % smaller | 0.44 % smaller than with Automatic: saved (0.61 % on the whole files) |

"Nothing better was found" is therefore a normal result, and an honest one.
What helps a search:

- **Larger files.** A model of your own costs a few hundred bytes per file,
  and the head start that small files get (the primer) already does part of
  what a fitted model would do.
- **Files of one unusual kind** - the logs of one program, one data format.
  The built-in models were made for the common cases; the further your files
  are from those, the more there is to find.
- **Time.** Every attempt compresses all samples once, so a search of minutes
  tries a few hundred recipes and a night tries tens of thousands.

The search looks for the smallest result and nothing else;
*Options → May become slower by up to* limits how much slower the new
model may be than the model the search starts from: the built-in model that
suits your samples best, unless you choose one under *Start from* (15 %
unless you change it). If you choose a starting model, the result has to
beat that model instead of Automatic and the built-in models - useful when
you want a better model that is as fast as `fast` or `tiny`.

A model of your own is stored inside every file it compresses (a few hundred
bytes), so such a file can be unpacked on any computer with the same version
of PuffinZip - the model does not have to be sent along.

Your models are kept in `~/.local/share/puffinzip/models` (on Windows in
`%LOCALAPPDATA%\puffinzip\models`, on macOS in
`~/Library/Application Support/puffinzip/models`), the searches that can be
continued next to them, in `searches`. `--data-dir FOLDER` or the environment
variable `PUFFINZIP_HOME` choose another place: the models are then in
`FOLDER/models`. They are ordinary text files and also work on the command
line: `puffinzip compress --recipe ~/.local/share/puffinzip/models/NAME.json FILE`.

## Continuing a search, and training a model further

Every search is kept when it ends: its population, its family tree and where
it stopped - never the content of your files. So a search of ten minutes
today can become a search of hours over the week.

- **With the same files it goes on exactly where it stopped**, as if it had
  never been stopped (with the same version of PuffinZip). Choose the search
  under *Evolve → What to do* - or press *Continue this search* when it ends,
  or *Continue* on the Models tab -, drop the same files (in any order) and
  press *Continue the search*. The charts go on, and so does the count of
  generations. That holds after *Stop* too: a recipe whose measurement was
  cut short is measured again first.
- **With other files it learns those.** It first measures its recipes on the
  new samples - sizes on the old ones say nothing about the new ones -, and
  the models it started from as well, which join it again: so it never ends
  worse than those. Then it goes on from there. The charts begin anew.
- **What stays as it was:** the models it started from (it still has to beat
  them), *May become slower by*, the random seed, and how the samples are cut
  from your files. The minutes and the population can be changed every time.
- **The model it saved.** A search that is continued also has to beat the
  model it saved before. If it does, the better model takes its place under
  the same name; if not, the old one stays. A model that you have changed or
  deleted since is left alone: a better result is then saved under a new name.
- **A new search under the name of a kept one** asks first - also when the
  kept one cannot be continued any more -, and then replaces the kept search
  (not the model that search saved). To keep both, give the new search
  another name.
- **Train further** (Models tab, for a model of your own) continues the search
  that made the model, if it is kept. Otherwise it prepares a new search that
  starts from the model, so that the result has to beat it.
- **Benchmark** (Models tab) opens the Compare tab with that model chosen and
  *Automatic* beside it: drop your files there to see what the model does for
  them.

Kept searches can be deleted on the Models tab; that does not touch the
models. A long search keeps a few megabytes: it remembers the recipes it has
tried (the last 250,000), so that it does not try one twice.

On the command line it is the same: `puffinzip evolve FOLDER` keeps its search
in `evolved/search.json` (next to `best.json`) and prints the command that
goes on with it, the same one with `--continue`. `--new` starts a new search
in its place, and `--population N` sets the population. Ctrl-C stops a search
the way *Stop* does. Files in the output folder are never used as samples,
so a search does not learn from its own results.

## Is it safe?

The page is a program on your own computer, not a website.

- **Nothing leaves the computer.** The program listens on the address
  `127.0.0.1`, which only programs on the same computer can reach, and the
  page loads nothing from the internet.
- **Only your browser may use it.** The link in the terminal carries a long
  random secret that is made anew at every start. The page keeps it in the
  browser's storage for exactly this address and sends it along with every
  request; without it the program gives out nothing but the empty page. Web
  sites that are open in the same browser cannot make it do anything, and
  neither can another program on this computer that the browser visits: no
  cookie is used, because a browser would hand a cookie to any of them.
- **A download link opens one file.** The Download buttons are ordinary links
  with a key that fits this one file and nothing else, so the secret itself
  never appears in an address or in the browser's list of downloads.
- **It reads only what you give it.** A file you drop on the page is copied
  into a private temporary folder; the program never opens a file because a
  request named its path. The folder is removed when the program stops, so
  download what you want to keep.
- **Compressed files are checked.** Every `.pz` file carries a check value,
  and a damaged file is reported when it is unpacked.

Two things to know if you are not the only one using the computer:

- **Several people logged in at the same time** (a shared server): start it
  with `puffinzip web --no-browser`, copy the printed link and paste it into
  the address bar of your browser. Do not click the link in the terminal: a
  click starts the browser with the link as an argument, and for that moment
  other logged-in users could read it in the list of running programs. For
  the same reason PuffinZip, when it opens the browser on its own, passes a
  key that works once and for two minutes instead of the secret. If someone
  else uses that key before your browser does, your page says it is not
  connected and the terminal prints a notice - stop PuffinZip and start it
  again as described here.
- **The files you gave the page** are in a temporary folder that only your
  user account can read, and they are gone when PuffinZip stops (see
  *Starting it* for the one exception).

`--host` makes the program listen on another address, so that the page can be
reached from other computers. The connection is not encrypted and the secret
in the link is all that protects it: do that only on a network you trust.

## Options

```
puffinzip web [--port 8765] [--no-browser] [--data-dir FOLDER] [--max-upload-mb 2048] [--host 127.0.0.1] [--verbose]
```

| option | meaning |
|--------|---------|
| `--port N` | The port to listen on. If it is taken, the next free one is used; `0` means any free port. |
| `--no-browser` | Only print the link; do not open a browser. |
| `--data-dir FOLDER` | Where PuffinZip keeps what it stores between runs: your own models, in `FOLDER/models`, and the searches that can be continued, in `FOLDER/searches`. |
| `--max-upload-mb MB` | The largest file the page accepts (2048 MiB unless you say otherwise). |
| `--host ADDRESS` | The address to listen on, see above. |
| `--verbose` | Print every request in the terminal. |

## If something does not work

| what you see | what to do |
|--------------|-----------|
| "This page is not connected to PuffinZip ..." | The page does not have the secret of the running program: it was opened without the complete link, or PuffinZip has been started again since (the link is new at every start). Open the complete link from the terminal, including everything after the question mark. Other tabs that show the same message then continue by themselves. |
| "The page cannot reach PuffinZip" | The program in the terminal has stopped. Start it again with `puffinzip web`. |
| "slow mode: Numba is missing" at the top | `pip install numba` inside the private environment, then start it again. Without Numba everything works, about a thousand times slower, and the search is switched off. |
| A `.pz` file is refused with "more than 65536 frames" or "more than 64 different models" | No file that PuffinZip writes has that many parts, or more than one model of its own, so the file is damaged or was made to waste your computer's time and memory. If it really was joined from very many compressed files, the command line can read it: `puffinzip decompress --max-frames 0 FILE`. |
| "Nothing better was found" after a search | That is the usual outcome for small files and short searches: the built-in models are themselves the result of long searches, and a model of your own has to earn the bytes it adds to every file. See *What a search can and cannot do*. |
| "A search called NAME is kept from before" | You started a new search under the name of a kept one. Continue the kept search (*What to do*), let the new search take its place, or give the new one another name. If the message adds that the kept search cannot be continued (its file is damaged, or was written by a newer version of PuffinZip), let the new search take its place. |
| "The search NAME cannot be continued: ..." | Its file is damaged, or was written by a newer version of PuffinZip. Delete it on the Models tab (your models are not affected) and start a new search. |
| A folder cannot be dropped | PuffinZip compresses single files. Make one file of the folder first: `tar -cf folder.tar folder`. |
| `puffinzip: command not found` | The private environment is not active in this terminal: `source .venv/bin/activate`. |

## For programmers

The server is [`puffinzip/webui.py`](../puffinzip/webui.py) (Python's standard
library only) and the page is the three files in
[`puffinzip/web/`](../puffinzip/web) (plain HTML, CSS and JavaScript, no build
step). The page talks to the server with a small JSON interface (`/api/state`,
`/api/files`, `/api/jobs`, `/api/models`, `/api/searches`), described at the top of
`webui.py` together with the rules for who may use it. Every request to
`/api/` carries the secret in the header `X-PuffinZip-Token`:

```bash
curl -H "X-PuffinZip-Token: SECRET" http://127.0.0.1:8765/api/state
```

Progress comes from `puffinzip.Meter`, which any program can use to watch a
compression from another thread. The tests are in
[`tests/test_pz_webui.py`](../tests/test_pz_webui.py).
