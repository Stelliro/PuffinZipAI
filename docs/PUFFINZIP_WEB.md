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
| **Compare** | Drop several files. Every compressor runs on every file at its strongest setting; you get a table with all sizes in bytes and a chart of the totals. Each PuffinZip result is unpacked and compared with the original before it counts. |
| **Evolve** | Drop a handful of files of the kind you want to compress, say how many minutes the search may take, and start it. A chart shows the size of your samples with the best recipe found so far. At the end the best recipes are put to the test: your samples are compressed as files, with each of them and with what you would use otherwise (*Automatic* and the built-in models). Only a recipe that beats all of those is saved under the name you gave; then it can be chosen under *Compress → Options → Model*. |
| **Models** | The built-in models and your own: what each is for, how fast it is on your computer, and what is inside it. Models can be saved as a file, deleted, and added from a file (for example `best.json` written by `puffinzip evolve`). |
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
  rated best.
- **Both are measured on your samples**, the same data the search learned
  from. On files it has not seen the gain is usually smaller. To find out what
  a new model is worth, compare it on other files of the same kind:
  *Compare → Options → Model*.
- **Speed.** PuffinZip handles roughly half a megabyte per second on one
  processor core (the small models `fast` and `tiny` about three times as
  much), and unpacking takes as long as compressing. The page measures the
  speed of your computer when it starts and uses it for the "this will take
  about ..." estimates. The others are faster: when compressing, gzip and
  bzip2 20 to 30 times and xz about 5 times (brotli at its strongest setting
  hardly at all); when unpacking, all of them by a factor of about a hundred
  to a thousand, because PuffinZip has to make every prediction a second time
  (measured on a 4 MB text file, see [RESULTS.md](RESULTS.md)). The smaller
  file is paid for with time.

## What a search can and cannot do

<p align="center">
  <img src="assets/puffinzip-web-evolve.png" alt="The Evolve tab after a search of three minutes on the source folders of this project, packed with tar: the tiles show what the samples take as compressed files with the new model and with Automatic, and a step chart shows the best size found so far over time" width="820">
</p>

The search changes the built-in recipes a little at random, measures every
change on your samples, and keeps what makes them smaller. At the end it
compresses your samples as files - with its best three recipes, with
*Automatic*, and with each built-in model it started from - and saves the
best recipe only if it beats all of the others.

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
`~/Library/Application Support/puffinzip/models`). `--data-dir FOLDER` or the
environment variable `PUFFINZIP_HOME` choose another place: the models are
then in `FOLDER/models`. They are ordinary text files and also work on the
command line:
`puffinzip compress --recipe ~/.local/share/puffinzip/models/NAME.json FILE`.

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
| `--data-dir FOLDER` | Where PuffinZip keeps what it stores between runs: your own models, in `FOLDER/models`. |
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
| A folder cannot be dropped | PuffinZip compresses single files. Make one file of the folder first: `tar -cf folder.tar folder`. |
| `puffinzip: command not found` | The private environment is not active in this terminal: `source .venv/bin/activate`. |

## For programmers

The server is [`puffinzip/webui.py`](../puffinzip/webui.py) (Python's standard
library only) and the page is the three files in
[`puffinzip/web/`](../puffinzip/web) (plain HTML, CSS and JavaScript, no build
step). The page talks to the server with a small JSON interface (`/api/state`,
`/api/files`, `/api/jobs`, `/api/models`), described at the top of
`webui.py` together with the rules for who may use it. Every request to
`/api/` carries the secret in the header `X-PuffinZip-Token`:

```bash
curl -H "X-PuffinZip-Token: SECRET" http://127.0.0.1:8765/api/state
```

Progress comes from `puffinzip.Meter`, which any program can use to watch a
compression from another thread. The tests are in
[`tests/test_pz_webui.py`](../tests/test_pz_webui.py).
