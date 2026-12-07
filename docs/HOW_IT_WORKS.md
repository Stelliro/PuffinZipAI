# How PuffinZip works

This guide assumes no background in data compression. It explains the one idea
the whole compressor is built on, why the first version of this project could
not get files below half their size, and what each part of the new compressor
does. The code lives in the [`puffinzip/`](../puffinzip) folder; file names in
`code font` point at the place where each idea is implemented.

Measured results are in [RESULTS.md](RESULTS.md). The exact file format is in
[FORMAT.md](FORMAT.md).

---

## 1. The one idea: compression is prediction

Try to guess the next letter:

    The quick brown fo_

You are almost certain it is `x`. Now try this one:

    q8#Zv!m2_

No idea. That difference *is* compression. Whatever you can predict does not
need to be written down in full, because the reader could have guessed it too.

Claude Shannon made this exact in 1948: if an event has probability `p`, the
cheapest possible way to write it down costs

    cost in bits = log2(1 / p)

| the predictor says the next bit is right with probability | cost of that bit |
|---:|---:|
| 50 % (a coin flip, no idea) | 1.000 bit |
| 90 % | 0.152 bit |
| 99 % | 0.0145 bit |
| 1 % (it was confidently wrong) | 6.64 bits |

So a hundred bits that are each predicted with 99 % confidence cost about one
and a half bits in total. And a confident wrong guess is expensive, which is
why a good predictor must also know *how sure* it is.

Every compressor is therefore two things:

1. a **predictor** that, before each piece of data, says how likely each
   possibility is, and
2. a **coder** that turns those probabilities into as few bits as possible.

Part 2 is a solved problem (section 3). All the difference between a weak
compressor and a strong one is in part 1. PuffinZip spends its effort there.

Two consequences worth knowing:

* **Random data cannot be compressed.** Nothing about it is predictable, so
  every bit costs one bit. Already-compressed files (zip, jpg, mp4) look
  random and will not shrink again. PuffinZip notices this and stores such
  data as it is, with a few bytes of overhead.
* **No compressor shrinks everything.** There are more possible files of 1000
  bytes than files shorter than 1000 bytes, so some inputs must grow. A good
  compressor makes the files people really have smaller, and the rest only a
  few bytes larger.

---

## 2. Why the first PuffinZipAI could not get below half

The original system (still in this repository under `puffinzip_ai/`) trained
agents to choose between a handful of methods: run-length encoding (RLE) in a
few variants, and pipelines of transforms such as BWT, move-to-front and
delta. Measured in real bytes on real files, the best of those methods gave:

| file | RLE | best pipeline | gzip | xz | new compressor |
|---|---:|---:|---:|---:|---:|
| Python source, 103 KB | 85.0 % | 76.8 % | 21.1 % | 19.2 % | 13.3 % |
| English text, 35 KB | 99.7 % | 100.3 % | 34.5 % | 32.6 % | 22.4 % |
| JSON, 8 KB | 96.1 % | 49.4 % | 18.7 % | 17.3 % | 11.8 % |
| JavaScript, 51 KB | 82.2 % | 81.1 % | 21.9 % | 20.9 % | 14.7 % |
| Markdown, 137 KB | 98.8 % | 99.6 % | 33.3 % | 29.4 % | 21.9 % |
| HTML, 37 KB | 73.2 % | 60.2 % | 17.2 % | 16.1 % | 10.4 % |

(compressed size as a percentage of the original; lower is better. The last
column is the compressor this guide describes.)

"It wasn't even getting half" was an accurate observation. The reasons are
structural, so no amount of training could have fixed them:

1. **Run-length encoding only shortens repeats of one character**
   (`aaaaaa` → `6a`). Real files hardly contain such runs. Their redundancy
   is of a different kind: words that come back, syntax, fields that follow
   a pattern.
2. **Transforms rearrange data; they do not shrink it.** BWT, move-to-front
   and delta coding make data *more predictable* (many small numbers, many
   repeats). Something then has to turn "more predictable" into "fewer
   bits". That something is an entropy coder (section 3), and the pipelines
   did not have one.
3. **The agents could only pick a method for a whole input.** Choosing among
   five methods can never be better than the best of the five.
4. **The training data hid the problem.** The benchmark strings were
   synthetic and full of long runs of digits, which is the one case where RLE
   shines (0.1 % on those, 85 % on real source code).

What was right about the original project, and is kept: describing a
compression method as a *recipe*, improving recipes by *evolution*, and
judging everything against real compressors on a *gold standard* benchmark.
The new compressor keeps all three and replaces the part underneath.

---

## 3. Turning predictions into bits: arithmetic coding

How can a bit cost 0.0145 bits? You cannot write a fraction of a bit, but you
can let many predictions share the output. Arithmetic coding does it like
this.

Picture the number line from 0 to 1. To encode a bit, split the current range
in two parts whose sizes match the prediction, and keep the part that belongs
to the bit that really occurred. Then repeat inside that part.

Example: the predictor says "80 % chance of a 1" three times, and the bits are
1, 1, 0.

    start          [0.000, 1.000)
    bit 1 (80 %)   [0.000, 0.800)     keep the lower 80 %
    bit 1 (80 %)   [0.000, 0.640)     keep the lower 80 % of that
    bit 0 (20 %)   [0.512, 0.640)     keep the upper 20 % of that

Any number inside the final range identifies the three bits, for example
0.5625, which is `0.1001` in binary. Likely bits shrink the range a little
and cost little; unlikely bits shrink it a lot. The final width is
0.8 × 0.8 × 0.2 = 0.128, and writing down a number that precise takes
log2(1 / 0.128) ≈ 2.97 bits: exactly Shannon's cost.

The decoder plays the same game in reverse. It has the number, asks the *same
predictor* for the same 80 %, sees in which part the number lies, and so
learns the bit. This is the key requirement of the whole design: **the decoder
must be able to make exactly the same predictions as the encoder**, so a
prediction may only depend on data that has already been decoded.

In the code (`kernel.py`) the range is kept as two 48-bit integers, and
probabilities are 16-bit integers. Whenever the top bytes of both ends agree,
that byte is final and is written out. The loss compared with the theoretical
minimum is far below 0.1 %.

---

## 4. The predictor

PuffinZip predicts **one bit at a time**: for every bit of the file it
produces a probability that the bit is a 1. Working with bits keeps each
prediction a single number and lets every part of the model be small and
fast. A byte is eight predictions in a row, each one knowing the bits of the
byte seen so far.

The method is called *context mixing*. It has three layers.

### 4.1 Context models: "what happened the last time things looked like this?"

A *context* is some part of what came before. The simplest useful one is the
previous byte: after `q`, the next letter is very likely `u`. A context model
keeps a table that answers "in this context, which bits followed before?"

PuffinZip runs many such models side by side, each looking at the past
through a different window:

* the last 1, 2, 3, 4, 6 ... bytes (called order-1, order-2, ...): long
  contexts are rare but very precise when they match;
* the current word, and the word before it: text is made of words;
* bytes with gaps between them (for example the bytes 2 and 3 positions
  back, or 4 and 8 back): binary data has fields at fixed distances;
* the column in the current line and the byte directly above: tables,
  listings and images are two-dimensional;
* and others, listed in `recipe.py`.

For each context the table stores one byte, a *bit-history state*. It
summarises which bits were seen in that context: roughly how many zeros and
ones, and which came last (243 possible states, generated in `tables.py`). A
second small table, which is learned while compressing, turns each state into
a probability. This matters because the right probability for "seen 3 ones
and no zeros" depends on the data: in some files that means 99 %, in others
70 %. The model measures it instead of assuming it.

Contexts are turned into table positions by hashing. Each slot carries a
check value so that two different contexts landing on the same slot are
usually noticed.

### 4.2 The mixer: a small neural network that learns as it goes

Now there are a dozen or more predictions for the same bit, and they
disagree. Which one should be trusted? That depends on the file and even on
the place within the file. The mixer learns it.

Each prediction `p` is first *stretched*: `stretch(p) = ln(p / (1 - p))`.
That turns probabilities into numbers where confident predictions are large
(99 % → +4.6, 50 % → 0, 1 % → −4.6). The mixer computes a weighted sum and
squashes it back into a probability:

    p_final = squash( w1·stretch(p1) + w2·stretch(p2) + ... )
    squash(x) = 1 / (1 + e^-x)

After the real bit is known, every weight is nudged in the direction that
would have made the prediction better:

    w_i  +=  rate × (bit − p_final) × stretch(p_i)

This is a one-neuron neural network trained by gradient descent, on the very
file being compressed, one bit at a time. Models that are right gain weight;
models that are wrong lose it. The decoder performs the same updates, so
nothing about the weights has to be stored in the file.

PuffinZip does not use one set of weights but several, chosen by small
contexts (for example: which bit of the byte is being predicted, whether a
long repeat is currently being followed, how many models recognise the
current situation). Several such mixers run in parallel and a second, final
mixer combines their outputs. This two-layer arrangement was worth about 2 %
in experiments.

### 4.3 Second opinions: probability refinement

The mixer's output passes through one or more refinement stages (called APM
or SSE). Each is a table indexed by a small context and by the probability
itself. It learns corrections such as "when the model says 90 % in this
context, it is really 96 %". Worth just under 1 %.

### 4.4 The match model: long repeats

One more predictor looks for the longest earlier occurrence of the bytes just
seen and predicts that history repeats itself: the next byte will be the one
that followed last time. The longer the match, the more confident it is. This
handles long repeated passages that are beyond the reach of the fixed-length
contexts.

### 4.5 Putting it together

For every bit:

1. each context model looks up its state and gives a probability;
2. the mixers combine them;
3. the refinement stages adjust the result;
4. the arithmetic coder spends `log2(1/p)` bits on the real bit;
5. every table and weight involved is updated with the real bit.

The decoder does exactly the same five steps, which is why decompression
takes as long as compression. That is the price of this family of
compressors (section 8).

---

## 5. Recipes: the model is data, not code

Which contexts to use is the most important design decision, and the right
answer differs between English text, source code, executables and images. So
in PuffinZip the list of models is not written into the program. It is a
*recipe*: a small piece of data that the kernel interprets.

```json
{
  "models": [
    {"ctx": [], "direct": true},
    {"ctx": [["byte", 1]], "direct": true},
    {"ctx": [["byte", 1], ["byte", 2]]},
    {"ctx": [["word"], ["byte", 1]]},
    {"ctx": [["col"], ["above", 0]]}
  ],
  "match": [{"minlen": 6}],
  "mixers": [{"ctx": [], "bit": "c0"}, {"ctx": [["byte", 1]], "bit": "none"}],
  "apms": [{"ctx": [["byte", 1]], "weight": 4}],
  "mix_weight": 12
}
```

Read it as: five context models (no context, the previous byte, the previous
two bytes, the current word, the position in the line together with the byte
above), one match model, two mixers and one refinement stage.

    python -m puffinzip show              # list the built-in recipes
    python -m puffinzip show text-prose   # print one of them

The built-in recipes are called *presets*. Four of them were designed by the
search that the next section describes:

| preset | typically wins on |
|---|---|
| `text-code` | source code, HTML and XML, configuration files, logs, tables written as text |
| `text-prose` | books, articles, notes: text in a natural language |
| `binary-large` | executables, databases, tables of numbers, images |
| `binary-small` | small programs and libraries, bytecode (up to about 100 KB) |

Two small hand-written presets, `fast` and `tiny`, trade compression for
speed and memory and are only used on request.

You do not have to choose. By default the compressor tries the presets that
suit the input (on all of it when it is small, on a sample otherwise) and
keeps whichever produces the fewest bytes. The names `text` and `binary`
restrict that choice to one group.

A custom recipe is stored inside the compressed file, so a file compressed
with any recipe can always be decompressed without extra files. That costs
100 to 300 bytes per file (a built-in preset is stored as a single number),
which is why custom recipes pay off on files of some size, not on tiny ones.

---

## 6. Evolution: letting the computer design the model

Because a recipe is data, a program can change it and see what happens. This
is the part of the original PuffinZipAI idea that works well, once the score
is honest:

1. start from the current best recipes: they are the first *population*
   (8 recipes, unless you choose another number);
2. pick the better of two of them at random and make a changed copy: add a
   context model, remove one, change which bytes a model looks at, change a
   mixer, a table size, a learning rate, or combine parts of two good
   recipes;
3. compress a set of sample files with it and count the **real output
   bytes**;
4. if the total is smaller than that of the worst member of the population,
   the new recipe takes that one's place; otherwise it is dropped;
5. repeat for as long as you like. Every *population* new recipes make one
   *generation*.

Details that keep the search honest and useful (`evolve.py`):

* The score is the number of bytes actually produced. There is no proxy
  measure that could be gamed.
* Bigger models are slower, so the score includes a small penalty for model
  size, and there is a hard limit. Otherwise evolution would simply keep
  adding models.
* A candidate that falls hopelessly behind (by more than 3 % of the best
  recipe's total size) is abandoned before its measurement is finished.
  A sample that no recipe can shrink, a JPEG photo for example, counts with
  its full size for every candidate, so it does not disturb the comparison.
* With `--balance` every sample file has the same influence on the score,
  whatever its size and however well it compresses. Without it the largest
  and least compressible files decide everything. The sizes the search
  prints are real bytes in both cases.
* The search remembers where each member of the population came from, so it
  can show the way from a starting recipe to the best one, change by change.
* It keeps its whole state in a small file, `search.json`: the population,
  that family tree, the state of its random numbers, which recipes it has
  tried and which ones it was measuring when it was stopped - never the
  content of your files. `--continue` goes on from there. With the same
  sample files (and the same version of PuffinZip) it goes on exactly where
  it stopped, also after Ctrl-C: a recipe whose measurement was cut short is
  measured again first. With other files it first measures its recipes on
  those, together with the recipes it started from, which join the
  population again - on new files a starting recipe may well beat
  everything the search found for the old ones. So a search can grow from
  minutes to days, a piece at a time.

### What the search found

The four evolved presets came out of runs of 20 to 55 minutes each on a
four-core machine. Each run started from a recipe written by hand and tried
between 170 and 1,400 changed recipes. Some of the changes that survived:

* a second match model that waits for long repeats (12 bytes or more) next
  to the one that reacts to short ones;
* mixer weights chosen by what the match model expects next, and by the kind
  of the last two characters (letter, digit, space, punctuation);
* contexts nobody had written down, such as "the word before this one,
  together with the column in the line";
* higher counting limits for contexts that are very stable and lower limits
  for the others, so each model adapts at its own speed;
* a learning rate for the mixer that starts high and then falls.

No single change is worth much. Together they made the output about 3 %
smaller than the hand-written starting points on large files that the search
had never seen, and about 1 % smaller on small ones.

### Checking the result on files the search never saw

A search will happily learn the quirks of the files it is scored on. A
recipe that is 2 % better on its training files may be 1 % worse on yours.
So three separate sets of files were used:

1. a **training set**, which the search is scored on;
2. a **validation set** of other files, used to decide which of the
   recipes coming out of the searches to keep;
3. the public **benchmark sets**, which are only used to report results.

The validation set changed the plan twice. The first idea was "one model for
small files, one for large files". Validation showed something else: the
recipe evolved on large pieces of many kinds of text also beat the
small-file recipe on most small files, while a recipe evolved on books beat
both on natural language of any size. So the text presets are split by kind
of text, not by size. Validation also showed that the search had made a few
tables smaller than is good for files much larger than its training pieces;
those were set back to full size.

[RESULTS.md](RESULTS.md) has the numbers.

You can run it on your own data:

    python -m puffinzip evolve folder_with_typical_files --minutes 30
    python -m puffinzip evolve folder_with_typical_files --minutes 30 --continue
    python -m puffinzip compress --recipe evolved/best.json somefile

(the second line gives the same search 30 minutes more - the first one
prints it when it ends; `--population 16` lets it follow more paths at once,
and needs a longer search to pay off).

If your files are all of one kind (logs of one program, one sensor format,
one game's save files), a recipe evolved for them will usually beat the
general presets.

The same search runs behind the *Evolve* tab of the page that `puffinzip web`
opens in your browser ([PUFFINZIP_WEB.md](PUFFINZIP_WEB.md)): drop a few
typical files, say how many minutes it may take, and watch a chart of the
best size found so far and one of the population, generation by generation.
The model it finds is kept and can be chosen whenever you compress a file;
the search is kept as well, so it can be continued later.

---

## 7. Three helpers the encoder decides about

These are decided once per file by the encoder, which is allowed to look at
the whole input first. The decision is written into the file header, so the
decoder just follows it. Each one is kept only if a trial shows that the
output really gets smaller: on the whole input when it is small, on a sample
of it otherwise. (`--effort 0` skips the trials and goes by rules of thumb.)

**Record detection (2-D mode).** Images and tables of fixed-size records
repeat with a fixed period: the pixel above is `width` bytes back. The
encoder measures, for every distance at once, how often a byte equals the
byte that far back (`analysis.py`). If one distance stands out, it is
recorded as the record length, and the "column" and "byte above" contexts
then refer to records instead of text lines. The same recipe becomes a 2-D
model. On the scanned-fax image in the Canterbury benchmark (`ptt5`) this is
the difference between 42,564 bytes, which loses to xz, and 27,342 bytes,
which beats xz by almost a third.

**The x86 filter.** Machine code contains many `CALL` instructions that
store the *distance* to their target. Ten calls to one function from ten
places have ten different byte patterns. The filter replaces distances by
absolute addresses, so they become identical and predictable. The decoder
undoes it exactly (`filters.py` explains why this is always reversible). On
`ooffice`, a program library in the Silesia benchmark, it makes the output
13 % smaller.

**The primer.** A model that starts with empty tables knows nothing, so the
first kilobytes of every file compress poorly, and small files are all
"first kilobytes". For inputs up to 1 MiB the model therefore first reads a
built-in 36 KB text containing typical English, other languages, source
code in several programming languages, and common data formats
(`primer.py`). Nothing is output for it. Encoder and decoder both do this,
so both start with the same experience. The 96-byte sentence "Please
remember to bring the signed forms to the meeting on Thursday afternoon at
half past two." shrinks to 35 bytes instead of 73 (gzip makes it 95 bytes
and xz 148: longer than the original), and text files of 5 to 20 KB get
about 13 % smaller on average. The price is time: reading the primer takes
about a tenth of a second, however small the file is.

---

## 8. What it costs

Context mixing buys compression with computing time.

| | PuffinZip | zpaq -m5 | xz -9e | zstd -22 |
|---|---|---|---|---|
| compress speed | 0.3-0.6 MB/s per core | 0.25-0.6 MB/s | 0.8-4 MB/s | 0.8-2.6 MB/s |
| decompress speed | 0.3-0.6 MB/s per core | 0.25-0.6 MB/s | 50-300 MB/s | 500-2000 MB/s |
| memory | up to 512 MiB by default, the same to decompress | up to about 1 GiB, the same to decompress | 65 MiB to decompress | up to 128 MiB to decompress |

(measured on one core of a 2.7 GHz server processor with the 17 benchmark
files of 1 MB and more; details in [RESULTS.md](RESULTS.md), section 4.
Small files take longer per byte, because several models are tried: about a
third of a second for a 10 KB file.) zpaq at its strongest method is the
closest relative among the archive programs: it also mixes the predictions
of many models, and it is about as slow in both directions. Its output is
larger than PuffinZip's on 38 of the 45 benchmark files (1.1 % for all of
them together) and a little smaller on the other seven: the four largest
English texts, two medical images and a database ([RESULTS.md](RESULTS.md),
sections 1 and 3).

* The two hand-written presets are quicker: `fast` runs at about 1.2 MB/s
  and `tiny` at about 1.5 MB/s with only 4 MiB of memory, for outputs 4 %
  and 12 % larger than the default on a 4 MB text.
* Several processor cores work at once (`--threads`; by default as many as
  the memory allows). The models that the automatic choice tries (section 5)
  run side by side, and the final run of the most likely winner starts
  before the trials are over; if another model wins after all, that run is
  stopped. Files larger than 64 MiB are split into blocks that are
  compressed independently, one per core. None of this changes the result:
  the same file gives exactly the same bytes with one thread or with
  sixteen, on any computer.
* Smaller blocks (`--block-mb 16`) let more cores work on one large file,
  but every block starts learning from scratch. On six large files of one
  kind each (43 to 107 MB: C headers, Python sources, three programs, a tar
  of two Python installations) 16 MiB blocks made the result 3 % larger on
  average, and 9 % larger where distant parts of a file repeat each other
  (the tar). A mix of unrelated files can come out a little smaller, because
  each part gets the model that suits it. So 64 MiB is the default, and
  `--block-mb 16` is there for when time matters more than size. Bigger
  blocks work the other way: enwik8 (100 MB) in one block instead of two
  comes out 1.2 % smaller, but then only one core can work on it.
* The speed above needs [Numba](https://numba.pydata.org), which compiles the
  kernel to machine code (`pip install numba`). Without it the same code runs
  in plain Python, about a thousand times slower. Given the same options it
  produces exactly the same bytes, and each version reads the other's files.
  One default differs: without Numba the primer (section 7) is off unless you
  ask for it, because merely reading it would take several seconds.
* It runs on the processor only. A graphics card would not help: every bit
  is predicted from everything that came before it, so the work is one long
  chain of small steps that cannot be done side by side, the opposite of
  what graphics cards are good at. What can run side by side does, each on
  its own processor core: the blocks of a large file, the models tried for
  each block, and the candidates of an evolution search.
* Because runs are long, they are easy to stop: Ctrl-C ends the program
  within a moment and removes what it had written so far. An output file gets
  its final name only when it is complete (while it is being written it is
  called `NAME.part`), so half a file can never be mistaken for a finished
  one. (Only if the program is killed the hard way, or the power fails, can
  a `NAME.part` file stay behind; it is safe to delete.) An evolution search
  (section 6) that is stopped keeps the best recipe it has found.

Use PuffinZip when size matters more than time: archives, backups you rarely
read, sending something over a slow link, or simply to see how far prediction
can go. Use zstd or xz when you need speed.

---

## 9. Honest limits

* It does not compress what is already compressed or encrypted.
* It is much slower than the standard tools, in both directions.
* The decompressor needs as much memory as the compressor used.
* Every block builds its model before it decodes anything, so decoding time
  is not simply proportional to the size of the output. PuffinZip itself
  never writes blocks smaller than 4 KiB (except the last one), but a file
  made by someone else could consist of thousands of tiny blocks and take
  very long to decode. Memory is capped (`--memory-mb`), and so are the
  number of blocks (65,536) and the number of different models a file may
  bring along (64). `--max-frames N` raises the first limit and
  `--max-frames 0` lifts both. But put a time limit around the decoder if
  you ever run it automatically on files from strangers.
* Damage is noticed, with two footnotes. Every block carries a check value
  (the CRC-32 of its original content), and the decompressor compares it:
  of all the ways a file can get damaged, about one in four billion would go
  unnoticed. First footnote: a file made of several blocks (larger than
  64 MiB) that is cut off exactly at the border between two blocks looks
  like a complete, shorter file. Second: you can save 2 to 3 bytes on very
  small files with a shorter check (`--checksum auto`), but then about one
  damaged file in 256 or in 65,536 slips through, and you have to tell the
  decompressor to accept it (`--min-check`).
* There are stronger compressors of the same family (PAQ8, cmix). They use
  hundreds of models and are 10 to 1000 times slower still.
* The format is new and has one implementation. For anything precious keep
  a copy in a standard format until you trust it.

---

## 10. Where the ideas come from

None of the fundamental ideas here are new, and none of the code is copied:
everything in `puffinzip/` was written for this project from the published
descriptions of these techniques.

* **Information theory, cost = log2(1/p):** Claude Shannon, 1948.
* **Arithmetic coding:** Jorma Rissanen and Richard Pasco (1976); practical
  forms by G. N. N. Martin (1979) and Witten, Neal and Cleary (1987).
* **Context modelling (PPM):** John Cleary and Ian Witten (1984).
* **Context mixing, bit-history states, logistic mixing, match models, the
  overall architecture of predicting bits and mixing many models:** Matt
  Mahoney's PAQ series (from 2002), in particular the compact `lpaq1`
  (2007), and his ZPAQ format, which also describes its model as data
  stored in the archive. Mahoney's book *Data Compression Explained* is the
  best free introduction to all of this.
* **Sparse contexts:** Serge Osnach (PAQ3N).
* **Secondary estimation (APM/SSE):** Charles Bloom (PPMZ) and Dmitry
  Shkarin (PPMd, PPMonstr).
* **Analysis of mixing:** Christopher Mattern; Byron Knoll and Nando de
  Freitas ("A Machine Learning Perspective on Predictive Coding with PAQ8",
  2012); Knoll's `cmix`.
* **The E8/E9 transform for x86 code:** used in many compressors (LZX,
  7-Zip's BCJ filters by Igor Pavlov, PAQ).
* **Giving the compressor prior knowledge:** Brotli's built-in dictionary
  (Jyrki Alakuijala and Zoltán Szabadka) and zstd's dictionaries (Yann
  Collet). PuffinZip's primer is the same idea expressed as "experience"
  for a learning model instead of a dictionary.

What is specific to PuffinZip: the recipe-driven kernel in which contexts,
mixers and refinement stages are all data; the evolutionary search over
recipes scored by real output bytes; detecting record lengths in the encoder
and handing them to the model through the header; the primer; and an
implementation whose compiled and pure-Python versions produce identical
bytes.

---

## 11. Glossary

**bit / byte** A bit is a 0 or a 1. A byte is 8 bits (a number from 0 to 255).

**bits per byte (bpb)** Compressed size × 8 / original size. Plain data is 8;
English text compresses to about 2 with good compressors.

**context** The part of the already-seen data that a model looks at to make
its prediction.

**order-N** A context made of the last N bytes.

**hash table** A table indexed by a scrambled number computed from the
context, so that huge numbers of possible contexts fit into limited memory.

**entropy coder** The part that turns probabilities into bits (here:
arithmetic coding).

**mixer** The small neural network that combines the models' predictions.

**APM / SSE** A refinement stage that corrects the mixer's probability.

**recipe / preset** The description of which models to run. Presets are the
recipes built into the program.

**frame** One independently compressed block inside a `.pz` file.

**round trip** Compressing and decompressing again. A compressor is only
correct if the round trip returns exactly the original bytes, always.
