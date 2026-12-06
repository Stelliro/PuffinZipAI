# Results

Everything in this document was measured, not estimated. The rules:

* A size is the length in bytes of the complete compressed output, with
  headers and checksums, for PuffinZip and for every other program.
* Every PuffinZip result was decompressed again and compared with the
  original. A size only counts if the round trip is exact.
* The other programs are the real libraries at strong settings:
  `gzip -9` (zlib level 9), `bzip2 -9`, `xz -9e`, `zstd --ultra -22` and
  `brotli` quality 11 with a 16 MiB window.
* PuffinZip ran with its default settings (`python -m puffinzip compress
  FILE`): automatic choice of model, 512 MiB of model memory, 64 MiB blocks.

How the compressor works is explained in [HOW_IT_WORKS.md](HOW_IT_WORKS.md).

---

## 1. The short version

Five public benchmark sets, 45 files, 329 MB. PuffinZip's output is smaller
than that of every other program on **all 45 files**. (One file is in two of
the sets, so there are 44 different ones.)

Compressed size in bytes:

| benchmark set | files | original | gzip -9 | bzip2 -9 | xz -9e | zstd -22 | brotli 11 | **PuffinZip** | smaller than every other on |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Canterbury | 11 | 2,810,784 | 727,820 | 542,710 | 493,080 | 516,237 | 490,662 | **339,959** | 11 of 11 files |
| Calgary | 18 | 3,251,493 | 1,059,661 | 866,501 | 883,752 | 920,862 | 856,672 | **668,783** | 18 of 18 files |
| Large Canterbury | 3 | 11,159,482 | 3,199,012 | 2,586,222 | 2,556,712 | 2,547,395 | 2,502,110 | **2,134,903** | 3 of 3 files |
| Silesia | 12 | 211,938,580 | 67,643,273 | 54,506,769 | 48,456,004 | 52,364,062 | 49,564,563 | **38,352,612** | 12 of 12 files |
| enwik8 | 1 | 100,000,000 | 36,475,792 | 29,008,758 | 24,831,648 | 25,270,067 | 25,742,001 | **19,788,954** | 1 of 1 files |

The same as a percentage of the original size (lower is better):

| benchmark set | gzip -9 | bzip2 -9 | xz -9e | zstd -22 | brotli 11 | **PuffinZip** | saving against the best other |
|---|---:|---:|---:|---:|---:|---:|---:|
| Canterbury | 25.9 % | 19.3 % | 17.5 % | 18.4 % | 17.5 % | **12.1 %** | 30.7 % smaller |
| Calgary | 32.6 % | 26.6 % | 27.2 % | 28.3 % | 26.3 % | **20.6 %** | 21.9 % smaller |
| Large Canterbury | 28.7 % | 23.2 % | 22.9 % | 22.8 % | 22.4 % | **19.1 %** | 14.7 % smaller |
| Silesia | 31.9 % | 25.7 % | 22.9 % | 24.7 % | 23.4 % | **18.1 %** | 20.9 % smaller |
| enwik8 | 36.5 % | 29.0 % | 24.8 % | 25.3 % | 25.7 % | **19.8 %** | 20.3 % smaller |

The price is time: PuffinZip handles about half a megabyte per second per
processor core, in both directions (section 4).

---

## 2. Before and after

The starting point of this work was the observation that the original
PuffinZipAI "wasn't even getting half". Here are its methods, two standard
tools and the new compressor on six ordinary files (compressed size as a
percentage of the original):

| file | RLE | best pipeline of the original system | gzip -9 | xz -9e | **PuffinZip** |
|---|---:|---:|---:|---:|---:|
| Python source, 103 KB | 85.0 % | 76.8 % | 21.1 % | 19.2 % | **13.3 %** |
| English text, 35 KB | 99.7 % | 100.3 % | 34.5 % | 32.6 % | **22.4 %** |
| JSON, 8 KB | 96.1 % | 49.4 % | 18.7 % | 17.3 % | **11.8 %** |
| JavaScript, 51 KB | 82.2 % | 81.1 % | 21.9 % | 20.9 % | **14.7 %** |
| Markdown, 137 KB | 98.8 % | 99.6 % | 33.3 % | 29.4 % | **21.9 %** |
| HTML, 37 KB | 73.2 % | 60.2 % | 17.2 % | 16.1 % | **10.4 %** |

Section 2 of [HOW_IT_WORKS.md](HOW_IT_WORKS.md) explains why the original
methods could not do better, whatever the training.

---

## 3. File by file

The column "model" shows which built-in model the automatic choice picked.
The best of the other programs is in *italics*; "vs best other" compares
PuffinZip with it.

### Canterbury corpus

| file | original | gzip -9 | bzip2 -9 | xz -9e | zstd -22 | brotli 11 | **PuffinZip** | vs best other | model |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| alice29.txt | 152,089 | 54,170 | *43,202* | 48,528 | 49,211 | 46,487 | **35,339** | -18.2 % | text-prose |
| asyoulik.txt | 125,179 | 48,778 | *39,569* | 44,592 | 45,137 | 42,712 | **33,190** | -16.1 % | text-prose |
| cp.html | 24,603 | 7,940 | 7,624 | 7,652 | 7,713 | *6,894* | **5,777** | -16.2 % | text-code |
| fields.c | 11,150 | 3,115 | 3,039 | 3,032 | 3,015 | *2,717* | **2,063** | -24.1 % | text-code |
| grammar.lsp | 3,721 | 1,222 | 1,283 | 1,292 | 1,211 | *1,124* | **858** | -23.7 % | text-code |
| kennedy.xls | 1,029,744 | 207,029 | 130,280 | *51,868* | 64,814 | 61,498 | **16,075** | -69.0 % | binary-large |
| lcet10.txt | 426,754 | 144,439 | *107,706* | 119,488 | 121,336 | 113,416 | **85,489** | -20.6 % | text-prose |
| plrabn12.txt | 481,861 | 194,332 | *145,577* | 165,456 | 167,438 | 163,267 | **124,298** | -14.6 % | text-prose |
| ptt5 | 513,216 | 52,221 | 49,759 | *39,860* | 43,537 | 40,939 | **27,342** | -31.4 % | binary-large |
| sum | 38,240 | 12,838 | 12,909 | *9,500* | 11,101 | 10,144 | **8,325** | -12.4 % | binary-small |
| xargs.1 | 4,227 | 1,736 | 1,762 | 1,812 | 1,724 | *1,464* | **1,203** | -17.8 % | text-prose |
| **total** | 2,810,784 | 727,820 | 542,710 | 493,080 | 516,237 | 490,662 | **339,959** | -30.7 % |  |

`kennedy.xls` shows that the automatic choice is not always the best one.
It is made on a sample of the file, and here the sample suggested treating
the spreadsheet as a table of 13-byte records. `--effort 2` tries every
option on the whole file instead and gets 14,641 bytes. With effort 2 the
totals of the Canterbury, Calgary and Large sets become 337,839, 667,376 and
2,128,631 bytes, which is 0.2 to 0.6 % smaller, for three to five times the
compression time (decompression is not affected).

### Calgary corpus

| file | original | gzip -9 | bzip2 -9 | xz -9e | zstd -22 | brotli 11 | **PuffinZip** | vs best other | model |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| bib | 111,261 | 35,071 | *27,467* | 30,604 | 31,924 | 28,380 | **21,178** | -22.9 % | text-code |
| book1 | 768,771 | 312,486 | *232,598* | 261,376 | 264,765 | 256,323 | **195,809** | -15.8 % | text-prose |
| book2 | 610,856 | 206,135 | *157,443* | 169,864 | 173,849 | 165,262 | **125,855** | -20.1 % | text-prose |
| geo | 102,400 | 68,361 | 56,921 | 53,168 | 63,051 | *52,915* | **44,769** | -15.4 % | binary-small |
| news | 377,109 | 144,480 | 118,600 | 118,908 | 122,693 | *112,968* | **92,334** | -18.3 % | text-code |
| obj1 | 21,504 | 10,317 | 10,787 | 9,456 | 9,828 | *9,341* | **8,035** | -14.0 % | binary-small |
| obj2 | 246,814 | 81,015 | 76,441 | *61,456* | 70,213 | 65,203 | **52,295** | -14.9 % | binary-small |
| paper1 | 53,161 | 18,524 | 16,558 | 17,292 | 17,618 | *15,457* | **12,800** | -17.2 % | text-prose |
| paper2 | 82,199 | 29,665 | 25,041 | 27,264 | 27,557 | *24,850* | **19,931** | -19.8 % | text-prose |
| paper3 | 46,526 | 18,055 | 15,837 | 17,096 | 17,183 | *14,639* | **12,507** | -14.6 % | text-prose |
| paper4 | 13,286 | 5,515 | 5,188 | 5,408 | 5,369 | *4,283* | **3,724** | -13.1 % | text-prose |
| paper5 | 11,954 | 4,976 | 4,837 | 4,904 | 4,865 | *4,073* | **3,582** | -12.1 % | text-prose |
| paper6 | 38,105 | 13,280 | 12,292 | 12,516 | 12,728 | *11,135* | **9,305** | -16.4 % | text-prose |
| pic | 513,216 | 52,221 | 49,759 | *39,860* | 43,537 | 40,939 | **27,342** | -31.4 % | binary-large |
| progc | 39,611 | 13,330 | 12,544 | 12,572 | 12,790 | *11,619* | **9,241** | -20.5 % | text-code |
| progl | 71,646 | 16,146 | 15,579 | 14,968 | 15,150 | *14,003* | **10,878** | -22.3 % | text-code |
| progp | 49,379 | 11,168 | 10,710 | 10,348 | 10,448 | *9,880* | **7,497** | -24.1 % | text-code |
| trans | 93,695 | 18,916 | 17,899 | 16,692 | 17,294 | *15,402* | **11,701** | -24.0 % | text-code |
| **total** | 3,251,493 | 1,059,661 | 866,501 | 883,752 | 920,862 | 856,672 | **668,783** | -21.9 % |  |

(`pic` is the same file as `ptt5` in the Canterbury corpus.)

### Large Canterbury corpus

| file | original | gzip -9 | bzip2 -9 | xz -9e | zstd -22 | brotli 11 | **PuffinZip** | vs best other | model |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| E.coli | 4,638,690 | 1,299,717 | 1,251,004 | 1,186,180 | 1,151,115 | *1,137,858* | **1,108,647** | -2.6 % | binary-large |
| bible.txt | 4,047,392 | 1,177,350 | *845,635* | 885,680 | 892,242 | 889,339 | **674,405** | -20.2 % | text-prose |
| world192.txt | 2,473,400 | 721,945 | 489,583 | 484,852 | 504,038 | *474,913* | **351,851** | -25.9 % | text-prose |
| **total** | 11,159,482 | 3,199,012 | 2,586,222 | 2,556,712 | 2,547,395 | 2,502,110 | **2,134,903** | -14.7 % |  |

`E.coli` is a genome: four letters with very little structure that a
general-purpose model can find, so every program ends up close to 2 bits per
letter and the differences are small.

### Silesia corpus

| file | original | gzip -9 | bzip2 -9 | xz -9e | zstd -22 | brotli 11 | **PuffinZip** | vs best other | model |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| dickens | 10,192,446 | 3,854,735 | *2,799,520* | 2,831,212 | 2,849,064 | 2,827,777 | **2,105,702** | -24.8 % | text-prose |
| mozilla | 51,220,480 | 19,044,396 | 17,914,392 | *13,376,240* | 14,907,805 | 13,872,265 | **11,620,381** | -13.1 % | binary-large |
| mr | 9,970,564 | 3,660,794 | *2,441,280* | 2,751,892 | 3,102,439 | 2,823,136 | **2,190,255** | -10.3 % | binary-large |
| nci | 33,553,445 | 2,988,001 | 1,812,734 | *1,449,272* | 1,579,583 | 1,519,768 | **1,093,927** | -24.5 % | binary-large |
| ooffice | 6,152,192 | 3,092,926 | 2,862,526 | *2,427,224* | 2,594,905 | 2,478,855 | **1,746,356** | -28.1 % | binary-large+x86 |
| osdb | 10,085,684 | 3,673,177 | *2,802,792* | 2,844,556 | 3,100,120 | 2,816,278 | **2,205,909** | -21.3 % | text-code |
| reymont | 6,627,202 | 1,823,196 | *1,246,230* | 1,315,592 | 1,348,518 | 1,332,158 | **928,629** | -25.5 % | text-code |
| samba | 21,606,400 | 5,402,710 | 4,549,759 | *3,739,524* | 3,868,408 | 3,766,340 | **2,923,671** | -21.8 % | text-code |
| sao | 7,251,944 | 5,325,920 | 4,940,524 | *4,425,664* | 5,000,572 | 4,586,092 | **3,799,529** | -14.1 % | binary-large |
| webster | 41,458,703 | 12,073,475 | 8,644,714 | *8,368,672* | 8,431,509 | 8,428,575 | **5,758,026** | -31.2 % | text-prose |
| x-ray | 8,474,240 | 6,045,038 | *4,051,112* | 4,491,264 | 5,129,824 | 4,682,753 | **3,672,100** | -9.4 % | binary-large |
| xml | 5,345,280 | 658,905 | 441,186 | 434,892 | 451,315 | *430,566* | **308,127** | -28.4 % | text-code |
| **total** | 211,938,580 | 67,643,273 | 54,506,769 | 48,456,004 | 52,364,062 | 49,564,563 | **38,352,612** | -20.9 % |  |

### enwik8

The first 100 MB of an English Wikipedia dump, the file used by the Large
Text Compression Benchmark and the Hutter Prize.

| file | original | gzip -9 | bzip2 -9 | xz -9e | zstd -22 | brotli 11 | **PuffinZip** | vs best other | model |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| enwik8 | 100,000,000 | 36,475,792 | 29,008,758 | *24,831,648* | 25,270,067 | 25,742,001 | **19,788,954** | -20.3 % | text-prose |
| **total** | 100,000,000 | 36,475,792 | 29,008,758 | 24,831,648 | 25,270,067 | 25,742,001 | **19,788,954** | -20.3 % |  |

With the default 64 MiB blocks this file is compressed as two independent
blocks. PuffinZip took 148 s to compress it and 116 s to decompress it on two
cores; `xz -9e` took 116 s and `brotli` 250 s to compress on one core, and
both decompress in about a second.

The strongest research compressors of the same family (PAQ8, cmix) get this
file considerably smaller still, at a hundred to a thousand times the
computing time. The Large Text Compression Benchmark lists them.

---

## 4. Speed and memory

One processor core of a cloud server (Intel Xeon, 2.7 GHz), Python 3.13 with
Numba 0.68.

| file | size | compress | decompress | model memory | output |
|---|---:|---:|---:|---:|---:|
| fields.c | 11 KB | 0.3 s | 0.1 s | 36 MiB | 18.5 % |
| alice29.txt | 152 KB | 0.8 s | 0.3 s | 38 MiB | 23.2 % |
| obj2 | 247 KB | 1.4 s | 0.5 s | 55 MiB | 21.2 % |
| book1 | 769 KB | 2.1 s | 1.4 s | 101 MiB | 25.5 % |
| bible.txt | 4.0 MB | 7.9 s | 6.8 s | 353 MiB | 16.7 % |
| ooffice | 6.2 MB | 15.4 s | 14.1 s | 406 MiB | 28.4 % |
| dickens | 10.2 MB | 19.2 s | 16.9 s | 345 MiB | 20.7 % |

Compression takes longer than decompression because the compressor first
tries the candidate models (on the whole input when it is small, on a sample
otherwise). Decompression needs the same model memory as compression.

The built-in models on one file (`bible.txt`, 4.0 MB), with the standard
tools for comparison:

| program | output | % of original | compress | decompress | model memory |
|---|---:|---:|---:|---:|---:|
| gzip -9 | 1,177,350 | 29.1 % | 11 MB/s | 320 MB/s | |
| xz -9e | 885,680 | 21.9 % | 2.7 MB/s | 160 MB/s | |
| brotli 11 | 889,339 | 22.0 % | 0.7 MB/s | 580 MB/s | |
| bzip2 -9 | 845,635 | 20.9 % | 16 MB/s | 39 MB/s | |
| PuffinZip `tiny` | 756,886 | 18.7 % | 1.5 MB/s | 1.4 MB/s | 4 MiB |
| PuffinZip `fast` | 700,972 | 17.3 % | 1.2 MB/s | 1.2 MB/s | 180 MiB |
| PuffinZip `text-prose` | 674,405 | 16.7 % | 0.67 MB/s | 0.63 MB/s | 353 MiB |
| PuffinZip `text-code` | 672,748 | 16.6 % | 0.48 MB/s | 0.46 MB/s | 445 MiB |

So even the smallest model, with 4 MiB of memory, beats the standard tools on
this file; the large models buy another 11 % with three times the work.

`--effort` changes how the model is chosen, not the models: on `book1`
effort 0 (no trials) gives 202,087 bytes in 2.2 s, the default 195,809 bytes
in 2.1 s (it picks a faster model here), and effort 2 (every model on the
whole file) the same 195,809 bytes in 7.8 s.

---

## 5. How the built-in models were made, and why the numbers can be trusted

A compressor can be made to look good by tuning it on the files it is then
measured on. To rule that out, three separate sets of files were used.

**Training set**: what the evolution search is scored on. Pieces of 2 KB to
2 MB taken from about 100 files (90 MB in all): source code in several
languages, documentation, JSON, XML, CSV, logs, configuration files, novels,
a Wikipedia extract, text in ten languages, executables, libraries, fonts,
uncompressed images and sound, tables of numbers.

**Validation set** (152 MB): other files, never seen by a search, used to
decide which recipes become presets and which presets the compressor tries
on which kind of input. 7 text files of 4 to 17 MB (seven novels, C++
headers, JavaScript, Python packages, locale data, licence texts, a later
part of the Wikipedia extract), 14 binary files of 1 to 8 MB (eight
programs and libraries, a tar archive, five uncompressed images) and 118 small
files of 1 to 300 KB of many kinds.

**Benchmark sets** (sections 1 and 3): only reported.

What the search and the selection gained, measured on the validation set:

| validation files | hand-written recipes | built-in models, automatic choice | change |
|---|---:|---:|---:|
| 118 small files, 2.4 MB | 664,494 | 655,955 | −1.3 % |
| 7 text files, 59 MB | 7,609,474 | 7,369,183 | −3.2 % |
| 14 binary files, 91 MB | 14,046,411 | 13,656,618 | −2.8 % |

(For the small files the hand-written figure is the better of the
hand-written text and binary recipes for each file.) On the 118 small files
the standard tools need 793,518 bytes (brotli), 828,768 (xz), 861,081
(zstd), 897,213 (bzip2) and 916,727 (gzip).

The automatic choice costs little: on the validation files it ends up
between 0.0 and 0.4 % above what the best built-in model for each single
file would have given. `--effort 2` removes that gap by running every model
on the whole input.

Two things the validation set changed:

* The first plan was a small-file model and a large-file model for each kind
  of data. Validation showed that for text the useful split is by kind of
  text (structured text or natural language), not by size. For binary data
  the split by size was confirmed.
* The searches, scored on pieces of 0.5 to 2 MB, had made a few tables
  smaller. On a 17 MB validation file that cost up to 1 %, so all tables
  were set back to their full size.

**What is not perfectly clean.** The Canterbury, Calgary and Large corpora
were used as a yardstick throughout development. Early design decisions
were made while looking at them: which features to build (for example the
record detection that helps `ptt5` and `kennedy.xls`), the first
hand-written recipes, the primer. The evolved models and every selection
rule were then tuned on the training and validation sets only. Silesia and
enwik8 were not touched at all until the final run with everything frozen,
so those two are the cleanest measure of what to expect on new data. They
show the same picture: about 20 % smaller than the best standard tool.

---

## 6. What was tested

* **Automatic tests** (`python -m pytest tests -k pz`, 230 tests): exact
  round trips for every preset, option and block size; thousands of round
  trips with random valid recipes, including extreme ones; damaged and
  truncated files (the decoder must report an error and must not crash);
  identical output of the compiled kernel and the plain-Python kernel;
  reference files that every future version must still decode; stopping a
  running compression; and the two checks of the arithmetic described below.
* **Damage is noticed.** Every block stores the CRC-32 of its original
  content and the decompressor compares it, so of all possible damage about
  one case in four billion goes unnoticed. It was not always so. Until the
  last review the check was shortened for small inputs (1 byte below 256
  bytes, 2 bytes below 64 KiB), and a measurement on damaged files of about
  110 bytes showed that 0.5 % of them were unpacked to wrong text without
  any error. Now the full check is the default for every size. That costs 2
  to 3 bytes on small files; every number in this document includes it. The
  decompressor also refuses a shorter check unless it is told to expect one
  (`--min-check`), because the length of the check is written in the file
  and can be damaged like anything else. In the same measurement after the
  change, none of 1,859 damaged files was unpacked to wrong data. One gap
  remains: a file of several blocks (larger than 64 MiB) that is cut off
  exactly between two blocks looks like a complete, shorter file.
* **Independent review.** Two reviews tried to break the codec, one looking
  for out-of-range memory access in the kernel, one for any input or option
  combination where decoding does not return the original. Neither found
  such a case (about 1,000 random option combinations, instrumented
  bounds-checked runs, inputs up to 16 MiB). They did find weaknesses, all
  fixed since: the memory limit could be exceeded silently, mid-sized binary
  inputs were up to 2.8 % larger than necessary, and several statements in
  the documentation were inexact.
  A last review, of the command line, the evolution search and this
  documentation, ran out of its time budget before it was finished. What it
  had found by then was real and is fixed: the short check described above;
  a crash when a compressed file is cut off while it is being unpacked; an
  existing file with the name of the temporary output being overwritten;
  the search finding nothing when one sample cannot be compressed, and
  presenting weighted totals as bytes.
* **The same result on every computer.** A compressed file is only useful
  if the computer that unpacks it calculates exactly the same predictions as
  the one that packed it. The kernel therefore uses whole numbers only, and
  this was checked in four ways:
  1. The compiler (Numba) was asked which machine type it gave every value
     in the kernel: integers throughout, no floating point.
  2. The plain-Python kernel was run with every arithmetic step watched, on
     all presets and 210 extreme random recipes, with inputs chosen to push
     counters and weights to their limits. Machine integers hold 64 bits.
     The largest value outside the hash functions stays below 2^56 (the
     coder's 48-bit interval, shifted by one byte). Hash products come close
     to 2^63 and are cut back to 32 bits at once; they fit, and a
     wrap-around there could not change the result anyway. No shift is
     larger than 40 bits.
  3. Two small tables are built with the floating-point functions `exp` and
     `log`. They were compared with a calculation to 60 digits: identical.
     The entry closest to a rounding boundary misses it by 5 parts in a
     billion, millions of times more than the error of any maths library,
     and a checksum guards the tables anyway.
  4. The whole test suite, reference files included, passes with Python 3.8,
     3.9, 3.10, 3.12, 3.13 and 3.14, Numba 0.58, 0.60 and 0.68, and NumPy
     1.24, 2.0, 2.2 and 2.5. All of them write exactly the same bytes.

  Checks 1 and 2 are part of the test suite, so a later change to the kernel
  that breaks them is noticed.
* **Not done.** All of this ran on one kind of computer (64-bit Intel
  processors, Linux). Windows, macOS and ARM processors have not been tried.
  `python -m puffinzip selftest` checks any machine in a few seconds: it
  decodes reference files and verifies that the same input produces the same
  bytes. A third independent review, planned for exactly this question,
  could not be completed; the four checks above took its place.
  The last review never reached its third part: a systematic attack on the
  decompressor with deliberately malformed files. In its place a mechanical
  campaign was run: 187,000 damaged files (flipped bits, changed, inserted
  and deleted bytes, cut-off files, headers with extreme sizes), with the
  compiled kernel checking every array access. No crash, no access outside
  an array, no error other than the two intended ones; and of the 126,000
  files unpacked with default settings, none gave wrong data. That is
  random damage aimed at sensitive places, not a determined attacker: do
  not unpack files from people you do not trust without a time and memory
  limit around it (a header can claim a huge size and keep the decoder busy
  for a long time before the check fails).

Known limits are listed in section 9 of [HOW_IT_WORKS.md](HOW_IT_WORKS.md).

---

## 7. Reproducing these numbers

    pip install numpy numba zstandard brotli
    python -m puffinzip bench FOLDER_OR_FILES --markdown

`bench` prints a table like the ones above for any files you give it, and
verifies every round trip. The benchmark sets are available from
<https://corpus.canterbury.ac.nz> (Canterbury, Calgary, Large),
<https://sun.aei.polsl.pl/~sdeor/index.php?page=silesia> (Silesia) and
<https://mattmahoney.net/dc/textdata.html> (enwik8).

Sizes are exactly reproducible: the same input and options give the same
bytes on every run. Times depend on the machine.
