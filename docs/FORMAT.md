# The PuffinZip file format

This document describes what is inside a `.pz` file (or the bytes returned by
`puffinzip.compress`). The parser is `_parse_frame` in
[`puffinzip/codec.py`](../puffinzip/codec.py); if this text and the code ever
disagree, the code is right and this text has a bug.

Format version: **0**. All multi-byte numbers are little-endian.

## 1. Streams and frames

A stream is one or more **frames**, one after another, with nothing before,
between or after them. Each frame holds one block of the input (64 MiB by
default, at most 1 GiB) and can be decoded on its own, which is what allows
several frames to be processed in parallel. The block size is the encoder's
choice and is not written anywhere: every frame states its own number of
bytes (`n`, below).

A frame either stores the length of its payload or it does not. A frame that
does not store it extends to the end of the stream, so it must be the last
one. The encoder omits the length when the whole input fits in one frame
(this saves 1 to 4 bytes, which matters for very small inputs) and stores it
in every frame otherwise.

An empty input is a valid stream of one frame: `D7 0C 00 00 00 00 00` with
the default 4-byte check value, `D7 00 00` without one.

A stream has no end marker. A stream of several frames that is cut off
exactly at a frame boundary is therefore a valid, shorter stream.

The format puts no limit on the number of frames, but a reader has to: an
empty frame is only a few bytes long, so a small file could otherwise claim
millions of them and exhaust the reader's memory before anything is decoded.
The reference decoder accepts 65,536 frames unless its caller allows more
(`max_frames`), and the reference encoder never writes more than that into
one stream: at the default block size that is 4 TiB of data.

For the same reason a reader limits how many *different* embedded recipes
(method 3) one stream may bring along: a recipe has to be checked part by
part, which costs far more time and memory than the rest of a header. The
reference decoder reads each distinct recipe once and accepts 64 of them; the
reference encoder writes the same recipe into every frame of a stream. A
caller that lifts the frame limit (`max_frames=None`) lifts this one too.

When several frames are decoded at the same time, each of them may ask for
the caller's memory limit. `decompress_file` therefore takes a second limit,
`memory_total`, for everything that is being decoded at one moment; what a
frame will need is known from its header before any of it is decoded.

## 2. Frame layout

```
offset  size      field
0       1         magic byte 0xD7
1       1         flags
2       1..5      n: number of original bytes in this frame (varint, at most 2^30)
        0 or 1    options            present if flags bit 4 is set
        0 or 1    shrink             present if options bit 4 is set
        0 or 1..3 record length      present if options bit 5 is set (varint)
        0 or 1    preset id          present if method = 2
        0 or n    recipe             present if method = 3: varint length, then that many bytes
        0 or 1..5 payload length     present if flags bit 5 is set (varint)
        0,1,2,4   checksum           size given by flags bits 2-3
        ...       payload
```

### Varints

A varint stores a non-negative integer seven bits at a time, least
significant group first; the top bit of each byte says "another byte
follows". At most 5 bytes are accepted. The encoding must be the shortest one
(a multi-byte varint whose last byte is zero is rejected).

### flags

| bits | meaning |
|---|---|
| 0-1 | method: 0 stored, 1 fill, 2 model with a built-in preset, 3 model with an embedded recipe |
| 2-3 | checksum size: 0 → none, 1 → 1 byte, 2 → 2 bytes, 3 → 4 bytes |
| 4 | an options byte follows `n` (only allowed for methods 2 and 3) |
| 5 | the payload length is stored |
| 6-7 | format version, must be 0 |

### options

| bits | meaning |
|---|---|
| 0-1 | filter: 0 none, 1 x86 |
| 2-3 | primer: 0 none, 1 the built-in general primer |
| 4 | a shrink byte follows |
| 5 | a record length follows |
| 6-7 | reserved, must be 0 |

An options byte of zero is invalid (the encoder omits the byte instead), so
every frame has exactly one valid encoding of its header fields.

* **shrink** (1 to 15): the hashed tables of the model (context models and
  match models) get `shrink` fewer index bits than they otherwise would,
  down to a minimum size (section 5). The encoder uses this to stay within
  its memory budget; the decoder needs the value to build the same tables.
  Mixer weights, refinement tables and direct context models do not shrink.
* **record length** (2 to 65535): the data consists of records of this many
  bytes. The model's notion of a "line" then is a record (section 5).

### checksum

The low 1, 2 or 4 bytes of the CRC-32 (the common zlib/PNG polynomial) of
the frame's original data. The reference encoder stores all 4 bytes unless
asked otherwise. On request it stores 2, 1 or none, or scales the check
with the input (`checksum="auto"`: 1 byte for inputs below 256 bytes,
2 bytes below 64 KiB, 4 bytes otherwise, none for an empty frame).

The size of the check is a header field, and nothing protects the header.
A decoder must therefore not let the stream decide how strongly it is
checked: damage to flags bits 2-3 would otherwise shorten the check or
switch it off. The reference decoder rejects every frame whose check is
shorter than its caller expects (`min_check`, 4 bytes unless told
otherwise).

## 3. Methods

**0, stored.** The payload is the original data; its length must equal `n`.
Used when nothing else is smaller (random or already-compressed data).

**1, fill.** The payload is a single byte and the data is that byte repeated
`n` times (`n` ≥ 1).

**2, model with preset.** The payload is an arithmetic-coded bit stream
produced with one of the built-in recipes:

| id | preset | made for |
|---:|---|---|
| 1 | tiny | very little memory and time (hand-written) |
| 2 | fast | a quick result (hand-written) |
| 3 | text-code | source code, markup, structured text |
| 4 | text-prose | text in a natural language |
| 5 | binary-small | small binary files |
| 6 | binary-large | executables, tables, images |

The recipes themselves are in [`puffinzip/presets.py`](../puffinzip/presets.py).
"Made for" only says what a recipe was designed or evolved for; any preset
decodes any data. The names `text` and `binary` that the command line accepts
are not presets but *families*: the encoder replaces them by one of the
family's members, chosen by a trial on the data (which members are tried
depends on the frame size, see `presets.candidates`). A decoder never sees a
family, only one of the six ids.

**3, model with embedded recipe.** As method 2, but the recipe is stored in
the frame in the compact binary form of section 6 (at most 4096 bytes).

For both model methods `n` ≥ 1, the payload is at least one byte, and `n` may
not exceed `(payload length + 8) × 46000`. No model can compress better than
that bound, so a header claiming more is rejected before any memory is
allocated.

## 4. Decoding a model frame

1. Read the recipe (preset table or embedded bytes) and validate it.
2. Compute the model's memory need from the recipe, `n` (plus the primer
   length, if a primer is used) and `shrink`. Refuse if it exceeds the
   caller's limit (2 GiB by default).
3. If the frame uses a primer: create an output buffer that starts with the
   primer text, and let the model process the primer bytes *without decoding
   anything* (it learns from them exactly as the encoder did). The primer is
   the constant in [`puffinzip/primer.py`](../puffinzip/primer.py): 36,480
   bytes with CRC-32 `0x773D97C3`. Positions, columns and record boundaries
   are counted from the first real data byte.
4. Decode `n` bytes, most significant bit of each byte first. The decoder
   must consume exactly the stored payload length; anything else is an error.
5. If the frame uses the x86 filter, apply its inverse to the decoded data.
6. Compare the checksum.

## 5. The model

The model is defined by the reference implementation:

* [`kernel.py`](../puffinzip/kernel.py): the predictor and the arithmetic
  coder, in integer-only Python (compiled by Numba when available);
* [`tables.py`](../puffinzip/tables.py): the fixed tables (stretch, squash,
  reciprocals, the bit-history state machine);
* [`recipe.py`](../puffinzip/recipe.py): how a recipe is turned into the
  arrays the kernel runs on, including all table sizes.

A summary of what the kernel does for each bit is in
[HOW_IT_WORKS.md](HOW_IT_WORKS.md). The points that matter for
compatibility:

* All arithmetic is on integers that fit in 63 bits, with explicit masks, so
  every platform computes the same results. The tests compare the compiled
  kernel with the plain-Python one byte for byte.
* The arithmetic coder keeps a 48-bit range `[x1, x2]`. With `p` the 16-bit
  probability that the next bit is 1, the split point is
  `x1 + ((x2 - x1) >> 16) * p`; a 1 keeps the lower part. While the top bytes
  of `x1` and `x2` are equal, that byte is output and both are shifted. At
  the end, if `x1` is not zero, one more byte is written (the top byte of
  `x2`). The decoder reads bytes beyond the end of the payload as zero.
* The sizes of the hashed tables depend on `n`. With `total` = `n` plus the
  primer length and `bits` the value in the recipe:
  * a context model's table has `2^b` buckets of 16 bytes, where
    `b = max(6, min(bits, ceil(log2(total)) - 1) - shrink)`;
  * a match model's table has `2^m` entries, where
    `m = max(8, min(bits, ceil(log2(total))) - shrink)`.

  All other tables have the size the recipe gives them.
* A "line" ends after a byte with value 10. If the frame has a record
  length `R`, a line instead ends after every `R` bytes of data. The context
  terms `col`, `above`, `line` and `field` are defined in terms of lines.
  While the primer is processed, lines always end at byte 10.

### The x86 filter

For every position `i` from the last to the first (encoder) or from the
first to the last (decoder), with at least 5 bytes remaining: if the byte at
`i` is `E8` or `E9` and the byte at `i + 4` is `00` or `FF`, the 24-bit
little-endian number in bytes `i+1 .. i+3` has `i` added (encoder) or
subtracted (decoder), modulo 2^24. `i` is the position within the frame.
The opposite directions make the two exact inverses for any input; see
[`filters.py`](../puffinzip/filters.py).

## 6. Binary form of a recipe

Used for embedded recipes. Every number is a single byte unless marked
*varint*. A recipe is accepted only if serialising the parsed result gives
back exactly the same bytes, so each recipe has one encoding.

```
1                      recipe format, must be 1
count                  number of context models (1..32)
  per model:           direct (0/1), bits, limit (varint), context
count                  number of match models (0..2)
  per match model:     minlen, bits, rate
count                  number of mixers (1..8)
  per mixer:           bit kind, size (varint), context
final                  selector kind of the final mixer
count                  number of refinement stages (0..4)
  per stage:           hashed (0/1), size (varint), rate, weight, context
mix_weight
lr start, lr end, lr shift, lr2, winit, wordmode, verify      (seven varints)
count                  number of state-machine caps (1..16), then that many bytes
lb_total, seq_len
```

A context is a count (0..8) followed by that many terms. A term is a feature
id followed by its parameters as varints:

| id | term | parameters |
|---:|---|---|
| 0 | `byte` | distance, mask |
| 1 | `word` | |
| 2 | `pword` | |
| 3 | `col` | |
| 4 | `above` | offset + 8, lines up, mask |
| 5 | `posmod` | modulus |
| 6 | `ebyte` | |
| 7 | `mlen` | |
| 8 | `const` | value |
| 9 | `class` | distance |
| 10 | `field` | delimiter |
| 11 | `pword2` | |
| 12 | `line` | prefix length |
| 13 | `ind1` | |
| 14 | `ind2` | |
| 15 | `delta` | distance a, distance b |

Mixer bit kinds: 0 none, 1 c0, 2 bitpos, 3 match, 4 match_bitpos, 5 order,
6 order_bitpos. Final selector kinds: 0 none, 1 c0, 2 bitpos, 3 order.

The meaning and the allowed range of every field is documented and checked
in `recipe.py` (`validate`).

## 7. What a decoder must refuse

The reference decoder treats its input as untrusted. It raises
`CorruptDataError` (or `MemoryLimitError`) and never returns wrong data
silently for:

* a wrong magic byte, a non-zero version, reserved option bits, an options
  byte of zero, unknown preset, filter or primer numbers;
* varints that are too long or not in shortest form;
* a truncated header or payload, or bytes left over after the last frame;
* `n` above 2^30, a stored frame whose payload length differs from `n`, a
  fill frame without exactly one payload byte, a model frame with `n` = 0 or
  an empty payload, or one that claims an impossible compression ratio;
* an embedded recipe that is too long, invalid, or not in canonical form;
* a model that would need more memory than the caller allows, a total
  output larger than the caller's `max_size`, more frames than the
  caller's `max_frames` (65,536 by default), or more than 64 different
  embedded recipes in one stream;
* a payload that the arithmetic decoder does not consume exactly;
* a check value that is shorter than the caller requires (`min_check`,
  4 bytes by default);
* a checksum mismatch.

Two kinds of damage cannot be detected. Damage that leaves all of the above
intact and happens to produce the same check value is one: for random damage
that is 1 case in 2^32 with the full check, 1 in 2^16 or 2^8 with a 2- or
1-byte check, and every case if the caller accepts frames without a check.
The other is a stream of several frames that ends exactly at a frame
boundary (section 1).

## 8. Stability

Version 0 is the first version of the format. The built-in presets, the
primer and the fixed tables are part of it: changing any of them would make
existing files undecodable, so the test suite pins their checksums and a set
of reference files (`tests/test_pz_stability.py`). A future incompatible
change must use a new version number, a new preset id or a new primer id, so
that an older reader fails with a clear message instead of producing
garbage.
