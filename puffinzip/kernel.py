"""The PuffinZip compression kernel: prediction + arithmetic coding.

How it works, in one paragraph
------------------------------
A file is processed one *bit* at a time.  Before each bit a set of small
models each guess the probability that the bit is a 1; every model looks at
the data through a different *context* (the last byte, the last three bytes,
the current word, the byte above in the previous line, ...).  A tiny neural
network (the *mixer*) learns, while it runs, how much to trust each model in
each situation and blends the guesses into one probability.  An *arithmetic
coder* then spends about ``-log2(p)`` bits on the bit that actually occurred:
confident, correct predictions cost almost nothing, surprises cost a lot.
The decoder runs exactly the same models on the data decoded so far, obtains
exactly the same probabilities, and can therefore undo the coding.

Compression quality is therefore *prediction* quality - which is what makes
this a learning problem.

Implementation notes
--------------------
* One function, :func:`cm_run`, does both directions (``mode`` 0 = encode,
  1 = decode) so the model updates cannot drift apart.
* Integer arithmetic only, with every intermediate value kept below 2**63:
  the result is bit-identical under Numba, under the plain Python
  interpreter, and on any CPU.
* The model is *data driven*: which contexts, mixers and refinement stages
  exist is described by arrays produced from a recipe
  (see :mod:`puffinzip.recipe`).  That is what the evolutionary search tunes.

The techniques (binary context mixing, bit-history states, logistic mixing,
secondary estimation, match models) were pioneered in Matt Mahoney's PAQ
series and are described in his book "Data Compression Explained".  This
file is an independent implementation written for this project.
"""
from __future__ import annotations

from ._jit import njit

# ---- context feature ids (see recipe.FEATURES) ---------------------------
F_BYTE = 0       # a = distance k >= 1, b = bit mask        -> hist[pos - k] & b
F_WORD = 1       # hash of the word being typed
F_PWORD = 2      # hash of the previous word
F_COL = 3        # column in the current line (capped at 255)
F_ABOVE = 4      # a = column offset + 8                    -> byte in the previous line
F_POSMOD = 5     # a = modulus                              -> pos % a
F_EBYTE = 6      # byte predicted by match model 0 (| 256), 0 if none
F_MLEN = 7       # quantised length of match model 0
F_CONST = 8      # a
F_CLASS = 9      # a = distance k                           -> character class of hist[pos - k]
F_FIELD = 10     # a = delimiter index 0..4                 -> delimiters seen in this line
F_PWORD2 = 11    # hash of the word before the previous word

# ---- slots of the feature scratch vector ``fs`` ---------------------------
FS_WORD = 0
FS_PWORD = 1
FS_PWORD2 = 2
FS_LINE = 3      # start of the current line
FS_PLINE = 4     # start of the previous line
FS_EB = 5
FS_LQ = 6
FS_FIELD0 = 7    # .. FS_FIELD0 + 4
FS_SIZE = 16

# ---- slots of the parameter vector ``P`` ----------------------------------
P_ND = 0         # number of direct (un-hashed) models; they come first
P_NM = 1         # number of context models
P_NMM = 2        # number of match models
P_K = 3          # number of layer-1 mixers
P_NA = 4         # number of APM / SSE stages
P_NIN = 5        # number of mixer inputs = NM + NMM + 1
P_LR_START = 6
P_LR_END = 7
P_LR_SHIFT = 8
P_LR2 = 9
P_FINAL_SEL = 10
P_W_MIX = 11
P_VERIFY = 12    # longest backward verification of a match candidate
P_CLEN = 13      # decode: number of valid bytes in src
P_DCAP = 14      # encode: capacity of dst
P_WORDMODE = 15  # 0 letters, 1 letters+digits, 2 letters+digits+underscore
P_SIZE = 16

WMAX = (1 << 24) - 1          # mixer weights saturate at +-256.0 (16.16 fixed point)


@njit(inline="always")
def _mix32(h):
    h ^= h >> 16
    h = (h * 0x7FEB352D) & 0xFFFFFFFF
    h ^= h >> 15
    h = (h * 0x3C6EF35F) & 0xFFFFFFFF
    h ^= h >> 16
    return h


@njit(inline="always")
def _find_bucket(T, off, mask, h, prio):
    """Locate (or claim) the 16-byte bucket for hash ``h``.

    A bucket is ``[check byte][15 bit-history states]``.  The fifteen states
    form the binary tree over the next four bits, so one cache line serves a
    whole nibble.  Three neighbouring buckets are probed; if none carries the
    check byte the one holding the least evidence is recycled.
    """
    chk = (h >> 24) & 255
    b0 = h & mask
    i0 = off + (b0 << 4)
    if T[i0] == chk:
        return i0
    i1 = off + ((b0 ^ 1) << 4)
    if T[i1] == chk:
        return i1
    i2 = off + ((b0 ^ 2) << 4)
    if T[i2] == chk:
        return i2
    p0 = prio[T[i0 + 1]]
    p1 = prio[T[i1 + 1]]
    p2 = prio[T[i2 + 1]]
    if p1 < p0:
        i0 = i1
        p0 = p1
    if p2 < p0:
        i0 = i2
    for k in range(16):
        T[i0 + k] = 0
    T[i0] = chk
    return i0


@njit(inline="always")
def _feat(f, a, b, pos, hist, fs, cls):
    """Evaluate one context feature at byte position ``pos``."""
    v = 0
    if f == 0:
        if pos >= a:
            v = hist[pos - a] & b
    elif f == 1:
        v = fs[0]
    elif f == 2:
        v = fs[1]
    elif f == 3:
        v = pos - fs[3]
        if v > 255:
            v = 255
    elif f == 4:
        idx = fs[4] + (pos - fs[3]) + a - 8
        if idx >= fs[4] and idx < fs[3]:
            v = hist[idx]
    elif f == 5:
        v = pos % a
    elif f == 6:
        v = fs[5]
    elif f == 7:
        v = fs[6]
    elif f == 8:
        v = a
    elif f == 9:
        if pos >= a:
            v = cls[hist[pos - a]]
    elif f == 10:
        v = fs[7 + a]
    elif f == 11:
        v = fs[2]
    return v


@njit(inline="always")
def _ctx_value(nt, terms, k, pos, hist, fs, cls):
    """Value of a selector / APM context: raw for one term, hashed for several."""
    if nt == 0:
        return 0
    if nt == 1:
        return _feat(terms[k, 0, 0], terms[k, 0, 1], terms[k, 0, 2], pos, hist, fs, cls)
    h = 0x1B873593
    for t in range(nt):
        v = _feat(terms[k, t, 0], terms[k, t, 1], terms[k, t, 2], pos, hist, fs, cls)
        h = ((h + v + 1) * 0x2F0B3A55) & 0xFFFFFFFF
        h ^= h >> 15
    return _mix32(h)


@njit
def cm_run(mode, src, n, dst, P,
           T, m_bits, m_off, m_nt, m_lim, m_terms, sm_p, sm_n,
           nex, prio, stretch, squash, recip, cls,
           MT, mm_cfg, mm_p, mm_st,
           W, s_nt, s_terms, s_nb, s_bk, s_off, W2,
           A, a_nt, a_terms, a_nb, a_kind, a_rate, a_wt, a_off,
           bptr, hsh, sidx, xin, selb, wbase, dk, pk, ab, aidx, fs):
    """Encode (``mode`` 0) ``src[:n]`` into ``dst`` or decode (``mode`` 1) into ``dst[:n]``.

    Returns
    -------
    encode : number of bytes written, or -1 if ``dst`` (capacity ``P[P_DCAP]``)
             is too small - the caller then stores the data uncompressed.
    decode : number of compressed bytes the stream must have had; the caller
             compares this with the real length to detect damage.
    """
    ND = P[0]
    NM = P[1]
    NMM = P[2]
    K = P[3]
    NA = P[4]
    NIN = P[5]
    lr_start = P[6]
    lr_end = P[7]
    lr_shift = P[8]
    lr2 = P[9]
    final_sel = P[10]
    w_mix = P[11]
    verify_max = P[12]
    clen = P[13]
    dcap = P[14]
    wordmode = P[15]

    hist = src
    if mode == 1:
        hist = dst

    # ---- arithmetic coder state: the interval [x1, x2] in 48 bits ----------
    x1 = 0
    x2 = 0xFFFFFFFFFFFF
    x = 0
    ip = 0
    op = 0
    if mode == 1:
        for _i in range(6):
            x = x << 8
            if ip < clen:
                x |= src[ip]
            ip += 1

    for i in range(16):
        fs[i] = 0
    for q in range(NMM):
        for z in range(6):
            mm_st[q, z] = 0
    wb2 = 0

    for pos in range(n):
        # learning rate decays from lr_start towards lr_end
        lr = lr_end + ((lr_start - lr_end) * 256) // (256 + (pos >> lr_shift))

        # ---- match models: what would repeating the past predict? ---------
        for q in range(NMM):
            ml = mm_st[q, 0]
            if ml > 0:
                mm_st[q, 2] = hist[mm_st[q, 1]] | 256
                if ml < 16:
                    lqv = ml
                else:
                    v = ml >> 3
                    kk = 0
                    while v > 3:
                        v >>= 1
                        kk += 1
                    lqv = 14 + 2 * kk + v
                    if lqv > 31:
                        lqv = 31
                mm_st[q, 3] = lqv
            else:
                mm_st[q, 2] = 0
                mm_st[q, 3] = 0
        if NMM > 0:
            fs[5] = mm_st[0, 2]
            fs[6] = mm_st[0, 3]

        # ---- contexts for this byte ----------------------------------------
        for i in range(ND):
            ctx = 0
            for t in range(m_nt[i]):
                v = _feat(m_terms[i, t, 0], m_terms[i, t, 1], m_terms[i, t, 2], pos, hist, fs, cls)
                ctx = (ctx << 8) | (v & 255)
            ctx &= (1 << m_bits[i]) - 1
            bptr[i] = m_off[i] + (ctx << 8)
        for i in range(ND, NM):
            h = ((i + 1) * 0x3D4D51CB) & 0xFFFFFFFF
            for t in range(m_nt[i]):
                v = _feat(m_terms[i, t, 0], m_terms[i, t, 1], m_terms[i, t, 2], pos, hist, fs, cls)
                h = ((h + v + 1) * 0x2F0B3A55) & 0xFFFFFFFF
                h ^= h >> 15
            h = _mix32(h)
            hsh[i] = h
            bptr[i] = _find_bucket(T, m_off[i], (1 << m_bits[i]) - 1, h, prio)
        for k in range(K):
            selb[k] = _ctx_value(s_nt[k], s_terms, k, pos, hist, fs, cls) % s_nb[k]
        for k in range(NA):
            v = _ctx_value(a_nt[k], a_terms, k, pos, hist, fs, cls)
            if a_kind[k] == 0:
                v = v % a_nb[k]
            ab[k] = v

        c0 = 1                      # bits of the current byte so far, with a leading 1
        for bp in range(8):
            if bp == 4:
                # second nibble: move every hashed model to its next bucket
                for i in range(ND, NM):
                    h = _mix32((hsh[i] + c0 * 0x2545F491) & 0xFFFFFFFF)
                    bptr[i] = _find_bucket(T, m_off[i], (1 << m_bits[i]) - 1, h, prio)
            sb = bp & 3
            slot = (1 << sb) | (c0 & ((1 << sb) - 1))

            # ---- gather the models' predictions (as logits) ---------------
            j = 0
            for i in range(ND):
                si = bptr[i] + c0
                sidx[i] = si
                xin[j] = stretch[sm_p[i, T[si]] >> 10]
                j += 1
            for i in range(ND, NM):
                si = bptr[i] + slot
                sidx[i] = si
                xin[j] = stretch[sm_p[i, T[si]] >> 10]
                j += 1
            ms = 0
            for q in range(NMM):
                eb = mm_st[q, 2]
                if eb != 0 and (eb >> (8 - bp)) == c0:
                    ebit = (eb >> (7 - bp)) & 1
                    idx = mm_st[q, 3] * 8 + bp
                    st = stretch[mm_p[q, idx] >> 10]
                    if ebit == 1:
                        xin[j] = st
                    else:
                        xin[j] = -st
                    mm_st[q, 4] = ebit
                    mm_st[q, 5] = idx
                    if q == 0:
                        ms = 1 + ebit + 2 * (mm_st[q, 3] >> 1)
                else:
                    xin[j] = 0
                    mm_st[q, 4] = -1
                j += 1
            xin[j] = 256            # bias input

            # ---- layer 1: several mixers, each with context-selected weights
            for k in range(K):
                bk = s_bk[k]
                sv = selb[k]
                if bk == 1:
                    sv = sv * 256 + c0
                elif bk == 2:
                    sv = sv * 8 + bp
                elif bk == 3:
                    sv = sv * 33 + ms
                elif bk == 4:
                    sv = (sv * 33 + ms) * 8 + bp
                wb = s_off[k] + sv * NIN
                wbase[k] = wb
                dot = 0
                for jj in range(NIN):
                    dot += xin[jj] * W[wb + jj]
                d = dot >> 16
                if d > 2047:
                    d = 2047
                elif d < -2047:
                    d = -2047
                dk[k] = d
                pk[k] = squash[d + 2048]

            # ---- layer 2: blend the mixers ---------------------------------
            if K == 1:
                d = dk[0]
                pm = pk[0]
            else:
                if final_sel == 1:
                    wb2 = c0 * K
                elif final_sel == 2:
                    wb2 = bp * K
                else:
                    wb2 = 0
                dot = 0
                for k in range(K):
                    dot += dk[k] * W2[wb2 + k]
                d = dot >> 16
                if d > 2047:
                    d = 2047
                elif d < -2047:
                    d = -2047
                pm = squash[d + 2048]

            # ---- secondary estimation (APM / SSE): fix systematic errors ---
            dd = d + 2048
            j0 = dd >> 7
            wgt = dd & 127
            p = w_mix * pm
            for k in range(NA):
                if a_kind[k] == 0:
                    ai = a_off[k] + ((ab[k] << 8) | c0) * 33 + j0
                else:
                    hh = (((ab[k] + c0 * 0x2545F491) & 0xFFFFFFFF) * 0x2F0B3A55) & 0xFFFFFFFF
                    hh ^= hh >> 15
                    ai = a_off[k] + (hh & (a_nb[k] - 1)) * 33 + j0
                aidx[k] = ai
                p += a_wt[k] * ((A[ai] * (128 - wgt) + A[ai + 1] * wgt) >> 7)
            p = (p + 8) >> 4
            if p < 1:
                p = 1
            elif p > 65535:
                p = 65535

            # ---- arithmetic coding of one bit with P(1) = p / 65536 --------
            xmid = x1 + ((x2 - x1) >> 16) * p
            if mode == 0:
                y = (hist[pos] >> (7 - bp)) & 1
            else:
                y = 0
                if x <= xmid:
                    y = 1
            if y == 1:
                x2 = xmid
            else:
                x1 = xmid + 1
            while ((x1 ^ x2) >> 40) == 0:
                if mode == 0:
                    if op >= dcap:
                        return -1
                    dst[op] = x2 >> 40
                    op += 1
                else:
                    x = (x << 8) & 0xFFFFFFFFFFFF
                    if ip < clen:
                        x |= src[ip]
                    ip += 1
                x1 = (x1 << 8) & 0xFFFFFFFFFFFF
                x2 = ((x2 << 8) & 0xFFFFFFFFFFFF) | 255

            # ---- learn: mixers ----------------------------------------------
            for k in range(K):
                err = ((y << 16) - pk[k]) * lr
                wb = wbase[k]
                for jj in range(NIN):
                    w = W[wb + jj] + ((xin[jj] * err + 0x200000) >> 22)
                    if w > 16777215:
                        w = 16777215
                    elif w < -16777215:
                        w = -16777215
                    W[wb + jj] = w
            if K > 1:
                err = ((y << 16) - pm) * lr2
                for k in range(K):
                    w = W2[wb2 + k] + ((dk[k] * err + 0x200000) >> 22)
                    if w > 16777215:
                        w = 16777215
                    elif w < -16777215:
                        w = -16777215
                    W2[wb2 + k] = w

            # ---- learn: context models --------------------------------------
            for i in range(NM):
                si = sidx[i]
                s = T[si]
                pp = sm_p[i, s]
                cnt = sm_n[i, s]
                sm_p[i, s] = pp + ((((y << 22) - pp) * recip[cnt]) >> 16)
                if cnt < m_lim[i]:
                    sm_n[i, s] = cnt + 1
                T[si] = nex[s, y]

            # ---- learn: match models ----------------------------------------
            for q in range(NMM):
                ebit = mm_st[q, 4]
                if ebit >= 0:
                    idx = mm_st[q, 5]
                    pp = mm_p[q, idx]
                    if ebit == y:
                        mm_p[q, idx] = pp + ((4194304 - pp) >> mm_cfg[q, 3])
                    else:
                        mm_p[q, idx] = pp - (pp >> mm_cfg[q, 3])
                        mm_st[q, 0] = 0
                        mm_st[q, 2] = 0

            # ---- learn: APM stages -------------------------------------------
            for k in range(NA):
                ai = aidx[k]
                if wgt >= 64:
                    ai += 1
                r = a_rate[k]
                t = A[ai]
                if y == 1:
                    A[ai] = t + ((65534 + (1 << r) - t) >> r)
                else:
                    A[ai] = t + ((0 - t) >> r)

            c0 = (c0 << 1) | y

        # ================= byte finished =====================================
        c = c0 & 255
        if mode == 1:
            dst[pos] = c
        np1 = pos + 1

        isw = False
        if (c >= 97 and c <= 122) or c >= 128:
            isw = True
            lc = c
        elif c >= 65 and c <= 90:
            isw = True
            lc = c + 32
        elif wordmode >= 1 and c >= 48 and c <= 57:
            isw = True
            lc = c
        elif wordmode >= 2 and c == 95:
            isw = True
            lc = c
        else:
            lc = 0
        if isw:
            fs[0] = ((fs[0] + lc + 1) * 0x2F0B3A55) & 0xFFFFFFFF
        elif fs[0] != 0:
            fs[2] = fs[1]
            fs[1] = fs[0]
            fs[0] = 0

        if c == 10:
            fs[4] = fs[3]
            fs[3] = np1
            fs[7] = 0
            fs[8] = 0
            fs[9] = 0
            fs[10] = 0
            fs[11] = 0
        elif c == 44:
            if fs[7] < 255:
                fs[7] += 1
        elif c == 9:
            if fs[8] < 255:
                fs[8] += 1
        elif c == 32:
            if fs[9] < 255:
                fs[9] += 1
        elif c == 59:
            if fs[10] < 255:
                fs[10] += 1
        elif c == 124:
            if fs[11] < 255:
                fs[11] += 1

        for q in range(NMM):
            ml = mm_st[q, 0]
            if ml > 0:
                if ml < 65535:
                    ml += 1
                mm_st[q, 0] = ml
                mm_st[q, 1] += 1
            minlen = mm_cfg[q, 0]
            if np1 >= minlen:
                hm = 0
                for k in range(minlen):
                    hm = ((hm + hist[np1 - 1 - k] + 1) * 0x2F0B3A55) & 0xFFFFFFFF
                    hm ^= hm >> 15
                mi = mm_cfg[q, 2] + (_mix32(hm) & ((1 << mm_cfg[q, 1]) - 1))
                if ml == 0:
                    cand = MT[mi]
                    if cand > 0:
                        ln = 0
                        while ln < verify_max and ln < cand and hist[cand - 1 - ln] == hist[np1 - 1 - ln]:
                            ln += 1
                        if ln >= minlen:
                            mm_st[q, 0] = ln
                            mm_st[q, 1] = cand
                MT[mi] = np1

    if mode == 0:
        if x1 > 0:
            if op >= dcap:
                return -1
            dst[op] = x2 >> 40
            op += 1
        return op
    used = ip - 6
    if x1 > 0:
        used += 1
    return used
