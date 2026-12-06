"""Reference frames for ``python -m puffinzip selftest``.

Every frame below was written by the reference implementation.  A machine on
which the kernel computes exactly the same predictions decodes them to the
expected data and, given the same input and options, writes the same bytes.
That is the property the whole format rests on, so the self-test checks it
on the machine it runs on (other CPU types, other Python or NumPy versions).

The inputs are produced by :func:`sample`, a tiny generator that only uses
integer arithmetic.  ``tests/test_pz_stability.py`` pins a larger set.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

_WORDS = (b"the", b"of", b"and", b"a", b"to", b"in", b"is", b"that", b"for", b"it", b"as", b"was", b"with", b"be",
          b"by", b"on", b"not", b"he", b"this", b"are", b"or", b"his", b"from", b"at", b"which", b"but", b"have",
          b"an", b"had", b"they", b"you", b"were", b"their", b"one", b"all", b"we", b"can", b"her", b"has", b"there",
          b"been", b"if", b"more", b"when", b"will", b"would", b"who", b"so", b"no", b"compress", b"model", b"data",
          b"predict", b"byte", b"context", b"table", b"number", b"value", b"result", b"return")


def sample(kind: str, n: int, seed: int) -> bytes:
    """``n`` deterministic bytes: ``kind`` is "text" (words) or "table" (16-byte records)."""
    state = (seed * 2654435761 + 12345) & 0xFFFFFFFF
    out = bytearray()
    if kind == "text":
        while len(out) < n:
            state = (state * 1103515245 + 12345) & 0x7FFFFFFF
            r = state >> 8
            out += _WORDS[(r * r >> 7) % len(_WORDS) if r & 1 else r % 12]
            out += b".\n" if r % 23 == 0 else (b", " if r % 11 == 0 else b" ")
    elif kind == "table":
        row = 0
        while len(out) < n:
            state = (state * 1103515245 + 12345) & 0x7FFFFFFF
            r = state >> 8
            out += row.to_bytes(4, "little") + (1000 + (r % 37) * 3).to_bytes(4, "little")
            out += bytes(((r >> 5) % 7, 0, (row * 7) & 255, 255 if r % 5 == 0 else 0)) + (r % 100000).to_bytes(4, "big")
            row += 1
    else:
        raise ValueError(kind)
    return bytes(out[:n])


#: name, sample kind, length, seed, compress options, needs the primer, frame as hex
FRAMES: List[Tuple[str, str, int, int, Dict[str, Any], bool, str]] = [
    # BEGIN REFERENCE FRAMES (generated)
    ('tiny', 'text', 400, 1, {'preset': 'tiny', 'primer': False, 'checksum': 'auto'}, False,
     "d70a9003015154951a2fdd484d1aba31a3bc3198364ee1031c82820de30f223615e739940e9c8da126cefb757a6dc33a"
     "312b4cf266d1d44f928dc077667013d6c8a0ff6e211ad89cb32de0653058608fb0784c5140cd60c312ac265c2ecbcdb8"
     "373eacb5542b27f43c5cd15c210826984cd079629ecfddf6a68b35395ae95b1d2dfb9bb8e0bc3813880fe02fc0f09ca6"
     "04dcb829f19274ca85d6ab0b7d2d41a97b26c743"),
    ('fast', 'text', 400, 2, {'preset': 'fast', 'primer': False, 'checksum': 'auto'}, False,
     "d70a900302de9c9169340a113f9765f8abcd91eba34cdd816220de8c6a93787721706cae772ca6c69f55c4c927976a81"
     "8b9b09baf9976d2c937f06fd2510ac983a117990beeeba6fea38481edbecdf4d0d044475c5cdbea2e255430174429503"
     "b80dc16512f2a215e32eaa66803bb0543b6b5d7b2ea2f3a03e38006bdfb4d0eefc3d834fca164f8797a0695dce83e451"
     "fc6843ee9a08031146fbec0f0e8791a28f629741066635656d3fef7dae0d7e9e278cce9bc557d3632f1ede987cba2b5d"
     "17"),
    ('text-code', 'text', 500, 3, {'preset': 'text-code', 'primer': False, 'checksum': 'auto'}, False,
     "d70af403030a8d8b0d50c951370dd53249f92a62c12fee5820b6d414cbaea437b19cb00944ba47bfea1b126d7e6a095e"
     "9b50599d702d50853c9d263ce916f7636866ba6ab6a4dd41603e3ab855e8572d55ced6d5f4e217ef1c46e9c27f6d4860"
     "2ce0bd5acceeeb51ad0ab553fc458ce8349b59bc71046666785100a07b53fa8f34316921d341837041690bba3a463f1e"
     "e2062b112bd9159941509ae1470ce5a3202b2407e0aa3c7c923073a7928d9cb83d9b9f77aa02"),
    ('text-prose', 'text', 500, 4, {'preset': 'text-prose', 'primer': False, 'checksum': 'auto'}, False,
     "d70af4030489a28c3baf87443f2eabfdfab6abaceaa3d2200eae87957631ba0a83b3f2c64bb22f3fa6196ea44ebad856"
     "cfa6dca8694f6d9c7c27aba0804dd2428ec151a6c53d3d1806bafb5b449b5f462bdd447d1c24358e1316aff37357714c"
     "441594f51325fd87c56bf031b9f367331c79bf9d2e4307293cccf0e9613bae5f3afd445c09ad96c2b906666ff285877d"
     "c9deada64b4560e08a821dfeb9b0173bcbe2eb1269962ede9bf5ff5d992ac4a66ba709d92bbb4957c61e"),
    ('binary-small', 'table', 480, 5, {'preset': 'binary-small', 'primer': False, 'records': 16, 'checksum': 'auto'}, False,
     "d71ae00320100567b4b5d4293be8ff718f3f130241ee5583479c90a5725f795a4c5bdfa3ec604943c6c0cb7bf0ed7b37"
     "1391f2e2fdbcd9e5457774565dc5e9ce9a90d54cc3654ec4f69cfa18601b3ff67a741c4c825f62c7620d7af55a6d3a36"
     "1bfafe40b0690e5c5100562b7a3b1ecf54c24d6cae2494f97ca64446b35643b7927ef55f35f58a67e3748d8353568189"
     "e30663885aadb61fd7364e6c978e8302dc7fc979762b9deeae78188618c7a2c7d1f6918e662d33989bbe00e4867adbae"
     "2cb318ca9a6643c8a02c2b0488"),
    ('binary-large', 'table', 480, 6, {'preset': 'binary-large', 'primer': False, 'records': 16, 'checksum': 'auto'}, False,
     "d71ae003201006ef21b201f148cabd40b4ee343f9170b61c91cf5b4920b8fae4f9cc84df8072451302dd16e435eac906"
     "14d7206164d7e946aa4f15e5188432d47b9f26a09a5f608d45bc56e4d0ab2172e27ef2ae90c8ca2b56654bab1991c500"
     "e74338b42124b56d45adc199e6ecb90801b11d4d526f625a99d055f06717723fdc57b7d8ea320a7d38f0868421406c47"
     "29f1810491afa2c17916d25f99e68e6c0f1c65108fb6d42554f6a41a4753282070ef4990555bad2906e3818b5efd72f2"
     "cdf017e28e95099a19c525eafca7e2905006340299f95787b4cf38a96c"),
    ('with the primer', 'text', 300, 7, {'preset': 'text-prose', 'primer': True, 'checksum': 'auto'}, True,
     "d71aac02040449d40143fe9e7eae688d27fa535b645712e61cb68bacfcc2adaabc21f0d945a063a90df781800c2afcee"
     "0fe409b29d6376529a0c3f56ee8a513afe6f1b97e8c48bd1b654c8a3328f86bd43d493471f7d5ef377ff"),
    # END REFERENCE FRAMES
]
