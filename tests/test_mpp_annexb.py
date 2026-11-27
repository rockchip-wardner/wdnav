# -*- coding: utf-8 -*-
"""Regression tests for the AVCC → Annex-B conversion.

Why this file exists
--------------------
``wdnav.mpp.avcc_to_annexb`` used to decide "is this buffer already
Annex-B?" by looking at the first three/four bytes for a start code::

    if data[:4] == b"\\x00\\x00\\x00\\x01": return data
    if data[:3] == b"\\x00\\x00\\x01":     return data

That is **wrong for MP4 samples**. An AVCC *length prefix* is frequently
``00 00 01 xx`` (a length of ``0x000001xx`` = 256..511 bytes, very
common), which is byte-identical to a 3-byte Annex-B start code ⇒ the
buffer was handed to the decoder **unconverted** ⇒ NAL boundaries shifted
⇒ MPP decoded only the first few frames and then stalled.

Measured on an RK3588 board (2026-11-26) with a 73-frame MP4: the old
code decoded **5 frames**, the strict parser decodes **71**.

These tests are pure-Python (no native library, no hardware) so they run
on a development machine as well as on the board.
"""
from __future__ import absolute_import, division, print_function

from wdnav.mpp import avcc_to_annexb


def _avcc(*payloads):
    """Build an AVCC buffer from the given NAL payloads."""
    out = bytearray()
    for p in payloads:
        out += len(p).to_bytes(4, "big")
        out += p
    return bytes(out)


def test_avcc_with_start_code_looking_length_prefix():
    """The bug: a length prefix of 0x000001xx must still be converted."""
    nal_len = 0x163  # 355 bytes -> prefix bytes 00 00 01 63
    payload = bytes((i % 251) for i in range(nal_len))
    sample = nal_len.to_bytes(4, "big") + payload

    assert sample[:4] == b"\x00\x00\x01\x63"
    out = avcc_to_annexb(sample)
    assert out == b"\x00\x00\x00\x01" + payload
    # the length prefix must be gone
    assert not out.startswith(b"\x00\x00\x01\x63")


def test_avcc_multiple_nals():
    a = b"\x67\x64\x00\x1f"          # SPS
    b = b"\x68\xee\x3c\x80"          # PPS
    c = b"\x65\x88\x84\x00\x11\x22"  # IDR slice
    out = avcc_to_annexb(_avcc(a, b, c))
    assert out == (b"\x00\x00\x00\x01" + a +
                   b"\x00\x00\x00\x01" + b +
                   b"\x00\x00\x00\x01" + c)


def test_annexb_is_returned_unchanged():
    payload = b"\x65\x88\x84\x00"
    annexb = b"\x00\x00\x00\x01" + payload
    assert avcc_to_annexb(annexb) == annexb


def test_annexb_three_byte_start_code():
    payload = b"\x41\x9a\x00\x11"
    annexb = b"\x00\x00\x01" + payload
    assert avcc_to_annexb(annexb) == annexb


def test_empty_buffer():
    assert avcc_to_annexb(b"") == b""


def test_truncated_avcc_falls_back_without_raising():
    """A malformed buffer must not raise — the decoder gets what we have."""
    broken = (10).to_bytes(4, "big") + b"\x00" * 3  # says 10 bytes, has 3
    out = avcc_to_annexb(broken)
    assert isinstance(out, bytes)
    assert len(out) > 0
