"""
Checks the ADIOS2 volume source files and the command aconeko-interpolate.
"""

from __future__ import annotations

import numpy as np

from aconeko.interpolation.contract import crc64_ecma182_rows


def _crc64_bytewise(payload: bytes) -> int:
    crc = 0
    for byte in payload:
        crc ^= byte << 56
        for _ in range(8):
            crc = ((crc << 1) ^ 0x42F0E1EBA9EA3693) if crc & (1 << 63) else crc << 1
            crc &= 0xFFFFFFFFFFFFFFFF
    return crc


def test_element_crc_matches_crc64_ecma182():
    rows = np.random.default_rng(5).integers(0, 256, size=(4, 37), dtype=np.uint8)
    expected = [_crc64_bytewise(row.tobytes()) for row in rows]
    assert crc64_ecma182_rows(rows).tolist() == expected
    check = np.frombuffer(b"123456789", dtype=np.uint8)[None, :]
    assert int(crc64_ecma182_rows(check)[0]) == 0x6C40DF5F0B497347
