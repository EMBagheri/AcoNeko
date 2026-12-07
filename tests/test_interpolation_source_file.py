"""
Checks the ADIOS2 volume source files and the command aconeko-interpolate.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from aconeko.interpolation.contract import (
    LIGHTHILL,
    PCWE_NONCONVECTIVE,
    VolumeEndRecord,
    VolumeSourceContractError,
    VolumeSourceValidator,
    crc64_ecma182_rows,
    element_crc64,
)
from aconeko.interpolation.reader import SourceFileReader
from aconeko.scripts.mock_volume_source import build_mock_source, write_source_file
from helpers import require_adios2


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


def _validate(path):
    validator = VolumeSourceValidator(
        lighthill_source_integral_floor=1.0e-20, lighthill_h_integral_floor=1.0e-20
    )
    with SourceFileReader(path) as reader:
        attributes, static = reader.read_setup()
        validator.validate_setup(attributes, static)
        records = []
        for record in reader.records():
            if isinstance(record, VolumeEndRecord):
                validator.validate_end(record.header, record.present_variables)
            else:
                records.append(validator.validate_dynamic(record))
    validator.finish()
    return attributes, static, records


@pytest.mark.parametrize(
    "kind, one_point, gradients",
    ((LIGHTHILL, False, False), (PCWE_NONCONVECTIVE, False, False), (LIGHTHILL, True, True), (PCWE_NONCONVECTIVE, True, False)),
)
def test_file_round_trip(tmp_path, kind, one_point, gradients):
    require_adios2()
    setup, records, end = build_mock_source(kind, expected_dynamic_steps=3, one_point=one_point, gradients=gradients)
    path = tmp_path / "source.bp"
    write_source_file(path, setup, records, end)
    attributes, static, read = _validate(path)
    assert attributes == setup.attributes
    np.testing.assert_array_equal(static.x, setup.static.x)
    np.testing.assert_array_equal(static.w_jacobian, setup.static.w_jacobian)
    assert len(read) == 3
    for original, copy in zip(records, read):
        assert copy.header == original.header
        np.testing.assert_array_equal(copy.source, original.source)
        np.testing.assert_array_equal(copy.element_crc64, original.element_crc64)
        assert (copy.lighthill_h is None) == (original.lighthill_h is None)
        assert (copy.source_gradient is None) == (original.source_gradient is None)


def _wrong_integral(record):
    integral = record.element_integral_source * 1.5
    return replace(
        record,
        element_integral_source=integral,
        element_crc64=element_crc64(PCWE_NONCONVECTIVE, record.source, integral),
    )


@pytest.mark.parametrize(
    "change, code",
    (
        (lambda r: [r[0], replace(r[1], element_crc64=r[1].element_crc64 + np.uint64(1)), r[2]], "element-crc64"),
        (lambda r: [r[0], _wrong_integral(r[1]), r[2]], "element-integral"),
        (lambda r: [r[0], r[2], r[1]], "sequence-gap"),
        (lambda r: r[:2], "early-end"),
    ),
)
def test_contract_violations_are_rejected(tmp_path, change, code):
    require_adios2()
    setup, records, end = build_mock_source(PCWE_NONCONVECTIVE, expected_dynamic_steps=3, one_point=True)
    records = change(list(records))
    if len(records) == 2:
        header = replace(end.header, sequence_index=2, time=records[1].header.time + records[1].header.source_dt)
        end = replace(end, header=header)
    path = tmp_path / "source.bp"
    write_source_file(path, setup, tuple(records), end)
    with pytest.raises(VolumeSourceContractError) as error:
        _validate(path)
    assert error.value.code == code
