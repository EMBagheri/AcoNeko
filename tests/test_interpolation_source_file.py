"""
Checks the ADIOS2 volume source files and the command aconeko-interpolate.
"""

from __future__ import annotations

from dataclasses import replace
import subprocess

import h5py
import numpy as np
import pytest
import yaml

from aconeko.interpolation.cli import main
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
from helpers import command_env, mpiexec, python_module, require_adios2, require_pysemtools, run_command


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


def _case(tmp_path, **changes):
    case = {
        "source": "source.bp",
        "output": "sources.cfs",
        "acoustic_mesh": {
            "structured": {
                "source_min_m": [-5.0, -1.0, -1.0],
                "source_max_m": [5.0, 1.0, 1.0],
                "margins_m": [1.0] * 6,
                "pml_thickness_m": [1.0] * 6,
                "core_spacing_m": [1.0, 1.0, 1.0],
                "highest_frequency_hz": 10.0,
                "minimum_sound_speed_m_s": 343.0,
                "points_per_wavelength": 10.0,
                "grading_cap": 1.25,
            }
        },
        "interpolation": {"quadrature_orders": [2, 4], "correction_quality_limit": 100.0},
        "resampling": {
            "acoustic_dt_s": 0.0625,
            "highest_frequency_of_interest_hz": 2.0,
            "transition_hz": 4.0,
            "attenuation_db": 40.0,
        },
    }
    case.update(changes)
    path = tmp_path / "case.yml"
    path.write_text(yaml.safe_dump(case))
    return path


def _interpolate(tmp_path, *options, launcher=()):
    """
    Runs aconeko-interpolate on the case in a subprocess, optionally under an MPI launcher.
    """

    command = [*launcher, *python_module("aconeko.interpolation.cli", _case(tmp_path), *options)]
    return subprocess.run(command, cwd=tmp_path, env=command_env(), capture_output=True, text=True, timeout=180)


def test_command_writes_conservative_loads_for_a_spectral_source(tmp_path):
    require_adios2()
    require_pysemtools()
    run_command(python_module("aconeko.scripts.mock_volume_source", "source.bp", "--steps", 24), tmp_path)
    setup, _, _ = build_mock_source(LIGHTHILL, expected_dynamic_steps=24)
    result = _interpolate(tmp_path)
    assert result.returncode == 0, result.stderr
    assert "loads on the regions ['source_support']" in result.stdout
    with h5py.File(tmp_path / "sources.cfs", "r") as handle:
        multistep = handle["Results/Mesh/MultiStep_1"]
        steps = int(multistep.attrs["LastStepNum"])
        assert steps == 3
        assert sorted(multistep["ResultDescription"]) == ["acouRhsLoad", "acouRhsLoadDensity", "lighthillHLoad"]
        first = setup.attributes.time_origin + 5 * 0.0625
        np.testing.assert_allclose(
            multistep["ResultDescription/acouRhsLoad/StepValues"][()], first + 0.0625 * np.arange(steps)
        )
        nodes = handle["Mesh/Regions/source_support/Nodes"][()]
        for step in range(1, steps + 1):
            load = multistep[f"Step_{step}/acouRhsLoad/source_support/Nodes/Real"][()][:, 0]
            assert np.abs(load).max() > 0.0
            assert abs(load.sum()) <= 1.0e-13 * np.abs(load).sum()
            h_load = multistep[f"Step_{step}/lighthillHLoad/source_support/Nodes/Real"][()]
            assert np.all(np.abs(h_load.sum(axis=0)) <= 1.0e-13 * np.abs(h_load).sum(axis=0))
        assert len(nodes) == len(load)
    result = _interpolate(tmp_path)
    assert result.returncode == 2 and "refusing to overwrite" in result.stderr
    assert _interpolate(tmp_path, "--overwrite").returncode == 0


def test_command_rejects_a_source_outside_source_support(tmp_path, capsys):
    require_adios2()
    setup, records, end = build_mock_source(PCWE_NONCONVECTIVE, expected_dynamic_steps=3, one_point=True)
    write_source_file(tmp_path / "source.bp", setup, records, end)
    case = _case(tmp_path, resampling=None)
    document = yaml.safe_load(case.read_text())
    del document["resampling"]
    document["acoustic_mesh"]["structured"]["source_min_m"] = [-4.0, -1.0, -1.0]
    case.write_text(yaml.safe_dump(document))
    assert main([str(case)]) == 2
    assert "enlarge source_min_m" in capsys.readouterr().err
    assert not (tmp_path / "sources.cfs").exists()


@pytest.mark.parametrize(
    "changes, message",
    (
        ({"interpolation": {"quadrature_order": [2]}}, "unknown key"),
        ({"resampling": None}, "must be a mapping"),
        ({"interpolation": {"h_integral_floor": 1.0e-20}}, "Lighthill sources only"),
    ),
)
def test_command_reports_case_errors(tmp_path, capsys, changes, message):
    require_adios2()
    setup, records, end = build_mock_source(PCWE_NONCONVECTIVE, expected_dynamic_steps=3, one_point=True)
    write_source_file(tmp_path / "source.bp", setup, records, end)
    assert main([str(_case(tmp_path, **changes))]) == 2
    assert message in capsys.readouterr().err


def test_command_refuses_more_than_one_process(tmp_path):
    result = _interpolate(tmp_path, launcher=mpiexec(2))
    assert result.returncode != 0
    assert "runs on one process" in result.stderr
