"""
Checks the joining of the source files of consecutive runs into one file.
"""

import h5py
import numpy as np
import pytest
import yaml

from aconeko.scripts.concatenate_sources import (
    OutputCollisionError, SourceCompatibilityError, concatenate_sources, main,
)
from helpers import write_source


def part(path, times, shift=0.0, field="p", attrs=None):
    points = [[shift, 0.0, 0.0], [shift, 1.0, 0.0]]
    values = np.repeat(np.asarray(times, dtype=float)[:, None], 2, axis=1)
    return write_source(path, points, [[0.0, 0.0, 1.0]] * 2, [1.0, 1.0], times, {field: values}, attrs=attrs, dt=0.1)


def step_times(path):
    with h5py.File(path, "r") as h5:
        count = sum(name.startswith("timestep_") for name in h5)
        return [float(h5[f"timestep_{i}"].attrs["time"]) for i in range(1, count + 1)]


def test_parts_are_joined_in_time_with_paths_relative_to_the_yaml_file(tmp_path, monkeypatch):
    case = tmp_path / "case"
    case.mkdir()
    part(case / "one.h5", [0.0, 0.1, 0.2])
    part(case / "two.h5", [0.15, 0.25])
    config = case / "join.yml"
    config.write_text(yaml.safe_dump({"concatenate_source": {"source_files": ["one.h5", "two.h5"], "output_file": "all.h5"}}))
    monkeypatch.chdir(tmp_path)

    main([str(config)])
    assert step_times(case / "all.h5") == [0.0, 0.1, 0.15, 0.25]
    with h5py.File(case / "all.h5", "r") as h5:
        np.testing.assert_array_equal(h5["timestep_3/p"][...], [0.15, 0.15])


@pytest.mark.parametrize(
    "second, message",
    [({"shift": 1.0}, "static geometry/metadata differs"), ({"field": "q"}, "timestep field schema differs")],
)
def test_parts_that_do_not_fit_together_leave_no_output(tmp_path, second, message):
    part(tmp_path / "one.h5", [0.0])
    part(tmp_path / "two.h5", [0.1], **second)
    with pytest.raises(SourceCompatibilityError, match=message):
        concatenate_sources([tmp_path / "one.h5", tmp_path / "two.h5"], tmp_path / "all.h5")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["one.h5", "two.h5"]


def test_the_joined_file_keeps_the_pressure_reference_the_parts_agree_on(tmp_path):
    part(tmp_path / "one.h5", [0.0], attrs={"pressure_reference": 101325.0, "title": "run 1"})
    part(tmp_path / "two.h5", [0.1], attrs={"pressure_reference": 101325.0, "title": "run 2"})
    concatenate_sources([tmp_path / "one.h5", tmp_path / "two.h5"], tmp_path / "all.h5")
    with h5py.File(tmp_path / "all.h5", "r") as h5:
        assert dict(h5.attrs) == {"pressure_reference": 101325.0, "title": "run 1"}

    part(tmp_path / "three.h5", [0.2], attrs={"pressure_reference": 0.0})
    part(tmp_path / "four.h5", [0.3])
    for other in ("three.h5", "four.h5"):
        with pytest.raises(SourceCompatibilityError, match="pressure_reference differs"):
            concatenate_sources([tmp_path / "two.h5", tmp_path / other], tmp_path / "wrong.h5")
    assert not (tmp_path / "wrong.h5").exists()

    part(tmp_path / "five.h5", [0.4], attrs={"pressure_reference": 101325})
    concatenate_sources([tmp_path / "two.h5", tmp_path / "five.h5"], tmp_path / "integer.h5")
    assert step_times(tmp_path / "integer.h5") == [0.1, 0.4]


def test_a_static_pressure_reference_is_compared_by_value(tmp_path):
    for index, value in enumerate((101325, 101325.0, 0.0)):
        with h5py.File(part(tmp_path / f"part_{index}.h5", [0.1 * index]), "a") as h5:
            h5["static"].attrs["pressure_reference"] = value
    concatenate_sources([tmp_path / "part_0.h5", tmp_path / "part_1.h5"], tmp_path / "all.h5")
    assert step_times(tmp_path / "all.h5") == [0.0, 0.1]
    with pytest.raises(SourceCompatibilityError, match="static geometry/metadata differs"):
        concatenate_sources([tmp_path / "part_1.h5", tmp_path / "part_2.h5"], tmp_path / "wrong.h5")
    assert not (tmp_path / "wrong.h5").exists()


def test_the_command_reports_bad_input_in_one_line(tmp_path, capsys):
    part(tmp_path / "one.h5", [0.0])
    part(tmp_path / "two.h5", [0.1], shift=1.0)
    config = tmp_path / "join.yml"
    for sources in (["one.h5", "missing.h5"], ["one.h5", "two.h5"]):
        config.write_text(yaml.safe_dump({"concatenate_source": {"source_files": sources, "output_file": "all.h5"}}))
        assert main([str(config)]) == 1
        error = capsys.readouterr().err
        assert error.startswith("concatenate_sources: error: ") and error.count("\n") == 1
    assert main([str(tmp_path / "absent.yml")]) == 1
    assert capsys.readouterr().err.count("\n") == 1
    assert not (tmp_path / "all.h5").exists()


def test_existing_files_are_not_overwritten_by_accident(tmp_path):
    part(tmp_path / "one.h5", [0.0])
    (tmp_path / "all.h5").write_bytes(b"previous result")
    with pytest.raises(OutputCollisionError, match="--overwrite"):
        concatenate_sources([tmp_path / "one.h5"], tmp_path / "all.h5")
    assert (tmp_path / "all.h5").read_bytes() == b"previous result"
    with pytest.raises(OutputCollisionError, match="also an input"):
        concatenate_sources([tmp_path / "one.h5"], tmp_path / "one.h5", overwrite=True)

    concatenate_sources([tmp_path / "one.h5"], tmp_path / "all.h5", overwrite=True)
    assert step_times(tmp_path / "all.h5") == [0.0]
