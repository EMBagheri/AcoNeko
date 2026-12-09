"""
YAML configuration of an aconeko run.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .data import (
    AcousticAnalogyConfig,
    AcousticParameters,
    AconekoConfig,
    Adios2SourceConfig,
    CornersReceiverConfig,
    DirectivityReceiverConfig,
    DisplayConfig,
    ExistingMeshReceiverConfig,
    Hdf5FilterConfig,
    Hdf5SourceConfig,
    Hdf5TimeInterpolationConfig,
    OutputConfig,
    OutputUpdateConfig,
    ParallelConfig,
    ProfilingConfig,
    PointReceiverConfig,
    ReceiverConfig,
    RotatingFrameConfig,
    SourceConfig,
    SourceRegionConfig,
    StreamingConfig,
)
from .directivity import PRESET_KINDS, DirectivityPresetError, build_directivity_preset
from .spectral_toolkit import BAND_FRACTIONS, REFERENCE_PRESSURE_PA

_ALLOWED_TOP_LEVEL = {
    "source", "source_region", "acoustic_parameters", "acoustic_analogy", "rotating_frame", "streaming",
    "parallel", "receiver", "output", "display", "profiling",
}

# Default of a key that must be given
REQUIRED = object()


class ConfigError(ValueError):
    """
    Raised for a missing, unknown or invalid entry of the configuration.
    """


class ConfigLoader:
    """
    A class to read the YAML configuration file into an AconekoConfig.

    Parameters
    ----------
    config_file : str or Path
        Path of the YAML file.
    """

    def __init__(self, config_file: str | Path):
        self.config_file = Path(config_file)

    @classmethod
    def load(cls, config_file: str | Path):
        return cls(config_file).read()

    def read(self):
        """
        Reads the sections of the YAML file and checks the rules between them.

        The sections source, acoustic_parameters, receiver and output are required.

        Returns
        -------
        AconekoConfig
            Settings of all sections.
        """
        raw = read_yaml_file(self.config_file)
        unknown = sorted(set(raw) - _ALLOWED_TOP_LEVEL)
        if unknown:
            raise ConfigError(f"Unknown top-level config section(s): {unknown}")

        # acoustic_analogy.model sets the default stream names
        acoustic_analogy = self._parse_acoustic_analogy(_optional_section(raw, "acoustic_analogy"))
        config = AconekoConfig(
            source=self._parse_source(_required_section(raw, "source"), acoustic_analogy.model),
            source_region=self._parse_source_region(_optional_section(raw, "source_region")),
            acoustic_parameters=self._parse_acoustic_parameters(_required_section(raw, "acoustic_parameters")),
            acoustic_analogy=acoustic_analogy,
            rotating_frame=self._parse_rotating_frame(_optional_section(raw, "rotating_frame")),
            streaming=self._parse_streaming(_optional_section(raw, "streaming")),
            parallel=self._parse_parallel(_optional_section(raw, "parallel")),
            receiver=self._parse_receiver(_required_section(raw, "receiver")),
            output=self._parse_output(_required_section(raw, "output")),
            display=self._parse_display(_optional_section(raw, "display")),
            profiling=self._parse_profiling(_optional_section(raw, "profiling")),
            config_file=self.config_file,
        )
        model = acoustic_analogy.model
        if _optional_section(raw, "rotating_frame") and model != "fwh":
            raise ConfigError(f"Section 'rotating_frame' is used by model fwh only, not by model '{model}'.")
        self._validate_cross_section_rules(config)
        return config

    def _parse_source(self, raw: dict[str, Any], model: str):
        source = read_keys(raw, "source", {
            "mode": (_one_of({"hdf5_batch", "adios2_stream"}), REQUIRED),
            "hdf5": None,
            "adios2": None,
        })
        # Check the hdf5 and the adios2 section, whichever mode is active
        parsers = {"hdf5": self._parse_hdf5_source, "adios2": lambda adios2: self._parse_adios2_source(adios2, model)}
        given = {key: parse(_optional_section(raw, key)) for key, parse in parsers.items() if key in raw}
        used = "hdf5" if source["mode"] == "hdf5_batch" else "adios2"
        return SourceConfig(mode=source["mode"], **{used: _required_section(given, used, "source")})

    def _parse_hdf5_source(self, raw: dict[str, Any]):
        hdf5 = read_keys(raw, "source.hdf5", {
            "source_file": (_file_name, REQUIRED),
            "start_step": (_integer, 1),
            "end_step": (_integer_or_null, None),
            "stride": (_integer, 1),
            "filter": None,
            "time_interpolation": None,
        })
        # Source steps are counted from 1
        if hdf5["start_step"] < 1:
            raise ConfigError("source.hdf5.start_step must be >= 1.")
        if hdf5["end_step"] is not None and hdf5["end_step"] < hdf5["start_step"]:
            raise ConfigError("source.hdf5.end_step must be >= start_step or null.")
        if hdf5["stride"] < 1:
            raise ConfigError("source.hdf5.stride must be >= 1.")

        hdf5["filter"] = Hdf5FilterConfig(**read_keys(raw.get("filter", {}), "source.hdf5.filter", {
            "enabled": (_boolean, False),
            "cutoff_frequency": (_number_or_null, None),
            "order": (_integer, 5),
        }))
        if hdf5["filter"].enabled and hdf5["filter"].cutoff_frequency is None:
            raise ConfigError("source.hdf5.filter.cutoff_frequency is required when filtering is enabled.")
        hdf5["time_interpolation"] = Hdf5TimeInterpolationConfig(**read_keys(
            raw.get("time_interpolation", {}), "source.hdf5.time_interpolation", {"enabled": (_boolean, False)}
        ))
        return Hdf5SourceConfig(**hdf5)

    def _parse_adios2_source(self, raw: dict[str, Any], model: str):
        # Default names of adiosPermeableFwhWrite for fwh_permeable
        permeable = model == "fwh_permeable"
        return Adios2SourceConfig(**read_keys(raw, "source.adios2", {
            "io_name": (str, "permeable_fwh_insitu_io" if permeable else "curle_insitu_io"),
            "stream_name": (str, "PermeableFwhStream" if permeable else "CurleStream"),
            "data_transport": (_text_or_null, None),
            "open_timeout_secs": (_positive_number, 5.0),
        }))

    def _parse_source_region(self, raw: dict[str, Any]):
        return SourceRegionConfig(**read_keys(raw, "source_region", {
            "min_corner": (_vector3_or_null, (-np.inf, -np.inf, -np.inf)),
            "max_corner": (_vector3_or_null, (np.inf, np.inf, np.inf)),
        }))

    def _parse_acoustic_parameters(self, raw: dict[str, Any]):
        return AcousticParameters(**read_keys(raw, "acoustic_parameters", {
            "sound_speed": (float, REQUIRED),
            "length_scale": (float, 1.0),
            "velocity_scale": (float, 1.0),
            "density_scale": (float, 1.0),
            "density": (float, 1.0),
        }))

    def _parse_acoustic_analogy(self, raw: dict[str, Any]):
        return AcousticAnalogyConfig(**read_keys(raw, "acoustic_analogy", {
            "model": (_one_of({"curle", "fwh", "fwh_permeable"}), "curle"),
        }))

    def _parse_rotating_frame(self, raw: dict[str, Any]):
        return RotatingFrameConfig(**read_keys(raw, "rotating_frame", {
            "omega": (float, 0.0),
            "rotation_axis": (_vector3_or_null, (0.0, 0.0, 1.0)),
            "rotation_center": (_vector3_or_null, (0.0, 0.0, 0.0)),
            "thickness_noise": (_boolean, False),
        }))

    def _parse_streaming(self, raw: dict[str, Any]):
        streaming = read_keys(raw, "streaming", {
            "timestep_batch_size": (_integer, 2),
            "observer_batch_size": (_integer_or_null, None),
        })
        if streaming["timestep_batch_size"] < 2:
            raise ConfigError("streaming.timestep_batch_size must be >= 2.")
        if streaming["observer_batch_size"] is not None and streaming["observer_batch_size"] < 1:
            raise ConfigError("streaming.observer_batch_size must be null or >= 1.")
        return StreamingConfig(**streaming)

    def _parse_parallel(self, raw: dict[str, Any]):
        return ParallelConfig(**read_keys(raw, "parallel", {
            "decomposition": (_one_of({"source", "receiver"}), "source"),
            "parallel_io": (_boolean, False),
        }))

    def _parse_receiver(self, raw: dict[str, Any]):
        receiver_type = read_keys(raw, "receiver", {
            "type": (_one_of({"point", "mic_array", "directivity"}), REQUIRED),
            "method": None,
            "point": None,
            "from_existing_mesh": None,
            "from_corners": None,
            "directivity": None,
        })["type"]
        method = None
        if "method" in raw:
            method = _one_of({"from_existing_mesh", "from_corners"})(raw["method"], "receiver.method")
        # Check every receiver section given, whichever type is active
        parsers = {
            "point": self._parse_point,
            "from_existing_mesh": self._parse_existing_mesh,
            "from_corners": self._parse_corners,
            "directivity": self._parse_directivity,
        }
        given = {key: parse(_optional_section(raw, key)) for key, parse in parsers.items() if key in raw}

        # Point and directivity receivers need no method
        if receiver_type == "mic_array":
            _required_value(raw, "method", "receiver")
        else:
            method = None
        used = method or receiver_type
        return ReceiverConfig(type=receiver_type, method=method, **{used: _required_section(given, used, "receiver")})

    def _parse_point(self, raw: dict[str, Any]):
        return PointReceiverConfig(**read_keys(raw, "receiver.point", {
            "receiver_coords": (_receiver_coords, REQUIRED),
        }))

    def _parse_existing_mesh(self, raw: dict[str, Any]):
        mesh = read_keys(raw, "receiver.from_existing_mesh", {"existing_mesh": (_file_name, REQUIRED)})
        mesh_path = mesh["existing_mesh"].expanduser()
        # A relative mesh path starts at the folder of the YAML file
        if not mesh_path.is_absolute():
            mesh_path = self.config_file.resolve().parent / mesh_path
        return ExistingMeshReceiverConfig(existing_mesh=mesh_path.resolve(strict=False))

    def _parse_corners(self, raw: dict[str, Any]):
        return CornersReceiverConfig(**read_keys(raw, "receiver.from_corners", {
            "corner_1": (_vector3, REQUIRED),
            "corner_2": (_vector3, REQUIRED),
            "n_1": (_integer, REQUIRED),
            "n_2": (_integer, REQUIRED),
        }))

    def _parse_directivity(self, raw: dict[str, Any]):
        """
        Parses an arc, circle or hemisphere of directivity receivers.
        """

        label = "receiver.directivity"
        _ensure_mapping(raw, label)
        kind = _one_of(set(PRESET_KINDS))(_required_value(raw, "kind", label), f"{label}.kind")
        # A hemisphere has a polar axis, an arc or circle a plane normal
        axis_key = "polar_axis" if kind == "hemisphere" else "plane_normal"
        entries = {
            "kind": None,
            "center_m": (_finite_vector3, REQUIRED),
            "radius_m": (_finite_number, REQUIRED),
            axis_key: (_finite_vector3, (0.0, 0.0, 1.0)),
            "reference_direction": (_finite_vector3, (1.0, 0.0, 0.0)),
            "samples": (lambda value, name: _samples(value, name, kind), None),
            "angular_span_deg": (_angular_span, REQUIRED),
            "bands": (_one_of(set(BAND_FRACTIONS)), "third_octave"),
            "reference_pressure_pa": (_finite_number, REFERENCE_PRESSURE_PA),
        }
        # Only an arc has an angular span
        if kind != "arc":
            del entries["angular_span_deg"]
        directivity = read_keys(raw, label, entries)
        if directivity["reference_pressure_pa"] <= 0.0:
            raise ConfigError(
                f"{label}.reference_pressure_pa must be strictly positive, "
                f"got {directivity['reference_pressure_pa']!r}."
            )
        directivity = DirectivityReceiverConfig(kind=kind, **directivity)
        # Build the receiver points once to check the preset
        try:
            build_directivity_preset(directivity)
        except DirectivityPresetError as error:
            raise ConfigError(f"{label}: {error}") from error
        return directivity

    def _parse_output(self, raw: dict[str, Any]):
        return OutputConfig(**read_keys(raw, "output", {
            "hdf5_dtype": (_one_of({"float32", "float64"}), "float32"),
            "update": (self._parse_output_update, {}),
            "output_file": (_file_name, REQUIRED),
            "write_xdmf": (_boolean, True),
        }))

    def _parse_output_update(self, raw: dict[str, Any], name: str):
        update = read_keys(raw, "output.update", {
            "reduction_block_size": (_integer_or_null, 1),
            "xdmf_update_interval_steps": (_integer_or_null, None),
            "enabled": (_boolean, True),
            "flush_interval_steps": (_integer, 1),
        })
        if update["flush_interval_steps"] < 1:
            raise ConfigError("output.update.flush_interval_steps must be >= 1.")
        if update["xdmf_update_interval_steps"] is not None and update["xdmf_update_interval_steps"] < 1:
            raise ConfigError("output.update.xdmf_update_interval_steps must be null or >= 1.")
        if update["reduction_block_size"] < 1:
            raise ConfigError("output.update.reduction_block_size must be >= 1.")
        return OutputUpdateConfig(**update)

    def _parse_display(self, raw: dict[str, Any]):
        return DisplayConfig(**read_keys(raw, "display", {
            "show_progress": (_boolean, True),
            "refresh_interval": (float, 1.0),
            "print_rank": (_integer, 0),
        }))

    def _parse_profiling(self, raw: dict[str, Any]):
        return ProfilingConfig(**read_keys(raw, "profiling", {"enabled": (_boolean, False)}))

    def _validate_cross_section_rules(self, config: AconekoConfig):
        # Sound speed, scales and density must be positive and finite
        for name in ("sound_speed", "length_scale", "velocity_scale", "density_scale", "density"):
            value = getattr(config.acoustic_parameters, name)
            if value <= 0.0:
                raise ConfigError(f"acoustic_parameters.{name} must be positive.")
            if not np.isfinite(value):
                raise ConfigError(f"acoustic_parameters.{name} must be finite.")

        # Receiver decomposition writes parallel HDF5
        if config.parallel.decomposition == "receiver":
            if config.output_format != "hdf5":
                raise ConfigError("parallel.decomposition='receiver' requires receiver.type='mic_array'.")
            if not config.parallel.parallel_io:
                raise ConfigError("parallel.decomposition='receiver' requires parallel.parallel_io=true.")

        if config.output_format == "npz" and config.parallel.parallel_io:
            raise ConfigError("parallel.parallel_io=true requires receiver.type='mic_array'.")


def read_yaml_file(config_file: str | Path):

    try:
        with Path(config_file).open("r", encoding="utf-8") as file:
            raw = yaml.safe_load(file)
    except yaml.YAMLError as error:
        raise ConfigError(f"{config_file} is not valid YAML: {error}") from error
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError("Configuration root must be a mapping.")
    return raw


def read_keys(raw: Any, path: str, entries: dict[str, tuple | None]):
    """
    Returns the entries of a section by key, each checked, with the default of a missing one.

    Parameters
    ----------
    raw : dict
        Section of the YAML file.
    path : str
        Full name of the section, such as source.hdf5.
    entries : dict
        Check and default of each key of the section, REQUIRED for a key without default
        and None for a key the caller reads itself.
    """

    _ensure_mapping(raw, path)
    _reject_unknown_keys(raw, set(entries), path)
    values = {}
    for key, entry in entries.items():
        if entry is None:
            continue
        check, default = entry
        value = _required_value(raw, key, path) if default is REQUIRED else raw.get(key, default)
        # Types convert the value, check functions also get the key name
        value = check(value) if isinstance(check, type) else check(value, f"{path}.{key}")
        # A value that its check turns into None takes the default
        values[key] = default if value is None else value
    return values


def _ensure_mapping(raw: Any, path: str):
    if not isinstance(raw, dict):
        raise ConfigError(f"Section '{path}' must be a mapping.")


def _optional_section(raw: dict[str, Any], key: str):
    """
    Returns an optional section, an empty dict if it is missing or empty.
    """

    return {} if raw.get(key) is None else raw[key]


def _required_section(raw: dict[str, Any], key: str, parent: str | None = None):
    label = f"{parent}.{key}" if parent else key
    if raw.get(key) is None:
        raise ConfigError(f"Missing required section '{label}'.")
    return raw[key]


def _required_value(raw: dict[str, Any], key: str, parent: str):
    if key not in raw or raw[key] is None:
        raise ConfigError(f"Missing required value '{parent}.{key}'.")
    return raw[key]


def _reject_unknown_keys(raw: Mapping[Any, Any], allowed: set[str], path: str):
    """
    Raises ConfigError for an unknown entry of a section, named by its full path.
    """

    unknown = sorted(str(key) for key in raw if str(key) not in allowed)
    if unknown:
        raise ConfigError(
            f"Unknown configuration key '{path}.{unknown[0]}'. Allowed keys under "
            f"'{path}': {', '.join(sorted(allowed))}."
        )


def _one_of(words: set[str]):
    """
    Returns a check of one of words, given in any case.
    """

    def check(value: Any, name: str) -> str:
        value = str(value).lower()
        if value not in words:
            raise ConfigError(f"{name} must be one of {sorted(words)}, got '{value}'.")
        return value

    return check


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ConfigError(f"{name} must be a boolean, got {value!r}.")
    return bool(value)


def _is_strict_integer(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _integer(value: Any, name: str) -> int:
    if not _is_strict_integer(value):
        raise ConfigError(f"{name} must be an integer, got {value!r}.")
    return int(value)


def _integer_or_null(value: Any, name: str):
    return None if value is None else _integer(value, name)


def _number_or_null(value: Any, name: str):
    return None if value is None else float(value)


def _text_or_null(value: Any, name: str):
    return None if value is None else str(value).strip() or None


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ConfigError(f"{name} must be a finite number, got {value!r}.")
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ConfigError(f"{name} must be a finite number, got {value!r}.") from error
    if not np.isfinite(parsed):
        raise ConfigError(f"{name} must be finite, got {value!r}.")
    return parsed


def _positive_number(value: Any, name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ConfigError(f"{name} must be positive and finite.") from error
    if not np.isfinite(parsed) or parsed <= 0.0:
        raise ConfigError(f"{name} must be positive and finite.")
    return parsed


def _file_name(value: Any, name: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{name} must be a nonempty file name, got {value!r}.")
    return Path(value)


def _vector3(value: Any, name: str) -> tuple[float, float, float]:
    if value is None:
        raise ConfigError(f"{name} is required.")
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ConfigError(f"{name} must be a list of three numbers.")
    return (float(value[0]), float(value[1]), float(value[2]))


def _vector3_or_null(value: Any, name: str):
    return None if value is None else _vector3(value, name)


def _finite_vector3(value: Any, name: str) -> tuple[float, float, float]:
    vector = _vector3(value, name)
    if not np.all(np.isfinite(vector)):
        raise ConfigError(f"{name} must contain three finite values.")
    return vector


def _receiver_coords(value: Any, name: str):
    if not isinstance(value, (list, tuple)) or len(value) == 0:
        raise ConfigError(f"{name} must be a non-empty list of [x, y, z].")
    return tuple(_finite_vector3(item, f"{name}[]") for item in value)


def _samples(value: Any, name: str, kind: str) -> tuple[int, ...]:
    # samples is [n_angles], or [n_polar, n_azimuth] for a hemisphere
    expected_samples = 2 if kind == "hemisphere" else 1
    if (
        not isinstance(value, (list, tuple))
        or len(value) != expected_samples
        or any(not _is_strict_integer(count) or int(count) < 1 for count in value)
    ):
        shape = "[n_polar, n_azimuth]" if kind == "hemisphere" else "[n_angles]"
        raise ConfigError(f"{name} must be {shape} with positive integer counts for a '{kind}' preset, got {value!r}.")
    return tuple(int(count) for count in value)


def _angular_span(value: Any, name: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2 or any(isinstance(item, bool) for item in value):
        raise ConfigError(f"{name} must be a two-element [first_deg, last_deg] list.")
    return (_finite_number(value[0], f"{name}[0]"), _finite_number(value[1], f"{name}[1]"))
