"""
YAML configuration of an aconeko run.
"""

from __future__ import annotations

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
    SimulationConfig,
    SourceConfig,
    SourceRegionConfig,
    StreamingConfig,
)

_ALLOWED_TOP_LEVEL = {
    "simulation",
    "source",
    "source_region",
    "acoustic_parameters",
    "acoustic_analogy",
    "rotating_frame",
    "streaming",
    "parallel",
    "receiver",
    "output",
    "display",
    "profiling",
}

_LEGACY_KEYS = {
    "source-file-name",
    "startstep",
    "endStep",
    "sound-speed",
    "length-scale",
    "velocity-scale",
    "density-scale",
    "time-interpolation",
    "filter-source",
    "parallel-IO",
    "receiver-coords",
    "output-name",
    "from-existing-mesh",
    "from-corners",
    "corner-1",
    "corner-2",
    "rotation-axis",
    "rotation-center",
    "thickness-noise",
}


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
        with self.config_file.open("r", encoding="utf-8") as file:
            raw = yaml.safe_load(file) or {}

        if not isinstance(raw, dict):
            raise ConfigError("Configuration root must be a mapping.")

        self._reject_legacy_keys(raw)
        self._reject_unknown_top_level(raw)
        self._reject_removed_options(raw)

        config = AconekoConfig(
            simulation=self._parse_simulation(raw.get("simulation", {})),
            source=self._parse_source(_required_section(raw, "source")),
            source_region=self._parse_source_region(raw.get("source_region", {})),
            acoustic_parameters=self._parse_acoustic_parameters(
                _required_section(raw, "acoustic_parameters")
            ),
            acoustic_analogy=self._parse_acoustic_analogy(
                raw.get("acoustic_analogy", {})
            ),
            rotating_frame=self._parse_rotating_frame(raw.get("rotating_frame", {})),
            streaming=self._parse_streaming(raw.get("streaming", {})),
            parallel=self._parse_parallel(raw.get("parallel", {})),
            receiver=self._parse_receiver(_required_section(raw, "receiver")),
            output=self._parse_output(_required_section(raw, "output")),
            display=self._parse_display(raw.get("display", {})),
            profiling=self._parse_profiling(raw.get("profiling", {})),
            config_file=self.config_file,
        )
        self._validate_cross_section_rules(config)
        return config

    def _reject_unknown_top_level(self, raw: dict[str, Any]):
        unknown = sorted(set(raw) - _ALLOWED_TOP_LEVEL)
        if unknown:
            raise ConfigError(f"Unknown top-level config section(s): {unknown}")

    def _reject_legacy_keys(self, raw: Any, path: str = ""):
        if isinstance(raw, dict):
            for key, value in raw.items():
                key_path = f"{path}.{key}" if path else str(key)
                if key in _LEGACY_KEYS or "-" in str(key):
                    raise ConfigError(
                        f"Unsupported legacy/non-snake_case key '{key_path}'. "
                        "Use the snake_case YAML format only."
                    )
                self._reject_legacy_keys(value, key_path)
        elif isinstance(raw, list):
            for i, value in enumerate(raw):
                self._reject_legacy_keys(value, f"{path}[{i}]")

    def _reject_removed_options(self, raw: dict[str, Any]):
        if "temporal_scheme" in raw:
            raise ConfigError("Do not use a temporal_scheme section.")
        if raw.get("simulation", {}).get("fixed_dt") is not None:
            raise ConfigError("Do not set simulation.fixed_dt.")
        if raw.get("output", {}).get("subtract_mean") is not None:
            raise ConfigError("Do not set output.subtract_mean.")
        if raw.get("display", {}).get("mode") is not None:
            raise ConfigError("Do not set display.mode.")

    def _parse_simulation(self, raw: dict[str, Any]):
        run_mode = str(raw.get("run_mode", "offline")).lower()
        _ensure_choice("simulation.run_mode", run_mode, {"offline", "online"})
        return SimulationConfig(run_mode=run_mode)

    def _parse_source(self, raw: dict[str, Any]):
        mode = str(_required_value(raw, "mode", "source")).lower()
        _ensure_choice("source.mode", mode, {"hdf5_batch", "adios2_stream"})

        hdf5 = None
        adios2 = None
        if mode == "hdf5_batch":
            hdf5 = self._parse_hdf5_source(_required_section(raw, "hdf5", "source"))
        if mode == "adios2_stream":
            adios2 = self._parse_adios2_source(_required_section(raw, "adios2", "source"))

        return SourceConfig(mode=mode, hdf5=hdf5, adios2=adios2)

    def _parse_hdf5_source(self, raw: dict[str, Any]):
        source_file = Path(_required_value(raw, "source_file", "source.hdf5"))
        start_step = int(raw.get("start_step", 1))
        end_step_raw = raw.get("end_step", None)
        end_step = None if end_step_raw is None else int(end_step_raw)
        stride = int(raw.get("stride", 1))
        # Source steps are counted from 1
        if start_step < 1:
            raise ConfigError("source.hdf5.start_step must be >= 1.")
        if end_step is not None and end_step < start_step:
            raise ConfigError("source.hdf5.end_step must be >= start_step or null.")
        if stride < 1:
            raise ConfigError("source.hdf5.stride must be >= 1.")

        filter_raw = raw.get("filter", {})
        filter_config = Hdf5FilterConfig(
            enabled=bool(filter_raw.get("enabled", False)),
            cutoff_frequency=_optional_float(filter_raw.get("cutoff_frequency", None)),
            order=int(filter_raw.get("order", 5)),
        )
        if filter_config.enabled and filter_config.cutoff_frequency is None:
            raise ConfigError("source.hdf5.filter.cutoff_frequency is required when filtering is enabled.")

        interpolation_raw = raw.get("time_interpolation", {})
        time_interpolation = Hdf5TimeInterpolationConfig(
            enabled=bool(interpolation_raw.get("enabled", False))
        )

        return Hdf5SourceConfig(
            source_file=source_file,
            start_step=start_step,
            end_step=end_step,
            stride=stride,
            filter=filter_config,
            time_interpolation=time_interpolation,
        )

    def _parse_adios2_source(self, raw: dict[str, Any]):
        engine = str(raw.get("engine", "sst")).lower()
        if engine != "sst":
            raise ConfigError("Only source.adios2.engine='sst' is supported in v1.")
        data_transport = raw.get("data_transport", None)
        if data_transport is not None:
            data_transport = str(data_transport).strip()
            if not data_transport:
                data_transport = None
        return Adios2SourceConfig(
            io_name=str(raw.get("io_name", "curle_insitu_io")),
            stream_name=str(raw.get("stream_name", "CurleStream")),
            engine=engine,
            data_transport=data_transport,
            open_timeout_secs=float(raw.get("open_timeout_secs", 5.0)),
            static_step_index=int(raw.get("static_step_index", 0)),
        )

    def _parse_source_region(self, raw: dict[str, Any]):
        return SourceRegionConfig(
            min_corner=_parse_optional_vector3(raw.get("min_corner"), (-np.inf, -np.inf, -np.inf), "source_region.min_corner"),
            max_corner=_parse_optional_vector3(raw.get("max_corner"), (np.inf, np.inf, np.inf), "source_region.max_corner"),
        )

    def _parse_acoustic_parameters(self, raw: dict[str, Any]):
        return AcousticParameters(
            sound_speed=float(_required_value(raw, "sound_speed", "acoustic_parameters")),
            length_scale=float(raw.get("length_scale", 1.0)),
            velocity_scale=float(raw.get("velocity_scale", 1.0)),
            density_scale=float(raw.get("density_scale", 1.0)),
        )

    def _parse_acoustic_analogy(self, raw: dict[str, Any]):
        model = str(raw.get("model", "curle")).lower()
        _ensure_choice("acoustic_analogy.model", model, {"curle", "fwh"})
        return AcousticAnalogyConfig(model=model)

    def _parse_rotating_frame(self, raw: dict[str, Any]):
        enabled = bool(raw.get("enabled", False))
        return RotatingFrameConfig(
            enabled=enabled,
            omega=float(raw.get("omega", 0.0)),
            rotation_axis=_parse_optional_vector3(raw.get("rotation_axis"), (0.0, 0.0, 1.0), "rotating_frame.rotation_axis"),
            rotation_center=_parse_optional_vector3(raw.get("rotation_center"), (0.0, 0.0, 0.0), "rotating_frame.rotation_center"),
            thickness_noise=bool(raw.get("thickness_noise", False)),
        )

    def _parse_streaming(self, raw: dict[str, Any]):
        timestep_batch_size = int(raw.get("timestep_batch_size", 2))
        observer_batch_size_raw = raw.get("observer_batch_size", None)
        observer_batch_size = None if observer_batch_size_raw is None else int(observer_batch_size_raw)
        if timestep_batch_size < 2:
            raise ConfigError("streaming.timestep_batch_size must be >= 2.")
        if observer_batch_size is not None and observer_batch_size < 1:
            raise ConfigError("streaming.observer_batch_size must be null or >= 1.")
        return StreamingConfig(
            timestep_batch_size=timestep_batch_size,
            observer_batch_size=observer_batch_size,
        )

    def _parse_parallel(self, raw: dict[str, Any]):
        decomposition = str(raw.get("decomposition", "source")).lower()
        _ensure_choice("parallel.decomposition", decomposition, {"source", "receiver"})
        return ParallelConfig(
            decomposition=decomposition,
            parallel_io=bool(raw.get("parallel_io", False)),
        )

    def _parse_receiver(self, raw: dict[str, Any]):
        receiver_type = str(_required_value(raw, "type", "receiver")).lower()
        _ensure_choice("receiver.type", receiver_type, {"point", "mic_array"})

        if receiver_type == "point":
            point_raw = _required_section(raw, "point", "receiver")
            coords = _parse_receiver_coords(
                _required_value(point_raw, "receiver_coords", "receiver.point")
            )
            return ReceiverConfig(
                type=receiver_type,
                method=None,
                point=PointReceiverConfig(receiver_coords=coords),
            )

        method = str(_required_value(raw, "method", "receiver")).lower()
        _ensure_choice("receiver.method", method, {"from_existing_mesh", "from_corners"})
        if method == "from_existing_mesh":
            mesh_raw = _required_section(raw, "from_existing_mesh", "receiver")
            return ReceiverConfig(
                type=receiver_type,
                method=method,
                from_existing_mesh=ExistingMeshReceiverConfig(
                    existing_mesh=Path(_required_value(mesh_raw, "existing_mesh", "receiver.from_existing_mesh"))
                ),
            )

        corners_raw = _required_section(raw, "from_corners", "receiver")
        return ReceiverConfig(
            type=receiver_type,
            method=method,
            from_corners=CornersReceiverConfig(
                corner_1=_parse_optional_vector3(_required_value(corners_raw, "corner_1", "receiver.from_corners"), None, "receiver.from_corners.corner_1"),
                corner_2=_parse_optional_vector3(_required_value(corners_raw, "corner_2", "receiver.from_corners"), None, "receiver.from_corners.corner_2"),
                n_1=int(_required_value(corners_raw, "n_1", "receiver.from_corners")),
                n_2=int(_required_value(corners_raw, "n_2", "receiver.from_corners")),
            ),
        )

    def _parse_output(self, raw: dict[str, Any]):
        output_format = str(_required_value(raw, "format", "output")).lower()
        _ensure_choice("output.format", output_format, {"npz", "hdf5"})
        update_raw = raw.get("update", {})
        reduction_block_size_raw = update_raw.get("reduction_block_size", 1)
        reduction_block_size = 1 if reduction_block_size_raw is None else int(reduction_block_size_raw)
        xdmf_update_raw = update_raw.get("xdmf_update_interval_steps", None)
        xdmf_update_interval_steps = None if xdmf_update_raw is None else int(xdmf_update_raw)
        update = OutputUpdateConfig(
            enabled=bool(update_raw.get("enabled", True)),
            flush_interval_steps=int(update_raw.get("flush_interval_steps", 1)),
            xdmf_update_interval_steps=xdmf_update_interval_steps,
            reduction_block_size=reduction_block_size,
            atomic_npz=bool(update_raw.get("atomic_npz", True)),
        )
        if update.flush_interval_steps < 1:
            raise ConfigError("output.update.flush_interval_steps must be >= 1.")
        if update.xdmf_update_interval_steps is not None and update.xdmf_update_interval_steps < 1:
            raise ConfigError("output.update.xdmf_update_interval_steps must be null or >= 1.")
        if update.reduction_block_size < 1:
            raise ConfigError("output.update.reduction_block_size must be >= 1.")
        return OutputConfig(
            format=output_format,
            output_file=Path(_required_value(raw, "output_file", "output")),
            write_xdmf=bool(raw.get("write_xdmf", True)),
            update=update,
        )

    def _parse_display(self, raw: dict[str, Any]):
        return DisplayConfig(
            show_progress=bool(raw.get("show_progress", True)),
            refresh_interval=float(raw.get("refresh_interval", 1.0)),
            print_rank=int(raw.get("print_rank", 0)),
        )

    def _parse_profiling(self, raw: dict[str, Any]):
        return ProfilingConfig(enabled=bool(raw.get("enabled", False)))

    def _validate_cross_section_rules(self, config: AconekoConfig):
        if config.source.mode == "hdf5_batch" and config.simulation.run_mode != "offline":
            raise ConfigError("source.mode='hdf5_batch' requires simulation.run_mode='offline'.")
        if config.source.mode == "adios2_stream" and config.simulation.run_mode != "online":
            raise ConfigError("source.mode='adios2_stream' requires simulation.run_mode='online'.")

        if config.acoustic_analogy.model == "curle" and config.rotating_frame.enabled:
            raise ConfigError("acoustic_analogy.model='curle' requires rotating_frame.enabled=false.")
        if config.acoustic_analogy.model == "fwh" and not config.rotating_frame.enabled:
            raise ConfigError("acoustic_analogy.model='fwh' requires rotating_frame.enabled=true.")

        # Receiver decomposition writes parallel HDF5
        if config.parallel.decomposition == "receiver":
            if config.acoustic_analogy.model not in {"curle", "fwh"}:
                raise ConfigError("parallel.decomposition='receiver' supports acoustic_analogy.model='curle' or 'fwh'.")
            if config.output.format != "hdf5":
                raise ConfigError("parallel.decomposition='receiver' requires output.format='hdf5'.")
            if not config.parallel.parallel_io:
                raise ConfigError("parallel.decomposition='receiver' requires parallel.parallel_io=true.")

        if config.receiver.type == "point" and config.output.format != "npz":
            raise ConfigError("receiver.type='point' requires output.format='npz' in v1.")
        if config.receiver.type == "mic_array" and config.output.format != "hdf5":
            raise ConfigError("receiver.type='mic_array' requires output.format='hdf5'.")

        if config.output.format == "npz" and config.parallel.parallel_io:
            raise ConfigError("parallel.parallel_io=true is only valid for HDF5 output.")


def _required_section(raw: dict[str, Any], key: str, parent: str | None = None):
    label = f"{parent}.{key}" if parent else key
    value = raw.get(key, None)
    if value is None:
        raise ConfigError(f"Missing required section '{label}'.")
    if not isinstance(value, dict):
        raise ConfigError(f"Section '{label}' must be a mapping.")
    return value


def _required_value(raw: dict[str, Any], key: str, parent: str):
    if key not in raw or raw[key] is None:
        raise ConfigError(f"Missing required value '{parent}.{key}'.")
    return raw[key]


def _ensure_choice(name: str, value: str, allowed: set[str]):
    if value not in allowed:
        raise ConfigError(f"{name} must be one of {sorted(allowed)}, got '{value}'.")


def _optional_float(value: Any):
    return None if value is None else float(value)


def _parse_optional_vector3(value: Any, default: tuple[float, float, float] | None, name: str):
    if value is None:
        if default is None:
            raise ConfigError(f"{name} is required.")
        return default
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ConfigError(f"{name} must be a list of three numbers.")
    return (float(value[0]), float(value[1]), float(value[2]))


def _parse_receiver_coords(value: Any):
    if not isinstance(value, (list, tuple)) or len(value) == 0:
        raise ConfigError("receiver.point.receiver_coords must be a non-empty list of [x, y, z].")
    return tuple(_parse_optional_vector3(item, None, "receiver.point.receiver_coords[]") for item in value)
