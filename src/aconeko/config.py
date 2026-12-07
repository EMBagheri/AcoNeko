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
    SimulationConfig,
    SourceConfig,
    SourceRegionConfig,
    StreamingConfig,
)
from .directivity import (
    BAND_FRACTIONS,
    PRESET_KINDS,
    DirectivityPresetError,
    build_directivity_preset,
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

        self._reject_unknown_top_level(raw)

        config = AconekoConfig(
            simulation=self._parse_simulation(_optional_section(raw, "simulation")),
            source=self._parse_source(_required_section(raw, "source")),
            source_region=self._parse_source_region(_optional_section(raw, "source_region")),
            acoustic_parameters=self._parse_acoustic_parameters(
                _required_section(raw, "acoustic_parameters")
            ),
            acoustic_analogy=self._parse_acoustic_analogy(
                _optional_section(raw, "acoustic_analogy")
            ),
            rotating_frame=self._parse_rotating_frame(_optional_section(raw, "rotating_frame")),
            streaming=self._parse_streaming(_optional_section(raw, "streaming")),
            parallel=self._parse_parallel(_optional_section(raw, "parallel")),
            receiver=self._parse_receiver(_required_section(raw, "receiver")),
            output=self._parse_output(_required_section(raw, "output")),
            display=self._parse_display(_optional_section(raw, "display")),
            profiling=self._parse_profiling(_optional_section(raw, "profiling")),
            config_file=self.config_file,
        )
        self._validate_cross_section_rules(config)
        return config

    def _reject_unknown_top_level(self, raw: dict[str, Any]):
        unknown = sorted(set(raw) - _ALLOWED_TOP_LEVEL)
        if unknown:
            raise ConfigError(f"Unknown top-level config section(s): {unknown}")

    def _parse_simulation(self, raw: dict[str, Any]):
        _reject_unknown_keys(raw, {"run_mode"}, "simulation")
        run_mode = str(raw.get("run_mode", "offline")).lower()
        _ensure_choice("simulation.run_mode", run_mode, {"offline", "online"})
        return SimulationConfig(run_mode=run_mode)

    def _parse_source(self, raw: dict[str, Any]):
        _reject_unknown_keys(raw, {"mode", "hdf5", "adios2"}, "source")
        mode = str(_required_value(raw, "mode", "source")).lower()
        _ensure_choice("source.mode", mode, {"hdf5_batch", "adios2_stream"})

        # Check the hdf5 and the adios2 section, whichever mode is active
        parsed_hdf5 = (
            self._parse_hdf5_source(_optional_section(raw, "hdf5", "source"))
            if "hdf5" in raw
            else None
        )
        parsed_adios2 = (
            self._parse_adios2_source(_optional_section(raw, "adios2", "source"))
            if "adios2" in raw
            else None
        )
        hdf5 = None
        adios2 = None
        if mode == "hdf5_batch":
            if parsed_hdf5 is None:
                _required_section(raw, "hdf5", "source")
            hdf5 = parsed_hdf5
        if mode == "adios2_stream":
            if parsed_adios2 is None:
                _required_section(raw, "adios2", "source")
            adios2 = parsed_adios2

        return SourceConfig(mode=mode, hdf5=hdf5, adios2=adios2)

    def _parse_hdf5_source(self, raw: dict[str, Any]):
        _reject_unknown_keys(
            raw,
            {
                "source_file",
                "start_step",
                "end_step",
                "stride",
                "filter",
                "time_interpolation",
            },
            "source.hdf5",
        )
        source_file = Path(_required_value(raw, "source_file", "source.hdf5"))
        start_step = _parse_strict_integer(
            raw.get("start_step", 1), "source.hdf5.start_step"
        )
        end_step_raw = raw.get("end_step", None)
        end_step = (
            None
            if end_step_raw is None
            else _parse_strict_integer(
                end_step_raw, "source.hdf5.end_step"
            )
        )
        stride = _parse_strict_integer(
            raw.get("stride", 1), "source.hdf5.stride"
        )
        # Source steps are counted from 1
        if start_step < 1:
            raise ConfigError("source.hdf5.start_step must be >= 1.")
        if end_step is not None and end_step < start_step:
            raise ConfigError("source.hdf5.end_step must be >= start_step or null.")
        if stride < 1:
            raise ConfigError("source.hdf5.stride must be >= 1.")

        filter_raw = raw.get("filter", {})
        if not isinstance(filter_raw, dict):
            raise ConfigError("Section 'source.hdf5.filter' must be a mapping.")
        _reject_unknown_keys(
            filter_raw,
            {"enabled", "cutoff_frequency", "order"},
            "source.hdf5.filter",
        )
        filter_config = Hdf5FilterConfig(
            enabled=_parse_bool(
                filter_raw.get("enabled", False),
                "source.hdf5.filter.enabled",
            ),
            cutoff_frequency=_optional_float(filter_raw.get("cutoff_frequency", None)),
            order=_parse_strict_integer(
                filter_raw.get("order", 5), "source.hdf5.filter.order"
            ),
        )
        if filter_config.enabled and filter_config.cutoff_frequency is None:
            raise ConfigError("source.hdf5.filter.cutoff_frequency is required when filtering is enabled.")

        interpolation_raw = raw.get("time_interpolation", {})
        if not isinstance(interpolation_raw, dict):
            raise ConfigError(
                "Section 'source.hdf5.time_interpolation' must be a mapping."
            )
        _reject_unknown_keys(
            interpolation_raw,
            {"enabled"},
            "source.hdf5.time_interpolation",
        )
        time_interpolation = Hdf5TimeInterpolationConfig(
            enabled=_parse_bool(
                interpolation_raw.get("enabled", False),
                "source.hdf5.time_interpolation.enabled",
            )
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
        _reject_unknown_keys(
            raw,
            {
                "io_name",
                "stream_name",
                "data_transport",
                "open_timeout_secs",
            },
            "source.adios2",
        )
        data_transport = raw.get("data_transport", None)
        if data_transport is not None:
            data_transport = str(data_transport).strip()
            if not data_transport:
                data_transport = None
        try:
            open_timeout_secs = float(raw.get("open_timeout_secs", 5.0))
        except (TypeError, ValueError, OverflowError) as error:
            raise ConfigError(
                "source.adios2.open_timeout_secs must be positive and finite."
            ) from error
        if not np.isfinite(open_timeout_secs) or open_timeout_secs <= 0.0:
            raise ConfigError(
                "source.adios2.open_timeout_secs must be positive and finite."
            )

        return Adios2SourceConfig(
            io_name=str(raw.get("io_name", "curle_insitu_io")),
            stream_name=str(raw.get("stream_name", "CurleStream")),
            data_transport=data_transport,
            open_timeout_secs=open_timeout_secs,
        )

    def _parse_source_region(self, raw: dict[str, Any]):
        _reject_unknown_keys(raw, {"min_corner", "max_corner"}, "source_region")
        return SourceRegionConfig(
            min_corner=_parse_optional_vector3(raw.get("min_corner"), (-np.inf, -np.inf, -np.inf), "source_region.min_corner"),
            max_corner=_parse_optional_vector3(raw.get("max_corner"), (np.inf, np.inf, np.inf), "source_region.max_corner"),
        )

    def _parse_acoustic_parameters(self, raw: dict[str, Any]):
        _reject_unknown_keys(
            raw,
            {
                "sound_speed",
                "length_scale",
                "velocity_scale",
                "density_scale",
                "density",
            },
            "acoustic_parameters",
        )
        return AcousticParameters(
            sound_speed=float(
                _required_value(raw, "sound_speed", "acoustic_parameters")
            ),
            length_scale=float(raw.get("length_scale", 1.0)),
            velocity_scale=float(raw.get("velocity_scale", 1.0)),
            density_scale=float(raw.get("density_scale", 1.0)),
            density=float(raw.get("density", 1.0)),
        )

    def _parse_acoustic_analogy(self, raw: dict[str, Any]):
        _reject_unknown_keys(raw, {"model"}, "acoustic_analogy")
        model = str(raw.get("model", "curle")).lower()
        _ensure_choice("acoustic_analogy.model", model, {"curle", "fwh", "fwh_permeable"})
        return AcousticAnalogyConfig(model=model)

    def _parse_rotating_frame(self, raw: dict[str, Any]):
        _reject_unknown_keys(
            raw,
            {
                "enabled",
                "omega",
                "rotation_axis",
                "rotation_center",
                "thickness_noise",
            },
            "rotating_frame",
        )
        enabled = _parse_bool(raw.get("enabled", False), "rotating_frame.enabled")
        return RotatingFrameConfig(
            enabled=enabled,
            omega=float(raw.get("omega", 0.0)),
            rotation_axis=_parse_optional_vector3(raw.get("rotation_axis"), (0.0, 0.0, 1.0), "rotating_frame.rotation_axis"),
            rotation_center=_parse_optional_vector3(raw.get("rotation_center"), (0.0, 0.0, 0.0), "rotating_frame.rotation_center"),
            thickness_noise=_parse_bool(
                raw.get("thickness_noise", False),
                "rotating_frame.thickness_noise",
            ),
        )

    def _parse_streaming(self, raw: dict[str, Any]):
        _reject_unknown_keys(
            raw,
            {"timestep_batch_size", "observer_batch_size"},
            "streaming",
        )
        timestep_batch_size = _parse_strict_integer(
            raw.get("timestep_batch_size", 2),
            "streaming.timestep_batch_size",
        )
        observer_batch_size_raw = raw.get("observer_batch_size", None)
        observer_batch_size = (
            None
            if observer_batch_size_raw is None
            else _parse_strict_integer(
                observer_batch_size_raw,
                "streaming.observer_batch_size",
            )
        )
        if timestep_batch_size < 2:
            raise ConfigError("streaming.timestep_batch_size must be >= 2.")
        if observer_batch_size is not None and observer_batch_size < 1:
            raise ConfigError("streaming.observer_batch_size must be null or >= 1.")
        return StreamingConfig(
            timestep_batch_size=timestep_batch_size,
            observer_batch_size=observer_batch_size,
        )

    def _parse_parallel(self, raw: dict[str, Any]):
        _reject_unknown_keys(
            raw,
            {"decomposition", "parallel_io"},
            "parallel",
        )
        decomposition = str(raw.get("decomposition", "source")).lower()
        _ensure_choice("parallel.decomposition", decomposition, {"source", "receiver"})
        return ParallelConfig(
            decomposition=decomposition,
            parallel_io=_parse_bool(
                raw.get("parallel_io", False),
                "parallel.parallel_io",
            ),
        )

    def _parse_receiver(self, raw: dict[str, Any]):
        _reject_unknown_keys(
            raw,
            {
                "type",
                "method",
                "point",
                "from_existing_mesh",
                "from_corners",
                "directivity",
            },
            "receiver",
        )
        receiver_type = str(_required_value(raw, "type", "receiver")).lower()
        _ensure_choice(
            "receiver.type", receiver_type, {"point", "mic_array", "directivity"}
        )
        configured_method = None
        if "method" in raw:
            configured_method = str(raw["method"]).lower()
            _ensure_choice(
                "receiver.method",
                configured_method,
                {"from_existing_mesh", "from_corners"},
            )

        point = None
        if "point" in raw:
            point_raw = _optional_section(raw, "point", "receiver")
            _reject_unknown_keys(
                point_raw,
                {"receiver_coords"},
                "receiver.point",
            )
            point = PointReceiverConfig(
                receiver_coords=_parse_receiver_coords(
                    _required_value(
                        point_raw, "receiver_coords", "receiver.point"
                    )
                ),
            )

        existing_mesh = None
        if "from_existing_mesh" in raw:
            mesh_raw = _optional_section(
                raw, "from_existing_mesh", "receiver"
            )
            _reject_unknown_keys(
                mesh_raw,
                {"existing_mesh"},
                "receiver.from_existing_mesh",
            )
            mesh_path = Path(
                _required_value(
                    mesh_raw,
                    "existing_mesh",
                    "receiver.from_existing_mesh",
                )
            ).expanduser()
            # A relative mesh path starts at the folder of the YAML file
            if not mesh_path.is_absolute():
                mesh_path = self.config_file.resolve().parent / mesh_path
            existing_mesh = ExistingMeshReceiverConfig(
                existing_mesh=mesh_path.resolve(strict=False)
            )

        corners = None
        if "from_corners" in raw:
            corners_raw = _optional_section(raw, "from_corners", "receiver")
            _reject_unknown_keys(
                corners_raw,
                {"corner_1", "corner_2", "n_1", "n_2"},
                "receiver.from_corners",
            )
            corners = CornersReceiverConfig(
                corner_1=_parse_optional_vector3(
                    _required_value(
                        corners_raw, "corner_1", "receiver.from_corners"
                    ),
                    None,
                    "receiver.from_corners.corner_1",
                ),
                corner_2=_parse_optional_vector3(
                    _required_value(
                        corners_raw, "corner_2", "receiver.from_corners"
                    ),
                    None,
                    "receiver.from_corners.corner_2",
                ),
                n_1=_parse_strict_integer(
                    _required_value(
                        corners_raw, "n_1", "receiver.from_corners"
                    ),
                    "receiver.from_corners.n_1",
                ),
                n_2=_parse_strict_integer(
                    _required_value(
                        corners_raw, "n_2", "receiver.from_corners"
                    ),
                    "receiver.from_corners.n_2",
                ),
            )

        directivity = None
        if "directivity" in raw:
            directivity = self._parse_directivity(
                _optional_section(raw, "directivity", "receiver")
            )

        # Point and directivity receivers need no method
        if receiver_type == "point":
            if point is None:
                _required_section(raw, "point", "receiver")
            return ReceiverConfig(
                type=receiver_type,
                method=None,
                point=point,
            )

        if receiver_type == "directivity":
            if directivity is None:
                _required_section(raw, "directivity", "receiver")
            return ReceiverConfig(
                type=receiver_type,
                method=None,
                directivity=directivity,
            )

        if configured_method is None:
            _required_value(raw, "method", "receiver")
        method = configured_method
        if method == "from_existing_mesh":
            if existing_mesh is None:
                _required_section(raw, "from_existing_mesh", "receiver")
            return ReceiverConfig(
                type=receiver_type,
                method=method,
                from_existing_mesh=existing_mesh,
            )

        if corners is None:
            _required_section(raw, "from_corners", "receiver")
        return ReceiverConfig(
            type=receiver_type,
            method=method,
            from_corners=corners,
        )

    def _parse_directivity(self, raw: dict[str, Any]):
        """
        Parses an arc, circle or hemisphere of directivity receivers.
        """

        label = "receiver.directivity"
        kind = str(_required_value(raw, "kind", label)).lower()
        _ensure_choice(f"{label}.kind", kind, set(PRESET_KINDS))
        # A hemisphere has a polar axis, an arc or circle a plane normal
        axis_key = "polar_axis" if kind == "hemisphere" else "plane_normal"
        allowed = {
            "kind",
            "center_m",
            "radius_m",
            axis_key,
            "reference_direction",
            "samples",
            "bands",
            "reference_pressure_pa",
        }
        if kind == "arc":
            allowed.add("angular_span_deg")
        _reject_unknown_keys(raw, allowed, label)

        center = _parse_finite_vector3(
            _required_value(raw, "center_m", label), f"{label}.center_m"
        )
        radius = _parse_finite_float(
            _required_value(raw, "radius_m", label), f"{label}.radius_m"
        )
        axis = _parse_finite_vector3(
            raw.get(axis_key, (0.0, 0.0, 1.0)), f"{label}.{axis_key}"
        )
        reference = _parse_finite_vector3(
            raw.get("reference_direction", (1.0, 0.0, 0.0)),
            f"{label}.reference_direction",
        )

        # samples is [n_angles], or [n_polar, n_azimuth] for a hemisphere
        expected_samples = 2 if kind == "hemisphere" else 1
        samples_raw = raw.get("samples", None)
        if (
            not isinstance(samples_raw, (list, tuple))
            or len(samples_raw) != expected_samples
            or any(
                not _is_strict_integer(value) or int(value) < 1
                for value in samples_raw
            )
        ):
            shape = "[n_polar, n_azimuth]" if kind == "hemisphere" else "[n_angles]"
            raise ConfigError(
                f"{label}.samples must be {shape} with positive integer "
                f"counts for a '{kind}' preset, got {samples_raw!r}."
            )
        samples = tuple(int(value) for value in samples_raw)

        span = None
        if kind == "arc":
            span_raw = _required_value(raw, "angular_span_deg", label)
            if (
                not isinstance(span_raw, (list, tuple))
                or len(span_raw) != 2
                or any(isinstance(value, bool) for value in span_raw)
            ):
                raise ConfigError(
                    f"{label}.angular_span_deg must be a two-element "
                    "[first_deg, last_deg] list."
                )
            span = (
                _parse_finite_float(span_raw[0], f"{label}.angular_span_deg[0]"),
                _parse_finite_float(span_raw[1], f"{label}.angular_span_deg[1]"),
            )

        bands = str(raw.get("bands", "third_octave")).lower()
        _ensure_choice(f"{label}.bands", bands, set(BAND_FRACTIONS))

        reference_pressure = _parse_finite_float(
            raw.get("reference_pressure_pa", 2.0e-5),
            f"{label}.reference_pressure_pa",
        )
        if reference_pressure <= 0.0:
            raise ConfigError(
                f"{label}.reference_pressure_pa must be strictly positive, "
                f"got {reference_pressure!r}."
            )

        directivity = DirectivityReceiverConfig(
            kind=kind,
            center_m=center,
            radius_m=radius,
            samples=samples,
            plane_normal=None if kind == "hemisphere" else axis,
            polar_axis=axis if kind == "hemisphere" else None,
            reference_direction=reference,
            angular_span_deg=span,
            bands=bands,
            reference_pressure_pa=reference_pressure,
        )
        # Build the receiver points once to check the preset
        try:
            build_directivity_preset(directivity)
        except DirectivityPresetError as error:
            raise ConfigError(f"{label}: {error}") from error
        return directivity

    def _parse_output(self, raw: dict[str, Any]):
        _reject_unknown_keys(
            raw,
            {"format", "output_file", "write_xdmf", "hdf5_dtype", "update"},
            "output",
        )
        output_format = str(_required_value(raw, "format", "output")).lower()
        _ensure_choice("output.format", output_format, {"npz", "hdf5"})
        hdf5_dtype = str(raw.get("hdf5_dtype", "float32")).lower()
        _ensure_choice("output.hdf5_dtype", hdf5_dtype, {"float32", "float64"})
        update_raw = raw.get("update", {})
        if not isinstance(update_raw, dict):
            raise ConfigError("Section 'output.update' must be a mapping.")
        _reject_unknown_keys(
            update_raw,
            {
                "enabled",
                "flush_interval_steps",
                "xdmf_update_interval_steps",
                "reduction_block_size",
                "atomic_npz",
            },
            "output.update",
        )
        reduction_block_size_raw = update_raw.get("reduction_block_size", 1)
        reduction_block_size = (
            1
            if reduction_block_size_raw is None
            else _parse_strict_integer(
                reduction_block_size_raw,
                "output.update.reduction_block_size",
            )
        )
        xdmf_update_raw = update_raw.get("xdmf_update_interval_steps", None)
        xdmf_update_interval_steps = (
            None
            if xdmf_update_raw is None
            else _parse_strict_integer(
                xdmf_update_raw,
                "output.update.xdmf_update_interval_steps",
            )
        )
        update = OutputUpdateConfig(
            enabled=_parse_bool(
                update_raw.get("enabled", True), "output.update.enabled"
            ),
            flush_interval_steps=_parse_strict_integer(
                update_raw.get("flush_interval_steps", 1),
                "output.update.flush_interval_steps",
            ),
            xdmf_update_interval_steps=xdmf_update_interval_steps,
            reduction_block_size=reduction_block_size,
            atomic_npz=_parse_bool(
                update_raw.get("atomic_npz", True), "output.update.atomic_npz"
            ),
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
            write_xdmf=_parse_bool(
                raw.get("write_xdmf", True), "output.write_xdmf"
            ),
            hdf5_dtype=hdf5_dtype,
            update=update,
        )

    def _parse_display(self, raw: dict[str, Any]):
        _reject_unknown_keys(
            raw,
            {"show_progress", "refresh_interval", "print_rank"},
            "display",
        )
        return DisplayConfig(
            show_progress=_parse_bool(
                raw.get("show_progress", True), "display.show_progress"
            ),
            refresh_interval=float(raw.get("refresh_interval", 1.0)),
            print_rank=_parse_strict_integer(
                raw.get("print_rank", 0), "display.print_rank"
            ),
        )

    def _parse_profiling(self, raw: dict[str, Any]):
        _reject_unknown_keys(raw, {"enabled"}, "profiling")
        return ProfilingConfig(
            enabled=_parse_bool(raw.get("enabled", False), "profiling.enabled")
        )

    def _validate_cross_section_rules(self, config: AconekoConfig):
        if config.source.mode == "hdf5_batch" and config.simulation.run_mode != "offline":
            raise ConfigError("source.mode='hdf5_batch' requires simulation.run_mode='offline'.")
        if config.source.mode == "adios2_stream" and config.simulation.run_mode != "online":
            raise ConfigError("source.mode='adios2_stream' requires simulation.run_mode='online'.")

        if config.acoustic_analogy.model == "curle" and config.rotating_frame.enabled:
            raise ConfigError("acoustic_analogy.model='curle' requires rotating_frame.enabled=false.")
        if config.acoustic_analogy.model == "fwh" and not config.rotating_frame.enabled:
            raise ConfigError("acoustic_analogy.model='fwh' requires rotating_frame.enabled=true.")
        if config.acoustic_analogy.model == "fwh_permeable" and config.rotating_frame.enabled:
            raise ConfigError("acoustic_analogy.model='fwh_permeable' requires rotating_frame.enabled=false.")

        # Sound speed, scales and density must be positive and finite
        sound_speed = float(config.acoustic_parameters.sound_speed)
        if sound_speed <= 0.0:
            raise ConfigError("acoustic_parameters.sound_speed must be positive.")
        if config.acoustic_analogy.model == "fwh_permeable":
            if not np.isfinite(sound_speed):
                raise ConfigError("acoustic_parameters.sound_speed must be finite.")
            for name in ("length_scale", "velocity_scale", "density_scale", "density"):
                if float(getattr(config.acoustic_parameters, name)) <= 0.0:
                    raise ConfigError(
                        f"acoustic_parameters.{name} must be positive for "
                        "acoustic_analogy.model='fwh_permeable'."
                    )
            for name in ("length_scale", "velocity_scale", "density_scale", "density"):
                if not np.isfinite(float(getattr(config.acoustic_parameters, name))):
                    raise ConfigError(
                        f"acoustic_parameters.{name} must be finite for "
                        "acoustic_analogy.model='fwh_permeable'."
                    )

        if not np.isfinite(sound_speed):
            raise ConfigError("acoustic_parameters.sound_speed must be finite.")
        for name in ("length_scale", "velocity_scale", "density_scale", "density"):
            value = float(getattr(config.acoustic_parameters, name))
            if value <= 0.0:
                raise ConfigError(f"acoustic_parameters.{name} must be positive.")
            if not np.isfinite(value):
                raise ConfigError(f"acoustic_parameters.{name} must be finite.")

        # Receiver decomposition writes parallel HDF5
        if config.parallel.decomposition == "receiver":
            if config.output.format != "hdf5":
                raise ConfigError("parallel.decomposition='receiver' requires output.format='hdf5'.")
            if not config.parallel.parallel_io:
                raise ConfigError("parallel.decomposition='receiver' requires parallel.parallel_io=true.")

        if config.receiver.type in {"point", "directivity"} and config.output.format != "npz":
            raise ConfigError(
                f"receiver.type='{config.receiver.type}' requires output.format='npz'."
            )
        if config.receiver.type == "mic_array" and config.output.format != "hdf5":
            raise ConfigError("receiver.type='mic_array' requires output.format='hdf5'.")

        if config.output.format == "npz" and config.parallel.parallel_io:
            raise ConfigError("parallel.parallel_io=true is only valid for HDF5 output.")


def _optional_section(raw: dict[str, Any], key: str, parent: str | None = None):
    """
    Returns an optional section, an empty dict if it is missing or empty.
    """

    label = f"{parent}.{key}" if parent else key
    value = raw.get(key, None)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigError(f"Section '{label}' must be a mapping.")
    return value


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


def _reject_unknown_keys(raw: Mapping[Any, Any], allowed: set[str], path: str):
    """
    Raises ConfigError for an unknown entry of a section, named by its full path.
    """

    unknown = sorted(str(key) for key in raw if str(key) not in allowed)
    if not unknown:
        return
    key_path = f"{path}.{unknown[0]}" if path else unknown[0]
    raise ConfigError(
        f"Unknown configuration key '{key_path}'. Allowed keys under "
        f"'{path}': {', '.join(sorted(allowed))}."
    )



def _parse_finite_vector3(value: Any, name: str) -> tuple[float, float, float]:
    vector = _parse_optional_vector3(value, None, name)
    if not np.all(np.isfinite(vector)):
        raise ConfigError(f"{name} must contain three finite values.")
    return vector


def _parse_bool(value: Any, name: str) -> bool:

    if not isinstance(value, (bool, np.bool_)):
        raise ConfigError(f"{name} must be a boolean, got {value!r}.")
    return bool(value)


def _parse_finite_float(value: Any, name: str) -> float:

    if isinstance(value, (bool, np.bool_)):
        raise ConfigError(f"{name} must be a finite number, got {value!r}.")
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ConfigError(
            f"{name} must be a finite number, got {value!r}."
        ) from error
    if not np.isfinite(parsed):
        raise ConfigError(f"{name} must be finite, got {value!r}.")
    return parsed


def _optional_float(value: Any):
    return None if value is None else float(value)


def _is_strict_integer(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.bool_)
    )


def _parse_strict_integer(value: Any, name: str) -> int:

    if not _is_strict_integer(value):
        raise ConfigError(f"{name} must be an integer, got {value!r}.")
    return int(value)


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
