"""
Pipeline of an aconeko run, built from its configuration.
"""

from __future__ import annotations

from dataclasses import dataclass

from .acoustic_analogy import CurleAnalogy, FwhAnalogy, PermeableFwhAnalogy
from .data import AconekoConfig
from .geometry import RotatingReferenceFrameGeometryModel, StationaryGeometryModel
from .mpi_utils import MpiContext
from .processor import AcousticStreamingProcessor
from .profiling import TimeProfiler
from .progress import ProgressReporter
from .receivers import ReceiverProvider
from .source_readers import Adios2StreamSourceReader, Hdf5BatchSourceReader
from .temporal_scheme import FixedDtTemporalScheme
from .writers import Hdf5MicArrayWriter, NpzSignalWriter, ParallelHdf5MicArrayWriter


@dataclass
class AcousticPipelineFactory:
    """
    A class to build the reader, receivers, geometry, analogy and writer of a run from its configuration.
    """

    config: AconekoConfig
    force_serial: bool = False

    def create_processor(self):
        mpi_context = self.create_mpi_context(self.config)
        profiler = TimeProfiler(enabled=self.config.profiling.enabled)

        acoustic_analogy = self.create_acoustic_analogy(self.config)
        acoustic_analogy.profiler = profiler

        return AcousticStreamingProcessor(
            config=self.config,
            source_reader=self.create_source_reader(self.config, mpi_context),
            source_reader_factory=lambda config: self.create_source_reader(config, mpi_context),
            receiver_provider=ReceiverProvider(self.config),
            geometry_model=self.create_geometry_model(self.config),
            temporal_scheme=self.create_temporal_scheme(),
            acoustic_analogy=acoustic_analogy,
            writer=self.create_writer(self.config, mpi_context),
            mpi_context=mpi_context,
            progress_reporter=ProgressReporter(self.config),
            profiler=profiler,
        )

    def create_mpi_context(self, config: AconekoConfig):
        context = MpiContext(force_serial=self.force_serial)
        if (
            context.comm is not None
            and config.simulation.run_mode == "online"
            and config.source.mode == "adios2_stream"
        ):
            # Own communicator for an online run with an ADIOS2 stream
            world = context.comm
            return MpiContext(comm=world.Split(1, world.Get_rank()))
        return context

    def create_source_reader(self, config: AconekoConfig, mpi_context: MpiContext):
        if config.source.mode == "hdf5_batch":
            return Hdf5BatchSourceReader(config, comm=mpi_context.comm)
        if config.source.mode == "adios2_stream":
            return Adios2StreamSourceReader(config, comm=mpi_context.comm)
        raise ValueError(f"Unsupported source mode: {config.source.mode}")

    def create_geometry_model(self, config: AconekoConfig):
        if config.rotating_frame.enabled:
            return RotatingReferenceFrameGeometryModel(
                config.acoustic_parameters,
                config.rotating_frame,
            )
        return StationaryGeometryModel(config.acoustic_parameters)

    def create_temporal_scheme(self):
        return FixedDtTemporalScheme()

    def create_acoustic_analogy(self, config: AconekoConfig):
        if config.acoustic_analogy.model == "curle":
            return CurleAnalogy(config)
        if config.acoustic_analogy.model == "fwh":
            return FwhAnalogy(config)
        if config.acoustic_analogy.model == "fwh_permeable":
            return PermeableFwhAnalogy(config)
        raise ValueError(f"Unsupported acoustic model: {config.acoustic_analogy.model}")

    def create_writer(self, config: AconekoConfig, mpi_context: MpiContext):
        if config.output.format == "npz":
            return NpzSignalWriter(config)
        if config.output.format == "hdf5" and config.parallel.parallel_io:
            return ParallelHdf5MicArrayWriter(config, mpi_context=mpi_context)
        if config.output.format == "hdf5":
            return Hdf5MicArrayWriter(config)
        raise ValueError(f"Unsupported output format: {config.output.format}")
