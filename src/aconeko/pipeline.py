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
from .writers import DirectivitySignalWriter, Hdf5MicArrayWriter, NpzSignalWriter, ParallelHdf5MicArrayWriter


@dataclass
class AcousticPipelineFactory:
    """
    A class to build the reader, receivers, geometry, analogy and writer of a run from its configuration.
    """

    config: AconekoConfig
    force_serial: bool = False

    def create_processor(self):
        mpi_context = self.create_mpi_context()
        profiler = TimeProfiler(enabled=self.config.profiling.enabled)

        acoustic_analogy = self.create_acoustic_analogy()
        acoustic_analogy.profiler = profiler

        return AcousticStreamingProcessor(
            config=self.config,
            source_reader=self.create_source_reader(mpi_context),
            receiver_provider=ReceiverProvider(self.config),
            geometry_model=self.create_geometry_model(),
            temporal_scheme=FixedDtTemporalScheme(),
            acoustic_analogy=acoustic_analogy,
            writer=self.create_writer(mpi_context),
            mpi_context=mpi_context,
            progress_reporter=ProgressReporter(self.config),
            profiler=profiler,
        )

    def create_mpi_context(self):
        print_rank = self.config.display.print_rank
        context = MpiContext(force_serial=self.force_serial, print_rank=print_rank)
        if context.comm is not None and self.config.source.mode == "adios2_stream":
            # Own communicator for an online run with an ADIOS2 stream
            world = context.comm
            context = MpiContext(comm=world.Split(1, world.Get_rank()), print_rank=print_rank)
        if not 0 <= print_rank < context.size:
            raise ValueError(f"display.print_rank must be between 0 and {context.size - 1}, got {print_rank}.")
        return context

    def create_source_reader(self, mpi_context: MpiContext):
        # Layout of the source data that the model reads
        permeable = self.config.acoustic_analogy.model == "fwh_permeable"
        if self.config.source.mode == "hdf5_batch":
            return Hdf5BatchSourceReader(self.config, comm=mpi_context.comm, permeable=permeable)
        return Adios2StreamSourceReader(self.config, comm=mpi_context.comm, permeable=permeable)

    def create_geometry_model(self):
        if self.config.acoustic_analogy.model == "fwh":
            return RotatingReferenceFrameGeometryModel(
                self.config.acoustic_parameters,
                self.config.rotating_frame,
            )
        return StationaryGeometryModel(self.config.acoustic_parameters)

    def create_acoustic_analogy(self):
        if self.config.acoustic_analogy.model == "curle":
            return CurleAnalogy(self.config)
        if self.config.acoustic_analogy.model == "fwh":
            return FwhAnalogy(self.config)
        return PermeableFwhAnalogy(self.config)

    def create_writer(self, mpi_context: MpiContext):
        if self.config.receiver.type == "directivity":
            return DirectivitySignalWriter(self.config)
        if self.config.output_format == "npz":
            return NpzSignalWriter(self.config)
        if self.config.parallel.parallel_io:
            return ParallelHdf5MicArrayWriter(self.config, mpi_context=mpi_context)
        return Hdf5MicArrayWriter(self.config)
