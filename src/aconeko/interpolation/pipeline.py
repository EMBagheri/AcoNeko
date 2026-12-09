"""
Pipeline of an aconeko-interpolate run, built from its case file.
"""

from __future__ import annotations

from .data import LIGHTHILL, InterpolationCase
from .engine import InterpolationProcessor, Interpolator
from .mesh import GENERATED_REGIONS, AcousticMesh, generate_structured_mesh, read_cfs_mesh
from .source_reader import VolumeSourceReader
from .writer import UNITS, CfsSourceWriter


class InterpolationPipelineFactory:
    """
    A class to build the acoustic mesh, source reader, interpolator and writer of a case.

    Parameters
    ----------
    case : InterpolationCase
        Settings of the case file.
    overwrite : bool
        Replace an existing output file.
    """

    def __init__(self, case: InterpolationCase, overwrite: bool):
        self.case = case
        self.overwrite = overwrite

    def create_processor(self) -> InterpolationProcessor:
        """
        Builds the components one after another and prints a line on each.
        """

        mesh = self.create_mesh()
        print(f"acoustic mesh: {mesh.n_nodes} nodes, {mesh.n_cells} cells, regions {[name for name, _, _ in mesh.regions]}")
        source_reader = VolumeSourceReader(self.case.source)
        try:
            interpolator = self.create_interpolator(source_reader, mesh)
            attributes = interpolator.setup.attributes
            print(
                f"source: {attributes.source_kind}, {attributes.resolved_element_type} elements, "
                f"{attributes.nel_global} elements, {attributes.expected_dynamic_steps} records, "
                f"dt {attributes.source_dt:.9g} s"
            )
            if interpolator.fir is None:
                print("time: 1:1, no filter")
            else:
                fir = interpolator.fir
                print(
                    f"time: L/M {fir.up}/{fir.down}, {len(fir.coefficients)} FIR taps, "
                    f"passband {fir.passband_hz:.6g} Hz, stopband "
                    f"{fir.measured_stopband_db:.4g} dB, ripple {fir.passband_ripple_db:.3g} dB"
                )
            print(
                f"output: {interpolator.output_count} acoustic steps of {interpolator.acoustic_dt:.9g} s "
                f"from t = {interpolator.first_output_time:.9g} s"
            )
            writer = self.create_writer(mesh, attributes.source_kind)
        except BaseException:
            source_reader.close()
            raise
        return InterpolationProcessor(source_reader, interpolator, writer)

    def create_mesh(self) -> AcousticMesh:
        # Read the acoustic mesh from the CFS file or generate it
        if self.case.acoustic_mesh.file is not None:
            return read_cfs_mesh(self.case.acoustic_mesh.file)
        return generate_structured_mesh(self.case.acoustic_mesh.structured)

    def create_interpolator(self, source_reader: VolumeSourceReader, mesh: AcousticMesh) -> Interpolator:
        attributes, static = source_reader.read_setup()
        if attributes.source_kind != LIGHTHILL and self.case.interpolation.h_integral_floor is not None:
            raise ValueError("interpolation.h_integral_floor applies to Lighthill sources only.")
        interpolator = Interpolator(
            attributes, static, mesh, self.case.interpolation, self.case.resampling, self.case.fade_in_s
        )
        loaded = interpolator.loaded_regions
        if self.case.acoustic_mesh.file is None and loaded != [GENERATED_REGIONS[0]]:
            raise ValueError(
                f"the windowed source reaches {loaded}, enlarge source_min_m and "
                f"source_max_m to fit it in {GENERATED_REGIONS[0]}."
            )
        return interpolator

    def create_writer(self, mesh: AcousticMesh, source_kind: str) -> CfsSourceWriter:
        return CfsSourceWriter(
            self.case.output,
            mesh,
            mesh_file=self.case.acoustic_mesh.file,
            units=UNITS[source_kind],
            overwrite=self.overwrite,
        )
