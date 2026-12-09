"""
Settings of the case file and the steps of the volume source file.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class StructuredMeshConfig:
    """
    A class to hold the settings of the structured HEXA8 mesh.
    The source box spans source_min to source_max. Each of its six faces gets a propagation margin and a PML.
    margins and pml hold the thicknesses in the order x_min, x_max, y_min, y_max, z_min, z_max.
    """

    source_min: tuple[float, float, float]
    source_max: tuple[float, float, float]
    margins: tuple[float, ...]
    pml: tuple[float, ...]
    f_max: float
    c_min: float
    points_per_wavelength: float
    core_spacing: tuple[float, float, float]
    grading_cap: float
    grading_growth: float

    @property
    def wavelength_spacing_limit(self) -> float:
        return float(self.c_min) / (float(self.points_per_wavelength) * float(self.f_max))


@dataclass(frozen=True)
class AcousticMeshConfig:

    file: Path | None
    structured: StructuredMeshConfig | None


@dataclass(frozen=True)
class InterpolationConfig:
    """
    Quadrature orders, floors of the integral checks and settings of the conservative correction.

    Parameters
    ----------
    quadrature_orders : tuple of int, optional
        Quadrature orders, tried from the first (default is (2, 3, 4)).
    source_integral_floor : float, optional
        Floor of the scale in the source integral checks (default is 1e-24).
    h_integral_floor : float or None, optional
        Floor of the scale in the lighthill_h integral checks, for Lighthill sources only (default is 1e-24).
    svd_relative_cutoff : float, optional
        Relative cutoff of the singular values (default is 1e-12).
    correction_quality_limit : float, optional
        Largest ratio of the weighted correction norm to the reference norm of a cell (default is 4).
    correction_reference_floor : float, optional
        Smallest reference norm (default is 1e-30).
    moment_floor : float, optional
        Smallest moment scale of the tolerances (default is 1e-30).
    """

    quadrature_orders: tuple[int, ...]
    source_integral_floor: float
    h_integral_floor: float | None
    svd_relative_cutoff: float
    correction_quality_limit: float
    correction_reference_floor: float
    moment_floor: float


@dataclass(frozen=True)
class ResamplingConfig:
    """
    Settings of the time resampling.
    """

    acoustic_dt_s: float
    highest_frequency_of_interest_hz: float | None
    acoustic_mesh_band_hz: float | None
    producer_resolved_band_hz: float | None
    transition_hz: float
    attenuation_db: float
    max_rational_denominator: int


@dataclass(frozen=True)
class InterpolationCase:
    """
    Checked settings of one interpolation case.
    """
    source: Path
    output: Path
    acoustic_mesh: AcousticMeshConfig
    interpolation: InterpolationConfig
    resampling: ResamplingConfig | None
    fade_in_s: float


FORMAT_NAME = "aconeko.volume_source"
FORMAT_MAJOR = 1
SPECTRAL_FORMAT_MINOR = 0
FORMAT_MINOR = 1

SPECTRAL_TENSOR = "spectral_tensor"
ONE_POINT = "one_point"

LIGHTHILL = "lighthill_pressure_rhs"
PCWE_NONCONVECTIVE = "pcwe_nonconvective_potential_rhs"
SOURCE_KINDS = (LIGHTHILL, PCWE_NONCONVECTIVE)

COMMON_REQUIRED_FEATURES = frozenset(
    ("static-element-set", "native-quadrature", "explicit-end", "exact-step-count")
)
FORMULATION_FEATURES = {
    LIGHTHILL: "lighthill-ready-source",
    PCWE_NONCONVECTIVE: "pcwe-nonconvective-ready-source",
}
IMPLEMENTED_FEATURES = frozenset(
    set(COMMON_REQUIRED_FEATURES) | set(FORMULATION_FEATURES.values())
)

REGION_BOX = 1
REGION_SPHERE = 2
REGION_POLICY = "complete-element-fully-inside"
LAYOUT_ORDER = "element_gid,k,j,i"
DERIVATIVE_LOCUS = "producer_native_discretization"


@dataclass(frozen=True)
class _Formulation:
    equation_form: str
    unknown_kind: str
    source_units: str
    window_application: str


FORMULATIONS = {
    LIGHTHILL: _Formulation(
        equation_form=(
            "c0^-2*d2(p^a)/dt2-laplacian(p^a)=div(div(T_windowed))"
        ),
        unknown_kind="acoustic_pressure",
        source_units="Pa/m²",
        window_application="window_T_before_both_lighthill_divergences",
    ),
    PCWE_NONCONVECTIVE: _Formulation(
        equation_form=(
            "c0^-2*d2(Phi^a)/dt2-laplacian(Phi^a)="
            "-(b_IO/(c0^2*rho0))*partial(p_ic)/partial(t)"
        ),
        unknown_kind="acoustic_velocity_potential",
        source_units="s⁻¹",
        window_application="window_b_IO_on_nonconvective_pcwe_ready_rhs",
    ),
}


class RecordKind(IntEnum):
    DYNAMIC = 1
    END = 2


@dataclass(frozen=True)
class VolumeSourceAttributes:
    """
    Scalar attributes of the setup step.
    """

    contract_name: str
    contract_major: int
    contract_minor: int
    minimum_consumer_minor: int
    required_features: tuple[str, ...]
    producer_kind: str
    source_kind: str
    equation_form: str
    unknown_kind: str
    source_units: str
    derivative_locus: str
    window_application: str
    window_fingerprint: str
    expected_dynamic_steps: int
    source_dt: float
    time_origin: float
    fixed_dt_tolerance: float
    producer_rank_count: int
    spatial_dimension: int
    float_type: str
    nel_global: int
    lx: int
    ly: int
    lz: int
    nq_global: int
    layout_order: str
    mesh_fingerprint: str
    region_count: int
    region_policy: str
    rho0: float
    c0: float
    derivative_scheme: str
    temporal_derivative_scheme: str
    element_type: str | None = None

    @property
    def resolved_element_type(self) -> str:
        """
        Element type, spectral_tensor if the attribute element_type is absent.
        """

        return SPECTRAL_TENSOR if self.element_type is None else self.element_type


@dataclass(frozen=True)
class VolumeStaticData:
    """
    Static arrays of the setup step (coordinates, w_jacobian, window values and the region data) in element_gid order.
    """

    element_gid: np.ndarray
    point_gid: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    w_jacobian: np.ndarray
    window_value: np.ndarray
    region_type: np.ndarray
    region_id: np.ndarray
    box_min: np.ndarray
    box_max: np.ndarray
    sphere_center: np.ndarray
    sphere_radius: np.ndarray
    window_core: np.ndarray
    window_width: np.ndarray
    region_element_offsets: np.ndarray
    region_element_gid: np.ndarray
    derivative_stencil_layers: np.ndarray


@dataclass(frozen=True)
class VolumeSetupRecord:
    attributes: VolumeSourceAttributes
    static: VolumeStaticData


@dataclass(frozen=True)
class VolumeRecordHeader:
    record_kind: int
    sequence_index: int
    producer_step: int
    time: float
    source_dt: float


@dataclass(frozen=True)
class VolumeDynamicRecord:
    header: VolumeRecordHeader
    source: np.ndarray
    element_integral_source: np.ndarray
    element_crc64: np.ndarray
    lighthill_h: np.ndarray | None = None
    element_integral_h: np.ndarray | None = None
    present_variables: frozenset[str] | None = None
    source_gradient: np.ndarray | None = None
    lighthill_h_x_gradient: np.ndarray | None = None
    lighthill_h_y_gradient: np.ndarray | None = None
    lighthill_h_z_gradient: np.ndarray | None = None


@dataclass(frozen=True)
class VolumeEndRecord:
    header: VolumeRecordHeader
    present_variables: frozenset[str] = frozenset(("step_int", "step_real"))


STATIC_ELEMENT_VARIABLES = (
    "element_gid",
    "point_gid",
    "x",
    "y",
    "z",
    "w_jacobian",
    "window_value",
)
STATIC_METADATA_VARIABLES = (
    "region_type",
    "region_id",
    "box_min",
    "box_max",
    "sphere_center",
    "sphere_radius",
    "window_core",
    "window_width",
    "region_element_offsets",
    "region_element_gid",
    "derivative_stencil_layers",
)
STATIC_VARIABLES = frozenset(STATIC_ELEMENT_VARIABLES + STATIC_METADATA_VARIABLES)
DYNAMIC_COMMON_VARIABLES = frozenset(
    ("step_int", "step_real", "source", "element_integral_source", "element_crc64")
)
LIGHTHILL_VARIABLES = frozenset(("lighthill_h", "element_integral_h"))
SOURCE_GRADIENT_VARIABLE = "source_gradient"
LIGHTHILL_GRADIENT_VARIABLES = (
    "lighthill_h_x_gradient",
    "lighthill_h_y_gradient",
    "lighthill_h_z_gradient",
)
ALL_GRADIENT_VARIABLES = frozenset(
    (SOURCE_GRADIENT_VARIABLE, *LIGHTHILL_GRADIENT_VARIABLES)
)


def gradient_variables(source_kind: str) -> tuple[str, ...]:
    """
    Returns the names of the gradient arrays of a source kind.
    """

    if source_kind == PCWE_NONCONVECTIVE:
        return (SOURCE_GRADIENT_VARIABLE,)
    if source_kind == LIGHTHILL:
        return (SOURCE_GRADIENT_VARIABLE, *LIGHTHILL_GRADIENT_VARIABLES)
    raise ValueError(f"unknown source kind {source_kind!r}")


def required_features(source_kind: str) -> tuple[str, ...]:
    if source_kind not in FORMULATION_FEATURES:
        raise ValueError(f"unknown source kind {source_kind!r}")
    return tuple(
        sorted(set(COMMON_REQUIRED_FEATURES) | {FORMULATION_FEATURES[source_kind]})
    )
