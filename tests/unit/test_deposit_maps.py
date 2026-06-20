from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from aco_neko.acoustic_analogy import FwhAnalogy
from aco_neko.data import (
    AcousticAnalogyConfig,
    AcousticParameters,
    AcoNekoConfig,
    DisplayConfig,
    OutputConfig,
    ParallelConfig,
    PointReceiverConfig,
    ProfilingConfig,
    ReceiverConfig,
    RotatingFrameConfig,
    SimulationConfig,
    SourceConfig,
    SourceRegionConfig,
    StreamingConfig,
)


def make_config() -> AcoNekoConfig:
    return AcoNekoConfig(
        simulation=SimulationConfig(),
        source=SourceConfig(mode="hdf5_batch"),
        source_region=SourceRegionConfig(),
        acoustic_parameters=AcousticParameters(sound_speed=343.0),
        acoustic_analogy=AcousticAnalogyConfig(model="fwh"),
        rotating_frame=RotatingFrameConfig(enabled=True),
        streaming=StreamingConfig(),
        parallel=ParallelConfig(),
        receiver=ReceiverConfig(type="point", point=PointReceiverConfig(receiver_coords=((1.0, 0.0, 0.0),))),
        output=OutputConfig(format="npz", output_file="out.npz"),
        display=DisplayConfig(),
        profiling=ProfilingConfig(),
    )


def slow_deposit(t0, t1, previous, current, origin, dt):
    out = {}
    n_observers, n_source = t0.shape
    for r in range(n_observers):
        for s in range(n_source):
            denom = t1[r, s] - t0[r, s]
            lower = min(t0[r, s], t1[r, s])
            upper = max(t0[r, s], t1[r, s])
            k0 = int(np.ceil((lower - origin) / dt - 1.0e-12))
            k1 = int(np.floor((upper - origin - 1.0e-12) / dt))
            for k in range(k0, k1 + 1):
                w = np.clip((origin + k * dt - t0[r, s]) / denom, 0.0, 1.0)
                value = (1.0 - w) * previous[r, s] + w * current[r, s]
                out.setdefault(k, np.zeros(n_observers))[r] += value
    return out


def test_rotating_deposit_map_matches_slow_reference() -> None:
    t0 = np.array([[0.2, 0.8, 1.4], [0.1, 1.1, 1.9]])
    t1 = t0 + np.array([[0.9, 1.3, 0.7], [1.4, 0.6, 1.1]])
    previous = np.array([[1.0, 2.0, 3.0], [0.5, 1.5, 2.5]])
    current = previous + 10.0
    temporal_scheme = SimpleNamespace(
        dt_effective=0.5,
        absolute_tolerance=1.0e-12,
        relative_tolerance=1.0e-12,
        output_time_origin=lambda: 0.0,
    )
    analogy = FwhAnalogy(make_config())
    deposit_map = analogy._build_rotating_step_pair_deposit_map(
        previous_advanced_times=t0,
        current_advanced_times=t1,
        temporal_scheme=temporal_scheme,
    )
    actual, _ = analogy._apply_rotating_deposit_map_pair(
        deposit_map=deposit_map,
        previous_loading=previous,
        current_loading=current,
    )
    expected = slow_deposit(t0, t1, previous, current, 0.0, 0.5)

    assert set(actual) == set(expected)
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key], rtol=1.0e-12, atol=1.0e-12)
