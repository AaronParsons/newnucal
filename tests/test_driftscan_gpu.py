"""GPUDriftScanOperator must agree with DriftScanOperator and be adjoint to the
precision of its complex64 products.  Skipped without cupy and a CUDA device."""

import numpy as np
import pytest
from astropy.time import Time

from newnucal import BeamModel
from newnucal.driftscan import DriftScanOperator
from newnucal.simulate import compute_rotation_matrices

from .conftest import HERA_LOC

cupy = pytest.importorskip("cupy")
try:
    if cupy.cuda.runtime.getDeviceCount() < 1:
        pytest.skip("no CUDA device", allow_module_level=True)
except cupy.cuda.runtime.CUDARuntimeError:
    pytest.skip("no CUDA device", allow_module_level=True)

from newnucal.driftscan_gpu import GPUDriftScanOperator  # noqa: E402

NSIDE_SKY, NSIDE_BEAM, NT = 8, 32, 5


@pytest.fixture(scope="module")
def ops(array, freqs, A_sky):
    t0 = Time("2018-08-31T04:02:30", format="isot", scale="utc").jd
    rot = compute_rotation_matrices(Time(t0 + np.arange(NT) * 0.02, format="jd"), HERA_LOC)
    beam = BeamModel(NSIDE_BEAM, freqs, np.eye(freqs.size))
    table = np.asarray(beam.coeffs) @ np.asarray(beam.A).T
    act = np.arange(0, 12 * NSIDE_SKY ** 2, 2)
    cpu = DriftScanOperator(array, freqs, rot, table, NSIDE_SKY, A_sky, sky_pixels=act,
                            eps=1e-10, nthreads=2)
    gpu = GPUDriftScanOperator(array, freqs, rot, table, NSIDE_SKY, A_sky, sky_pixels=act,
                               nthreads=2, points_per_block=64)
    coeffs = np.random.default_rng(1).normal(size=(act.size, A_sky.shape[1]))
    return cpu, gpu, coeffs


def test_forward_matches_cpu(ops):
    cpu, gpu, c = ops
    ref = cpu.forward(c)
    assert np.linalg.norm(gpu.forward(c) - ref) / np.linalg.norm(ref) < 1e-5


def test_adjoint_matches_cpu(ops, freqs):
    cpu, gpu, _ = ops
    rng = np.random.default_rng(2)
    shape = (NT, freqs.size, cpu.nbls)
    v = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    ref = cpu.adjoint(v)
    assert np.linalg.norm(gpu.adjoint(v) - ref) / np.linalg.norm(ref) < 1e-5


def test_adjoint_dot_product(ops, freqs):
    _, gpu, c = ops
    rng = np.random.default_rng(3)
    shape = (NT, freqs.size, gpu.nbls)
    v = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    lhs = np.sum(np.conj(v) * gpu.forward(c)).real
    rhs = np.sum(c * gpu.adjoint(v))
    assert abs(lhs - rhs) / abs(lhs) < 1e-5


def test_beam_weight_matches_cpu(ops, freqs):
    cpu, gpu, _ = ops
    w = np.random.default_rng(4).uniform(0.5, 1.5, size=(NT, freqs.size))
    np.testing.assert_allclose(gpu.beam_weight(w), cpu.beam_weight(w), rtol=1e-5,
                               atol=1e-6 * cpu.beam_weight(w).max())


def test_forward_tiling_does_not_matter(ops):
    """Several shared-memory tiles per block, and one block for every pixel, give the
    same visibilities as the default layout."""
    _, gpu, c = ops
    ref = gpu.forward(c)
    tile0 = gpu.tile
    gpu.tile, gpu.ppb = 16, 100
    try:
        tiled = gpu.forward(c)
        gpu.tile, gpu.ppb = 16, 10 ** 6
        one = gpu.forward(c)
    finally:
        gpu.tile, gpu.ppb = tile0, 64
    np.testing.assert_allclose(tiled, ref, rtol=0, atol=1e-5 * np.abs(ref).max())
    np.testing.assert_allclose(one, ref, rtol=0, atol=1e-5 * np.abs(ref).max())
