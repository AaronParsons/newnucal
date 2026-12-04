"""DriftScanOperator / DriftScanProblem: the streamed fixed-beam operator must be
ForwardModel's 2-D path, its adjoint must be exact, and PCG must reach the
dense least-squares solution."""

import numpy as np
import pytest
import jax.numpy as jnp
from astropy.time import Time

from newnucal import BeamModel, SkyModel, ForwardModel
from newnucal.driftscan import DriftScanOperator, DriftScanProblem, block_mean_projector
from newnucal.simulate import compute_rotation_matrices

from .conftest import HERA_LOC

NSIDE_SKY, NSIDE_BEAM, NT = 8, 32, 5


@pytest.fixture(scope="module")
def setup(array, freqs, A_sky):
    t0 = Time("2018-08-31T04:02:30", format="isot", scale="utc").jd
    rot = compute_rotation_matrices(Time(t0 + np.arange(NT) * 0.02, format="jd"), HERA_LOC)
    beam = BeamModel(NSIDE_BEAM, freqs, np.eye(freqs.size))          # Airy, per channel
    table = np.asarray(beam.coeffs) @ np.asarray(beam.A).T
    rng = np.random.default_rng(1)
    npix = 12 * NSIDE_SKY ** 2
    coeffs = rng.normal(size=(npix, A_sky.shape[1]))
    return rot, beam, table, coeffs


def test_forward_matches_forwardmodel_2d(array, freqs, A_sky, setup):
    rot, beam, table, coeffs = setup
    sky = SkyModel(NSIDE_SKY, freqs, A_sky)
    fm = ForwardModel(array, sky, beam, freqs, method="2d")
    ref = np.asarray(fm.simulate(jnp.asarray(coeffs), jnp.asarray(rot)))
    op = DriftScanOperator(array, freqs, rot, table, NSIDE_SKY, A_sky, eps=1e-10, nthreads=2)
    got = op.forward(coeffs)
    assert got.shape == ref.shape
    err = np.linalg.norm(got - ref) / np.linalg.norm(ref)
    assert err < 1e-5, err


def test_forward_respects_active_pixels(array, freqs, A_sky, setup):
    rot, _, table, coeffs = setup
    act = np.arange(0, 12 * NSIDE_SKY ** 2, 3)
    full = DriftScanOperator(array, freqs, rot, table, NSIDE_SKY, A_sky, nthreads=2)
    part = DriftScanOperator(array, freqs, rot, table, NSIDE_SKY, A_sky, sky_pixels=act,
                             nthreads=2)
    masked = np.zeros_like(coeffs)
    masked[act] = coeffs[act]
    np.testing.assert_allclose(part.forward(coeffs[act]), full.forward(masked),
                               rtol=1e-9, atol=1e-9 * np.abs(full.forward(masked)).max())


def test_adjoint_dot_product(array, freqs, A_sky, setup):
    rot, _, table, coeffs = setup
    op = DriftScanOperator(array, freqs, rot, table, NSIDE_SKY, A_sky, eps=1e-6, nthreads=2)
    rng = np.random.default_rng(2)
    v = rng.normal(size=(NT, freqs.size, op.nbls)) + 1j * rng.normal(size=(NT, freqs.size, op.nbls))
    lhs = np.sum(np.conj(v) * op.forward(coeffs)).real
    rhs = np.sum(coeffs * op.adjoint(v))
    assert abs(lhs - rhs) / abs(lhs) < 1e-10


def test_block_projector_is_weighted_orthogonal_projector():
    rng = np.random.default_rng(3)
    shape = (12, 3, 4)
    blocks = np.repeat([0, 1, 2], 4)
    w = rng.uniform(0.1, 2.0, size=shape)
    w[:4, 0, 0] = 0.0                        # a fully unweighted (block, freq, bl)
    P = block_mean_projector(blocks, w)
    u = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    v = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    np.testing.assert_allclose(P(P(v)), P(v), atol=1e-12)
    np.testing.assert_allclose(np.sum(w * np.conj(u) * P(v)), np.sum(w * np.conj(P(u)) * v),
                               rtol=1e-12)
    # removes a constant offset per block
    off = np.repeat(rng.normal(size=(3, 1, 3, 4)), 4, axis=1).reshape(shape)
    np.testing.assert_allclose(P(v + off), P(v), atol=1e-12)


def _dense(prob, n):
    """Normal matrix and RHS by applying the operator to unit vectors."""
    shape = prob.c0.shape
    N = np.empty((n, n))
    for i in range(n):
        e = np.zeros(n)
        e[i] = 1.0
        N[:, i] = prob.normal(e.reshape(shape)).ravel()
    return N, prob.rhs().ravel()


@pytest.mark.parametrize("precond,per_coeff", [(None, False), ("jacobi", False),
                                               ("jacobi", True)])
def test_pcg_reaches_dense_solution(array, freqs, setup, precond, per_coeff):
    rot, _, table, coeffs = setup
    A = np.linalg.qr(np.vander((freqs - freqs.mean()) / 1e7, 2, increasing=True))[0]
    act = np.arange(0, 12 * NSIDE_SKY ** 2, 4)
    op = DriftScanOperator(array, freqs, rot, table, NSIDE_SKY, A, sky_pixels=act, nthreads=2)
    rng = np.random.default_rng(4)
    truth = rng.normal(size=(act.size, 2))
    d = op.forward(truth)
    d += 0.01 * np.abs(d).mean() * (rng.normal(size=d.shape) + 1j * rng.normal(size=d.shape))
    w = rng.uniform(0.5, 1.5, size=d.shape)
    gain = 1.3 * np.exp(0.2j * np.arange(freqs.size) / freqs.size)
    lam = 1e-3 * np.sum(w) / act.size
    if per_coeff:      # per-coefficient prior strength, as for a structured prior
        lam = lam * rng.uniform(0.1, 10.0, size=truth.shape)
    prob = DriftScanProblem(op, gain[None, :, None] * d, w, blocks=[0, 0, 1, 1, 1], gain=gain,
                            prior=np.zeros_like(truth), prior_lam=lam)
    N, b = _dense(prob, truth.size)
    np.testing.assert_allclose(N, N.T, rtol=1e-8, atol=1e-10 * np.abs(N).max())
    x_ref = np.linalg.solve(N, b).reshape(truth.shape)
    M = prob.jacobi() if precond == "jacobi" else None
    res = prob.solve(maxiter=400, tol=1e-10, precond=M)
    assert res.converged
    np.testing.assert_allclose(res.x, x_ref, rtol=1e-6, atol=1e-6 * np.abs(x_ref).max())
    # the tracked quadratic matches its definition at the solution
    q = np.sum(res.x * prob.normal(res.x)) - 2 * np.sum(prob.rhs() * res.x)
    assert abs(res.objective[-1] - q) < 1e-6 * abs(q)
    # and J = q + const decreases monotonically
    assert np.all(np.diff(res.objective) <= 1e-9 * abs(q))


@pytest.fixture(scope="module")
def full_day(array, freqs):
    """Belt pixels only, samples uniform over one sidereal day, dense enough in
    time to resolve every fringe (the m-mode preconditioner's assumptions)."""
    import healpy
    from newnucal.driftscan import DriftScanOperator
    nt = 400
    t0 = Time("2018-08-31T04:02:30", format="isot", scale="utc").jd
    rot = compute_rotation_matrices(Time(t0 + np.arange(nt) / nt * 0.99726958, format="jd"),
                                    HERA_LOC)
    beam = BeamModel(NSIDE_BEAM, freqs, np.eye(freqs.size))
    table = np.asarray(beam.coeffs) @ np.asarray(beam.A).T
    A = np.linalg.qr(np.vander((freqs - freqs.mean()) / 1e7, 2, increasing=True))[0]
    th, _ = healpy.pix2ang(NSIDE_SKY, np.arange(12 * NSIDE_SKY ** 2))
    belt = np.nonzero(np.abs(np.cos(th)) <= 2 / 3 + 1e-12)[0]
    op = DriftScanOperator(array, freqs, rot, table, NSIDE_SKY, A, sky_pixels=belt,
                           nthreads=2, cache_geometry=True)
    return op


def test_mmode_preconditioner_beats_jacobi_on_full_day(full_day):
    from newnucal.driftscan import MModePreconditioner
    op = full_day
    rng = np.random.default_rng(5)
    truth = rng.normal(size=(op.npix, op.nmodes))
    d = op.forward(truth)
    w = np.ones(d.shape)
    lam = 1e-4 * op.ntime * op.nbls
    prob = DriftScanProblem(op, d, w, prior=np.zeros_like(truth), prior_lam=lam)
    its = {}
    mm = MModePreconditioner(op, w, lam, psi_oversample=8)
    for name, M in (("jacobi", prob.jacobi()), ("mmode", mm)):
        res = prob.solve(maxiter=300, tol=1e-8, precond=M)
        assert res.converged, name
        its[name] = res.n_iter
    assert its["mmode"] * 3 <= its["jacobi"], its


def test_mmode_normal_matches_true_normal(full_day):
    """Within its assumptions the block-diagonal operator is the normal operator,
    aliased time frequencies included; without the folding the error is ~50%."""
    from newnucal.driftscan import MModePreconditioner
    op = full_day
    w = np.ones((op.ntime, op.nfreq, op.nbls))
    M = MModePreconditioner(op, w, 0.0, psi_oversample=8)
    prob = DriftScanProblem(op, np.zeros(w.shape), w)
    x = np.random.default_rng(7).normal(size=(op.npix, op.nmodes))
    Nx = prob.normal(x)
    assert np.linalg.norm(Nx - M.approx_normal(x)) < 0.02 * np.linalg.norm(Nx)


def test_mmode_preconditioner_is_symmetric_positive(full_day):
    from newnucal.driftscan import MModePreconditioner
    op = full_day
    M = MModePreconditioner(op, np.ones((op.ntime, op.nfreq, op.nbls)), 1.0)
    rng = np.random.default_rng(6)
    x, y = rng.normal(size=(2, op.npix, op.nmodes))
    assert abs(np.sum(x * M(y)) - np.sum(y * M(x))) < 1e-10 * abs(np.sum(x * M(y)))
    assert np.sum(x * M(x)) > 0
