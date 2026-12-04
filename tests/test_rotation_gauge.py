"""Sky-rotation gauge: per-(t, ν) phase-gradient gains absorb a small rigid
rotation of the sky; rotation_gauge measures and removes it."""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import jax.numpy as jnp
import pytest
from astropy.time import Time
from astropy.coordinates import EarthLocation
from scipy.spatial.transform import Rotation

from newnucal.array import HERAArray
from newnucal.basis import SkyBasis, BeamBasis
from newnucal.sky import SkyModel
from newnucal.beam import BeamModel
from newnucal.simulate import compute_rotation_matrices
from newnucal.calibrator import Calibrator
from newnucal.gains import apply_gains

HERA_LOC = EarthLocation.from_geodetic(lat=-30.72152612068926, lon=21.42830382686301, height=1051.69)
FREQS = np.linspace(140e6, 160e6, 16, endpoint=False)
NTIME = 12
EPS = np.radians(0.25)


@pytest.fixture(scope="module")
def setup():
    sky_m = SkyModel(8, FREQS, SkyBasis.from_dpss(FREQS, 60e-9))
    beam_m = BeamModel(32, FREQS, BeamBasis.from_dpss(FREQS, 60e-9))
    t0 = Time("2018-08-31T04:02:30", scale="utc")
    times = Time(np.linspace(t0.jd, t0.jd + 6 / 24, NTIME), format="jd")
    rot = np.asarray(compute_rotation_matrices(times, HERA_LOC))
    arr = HERAArray.from_hex(2)
    rng = np.random.default_rng(1)
    spec = (1 + rng.random(sky_m.npix))[:, None] * (FREQS / 150e6)[None, :] ** -2.5
    sky = jnp.array(sky_m.project(spec))
    beam = jnp.array(beam_m.coeffs)
    zeros = np.zeros((NTIME, len(FREQS), len(arr.bls)), complex)

    def sim(R):
        c = Calibrator(arr, beam_m, sky_m, FREQS, R, zeros)
        return np.asarray(c._jit_simulate_variable_beam(sky, beam, c.rot_matrices))

    def fitted_phi(axis):
        Rot = Rotation.from_rotvec(EPS * np.asarray(axis, float)).as_matrix()
        cal = Calibrator(arr, beam_m, sky_m, FREQS, rot, sim(rot @ Rot), gain_refine_iters=20)
        gp, _ = cal.fit_gains_linear(sky)
        return cal, np.asarray(gp['phi'])

    def chi2(cal, gp, phi):
        vis = cal._jit_simulate_variable_beam(sky, beam, cal.rot_matrices)
        model = apply_gains(vis, gp['log_amp'], gp['phase'], jnp.asarray(phi), cal.bls)
        return float(jnp.sum(jnp.abs(cal.data - model) ** 2))

    fitted_phi.chi2 = chi2
    fitted_phi.sky = sky
    return fitted_phi


@pytest.mark.parametrize("axis", [(1, 0, 0), (0, 0, 1)])
def test_rotation_gauge_recovers_rotation(setup, axis):
    cal, phi = setup(axis)
    omega, pinned = cal.rotation_gauge(phi)
    expect = EPS * np.asarray(axis, float)
    assert np.allclose(omega, expect, atol=0.1 * EPS), (np.degrees(omega), np.degrees(expect))
    # the pinned gains carry no rotation, and most of phi was rotation
    omega2, _ = cal.rotation_gauge(pinned)
    assert np.all(np.abs(omega2) < 1e-6 * EPS)
    assert np.linalg.norm(pinned) < 0.2 * np.linalg.norm(phi)


def test_rotation_gauge_reference_and_shape(setup):
    cal, phi = setup((0, 1, 0))
    omega, pinned = cal.rotation_gauge(phi, reference_phi=phi)
    assert np.allclose(omega, 0.0) and np.allclose(pinned, phi)
    with pytest.raises(ValueError):
        cal.rotation_gauge(phi[:, :, :-1])


def test_apply_rotation_gauge_preserves_visibilities(setup):
    """Gains-only removal is a non-degenerate move (χ² jumps); moving the
    rotation into the geometry with it does not raise χ²."""
    cal, _ = setup((1, 0, 0))
    gp, _ = cal.fit_gains_linear(setup.sky)
    phi = np.asarray(gp['phi'])
    chi_fit = setup.chi2(cal, gp, phi)
    omega_d, pinned_d = cal.rotation_gauge(phi)
    chi_gains_only = setup.chi2(cal, gp, pinned_d)

    omega, pinned = cal.apply_rotation_gauge(phi)
    assert np.allclose(omega, omega_d)
    assert np.allclose(cal.sky_rotation, omega)
    chi_moved = setup.chi2(cal, gp, pinned)
    # measured: fit 4.8, gains-only 61.9, moved 0.75. The moved χ² falls
    # below the fit because the geometry now carries the true rotation,
    # removing the non-degenerate residual the gains could not absorb.
    assert chi_gains_only > 10 * chi_fit, (chi_fit, chi_gains_only)
    assert chi_moved < chi_fit, (chi_fit, chi_moved, chi_gains_only)

    # refitting gains in the rotated frame: near-truth fit, little rotation left
    gp2, _ = cal.fit_gains_linear(setup.sky)
    chi_refit = setup.chi2(cal, gp2, gp2['phi'])
    assert chi_refit < chi_fit
    omega2, _ = cal.rotation_gauge(np.asarray(gp2['phi']))
    assert np.all(np.abs(omega2) < 0.1 * EPS), np.degrees(omega2)
