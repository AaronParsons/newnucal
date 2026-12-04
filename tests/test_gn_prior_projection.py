"""Joint GN: Tikhonov beam prior and variable-projection gains.

Closed loop on hex-3 (12 times over 6 h, noiseless), sky started 30% wrong
per pixel, beam held at the truth by a strong prior. With the beam pinned
the sky is identifiable (joint gains reach ~7% from 30%). Gains solved in
closed form at a wrong sky absorb its error, so a step that freezes them
(gains='closed_form') drives the sky into weakly measured directions;
gains='projected' removes the gain span from the step instead."""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import jax.numpy as jnp
import pytest
from astropy.time import Time
from astropy.coordinates import EarthLocation

from newnucal.array import HERAArray
from newnucal.basis import SkyBasis, BeamBasis
from newnucal.sky import SkyModel
from newnucal.beam import BeamModel
from newnucal.simulate import compute_rotation_matrices
from newnucal.calibrator import Calibrator

HERA_LOC = EarthLocation.from_geodetic(lat=-30.72152612068926, lon=21.42830382686301, height=1051.69)
FREQS = np.linspace(140e6, 160e6, 16, endpoint=False)
NTIME = 12


@pytest.fixture(scope="module")
def setup():
    sky_m = SkyModel(8, FREQS, SkyBasis.from_dpss(FREQS, 60e-9))
    beam_m = BeamModel(32, FREQS, BeamBasis.from_dpss(FREQS, 60e-9))
    t0 = Time("2018-08-31T04:02:30", scale="utc")
    rot = compute_rotation_matrices(Time(np.linspace(t0.jd, t0.jd + 6 / 24, NTIME), format="jd"), HERA_LOC)
    arr = HERAArray.from_hex(3)
    rng = np.random.default_rng(1)
    spec = (1 + rng.random(sky_m.npix))[:, None] * (FREQS / 150e6)[None, :] ** -2.5
    sky = np.asarray(sky_m.project(spec))
    beam = jnp.array(beam_m.coeffs)
    zeros = np.zeros((NTIME, len(FREQS), len(arr.bls)), complex)
    c0 = Calibrator(arr, beam_m, sky_m, FREQS, rot, zeros)
    vis = np.asarray(c0._jit_simulate_variable_beam(jnp.asarray(sky), beam, c0.rot_matrices))
    cal = Calibrator(arr, beam_m, sky_m, FREQS, rot, vis)
    cal.apply_sky_mask(cal.build_sky_mask_altitude(0.0))
    idx = cal._pixel_indices
    p = cal.init_params()
    p['sky_coeffs'] = jnp.asarray((sky * (1 + 0.3 * rng.standard_normal(sky.shape[0]))[:, None])[idx])
    p['beam_coeffs'] = beam
    power = float(np.sum(np.abs(vis) ** 2))
    return dict(cal=cal, p=p, sky=sky[idx], beam=np.asarray(beam), power=power,
                pin=1e6 * power / beam.size)


def _sky_err(s, out):
    sk = np.asarray(out['sky_coeffs'])[s['cal']._pixel_indices]
    return np.linalg.norm(sk - s['sky']) / np.linalg.norm(s['sky'])


@pytest.mark.convergence
@pytest.mark.parametrize("gains", ['joint', 'projected'])
def test_pinned_beam_recovers_sky(setup, gains):
    s = setup
    out, loss = s['cal'].fit_joint_sky_beam_gn(dict(s['p']), n_outer=20, gains=gains,
                                               beam_prior_weight=s['pin'])
    assert _sky_err(s, out) < 0.12, _sky_err(s, out)          # measured 0.075 / 0.076
    assert loss < 1e-8 * s['power']
    bf = np.asarray(out['beam_coeffs'])
    assert np.linalg.norm(bf - s['beam']) < 1e-3 * np.linalg.norm(s['beam'])


@pytest.mark.convergence
def test_projected_beats_frozen_closed_form(setup):
    """closed_form freezes gains solved at a wrong sky (measured sky error 8.5,
    loss 8e-4 of the power); projected reaches the joint result."""
    s = setup
    out_p, loss_p = s['cal'].fit_joint_sky_beam_gn(dict(s['p']), n_outer=10, gains='projected',
                                                   beam_prior_weight=s['pin'])
    out_c, loss_c = s['cal'].fit_joint_sky_beam_gn(dict(s['p']), n_outer=10, gains='closed_form',
                                                   beam_prior_weight=s['pin'])
    assert loss_p < 1e-3 * loss_c
    assert _sky_err(s, out_p) < 0.1 * _sky_err(s, out_c)


def test_beam_prior_in_loss_and_ref(setup):
    """The returned loss includes Σ w (beam - ref)²; the prior pulls toward ref."""
    s = setup
    cal = s['cal']
    ref = s['beam'] * 1.05
    w = 1e-2 * s['power'] / s['beam'].size
    # start at the true sky so the prior is the only force on the beam (from
    # a wrong sky a weak prior lets the beam absorb the sky error instead)
    p = dict(s['p']); p['sky_coeffs'] = jnp.asarray(s['sky'])
    out, loss = cal.fit_joint_sky_beam_gn(p, n_outer=2, gains='joint',
                                          beam_prior_weight=w, beam_prior_ref=ref)
    bf = np.asarray(out['beam_coeffs'])
    q = dict(out); q['sky_coeffs'] = jnp.asarray(np.asarray(out['sky_coeffs'])[cal._pixel_indices])
    data_loss = cal.calc_loss(q, explicit_beam=True)
    assert np.isclose(loss, data_loss + w * np.sum((bf - ref) ** 2), rtol=1e-6)
    # moved toward the reference from the true-beam start
    assert np.linalg.norm(bf - ref) < np.linalg.norm(s['beam'] - ref)


def test_bad_gains_mode(setup):
    with pytest.raises(ValueError):
        setup['cal'].fit_joint_sky_beam_gn(dict(setup['p']), n_outer=1, gains='nope')


def test_beam_smooth_term_in_loss(setup):
    """Returned loss = data loss + w_s Σ_ordered-neighbour-pairs (Δ_i - Δ_j)²."""
    import healpy
    s = setup
    cal = s['cal']
    ref = s['beam'] * 1.02
    ws = 1e-2 * s['power'] / s['beam'].size
    p = dict(s['p']); p['sky_coeffs'] = jnp.asarray(s['sky'])
    out, loss = cal.fit_joint_sky_beam_gn(p, n_outer=2, gains='joint',
                                          beam_smooth_weight=ws, beam_prior_ref=ref)
    bf = np.asarray(out['beam_coeffs'])
    q = dict(out); q['sky_coeffs'] = jnp.asarray(np.asarray(out['sky_coeffs'])[cal._pixel_indices])
    d = bf - ref
    nb = healpy.get_all_neighbours(healpy.npix2nside(d.shape[0]), np.arange(d.shape[0])).T
    ok = nb >= 0
    rough = np.sum(((d[:, None, :] - d[np.maximum(nb, 0)]) * ok[:, :, None]) ** 2)
    assert np.isclose(loss, cal.calc_loss(q, explicit_beam=True) + ws * rough, rtol=1e-6)


@pytest.mark.convergence
def test_strong_beam_smoothness_recovers_sky(setup):
    """Free pixel beam: sky stalls at ~33% (beam absorbs its error); a strong
    roughness penalty about the reference leaves the sky identifiable."""
    s = setup
    out, _ = s['cal'].fit_joint_sky_beam_gn(dict(s['p']), n_outer=30, gains='joint',
                                            beam_smooth_weight=100 * s['power'] / s['beam'].size)
    assert _sky_err(s, out) < 0.15, _sky_err(s, out)          # measured 0.104


@pytest.mark.convergence
def test_sky_prior_needed_with_noise(setup):
    """With noise (power 1e-4 of the signal) the weakly measured sky
    directions fit the noise: even with a strongly smoothed beam the sky goes
    several times wrong (measured 3.4) and the fit overfits (loss ~0.4 N σ²).
    A Wiener prior toward the (30%-wrong) starting sky from
    Calibrator.sky_prior_weight, with the loss a χ², holds it near its start
    (measured 0.28)."""
    s = setup
    cal0 = s['cal']
    rng = np.random.default_rng(7)
    vis = np.asarray(cal0.data)
    sig2 = 1e-4 * np.mean(np.abs(vis) ** 2)
    noisy = vis + np.sqrt(sig2 / 2) * (rng.standard_normal(vis.shape) + 1j * rng.standard_normal(vis.shape))
    cal0.data = jnp.asarray(noisy)
    cal0.set_noise_sigma(np.full(vis.shape[:2], np.sqrt(sig2)))   # loss becomes χ²
    cal0._recompile_jit()            # jitted closures capture self.data
    try:
        smooth = 100 * s['power'] / s['beam'].size / sig2
        w_sky = cal0.sky_prior_weight(np.asarray(s['p']['sky_coeffs']), 0.3)
        out0, _ = cal0.fit_joint_sky_beam_gn(dict(s['p']), n_outer=30, gains='joint',
                                             beam_smooth_weight=smooth)
        out1, loss1 = cal0.fit_joint_sky_beam_gn(dict(s['p']), n_outer=30, gains='joint',
                                                 beam_smooth_weight=smooth, sky_prior_weight=w_sky)
    finally:
        cal0.data = jnp.asarray(vis)
        cal0.set_noise_sigma(None)
        cal0._recompile_jit()
    assert _sky_err(s, out0) > 1.0, _sky_err(s, out0)
    assert _sky_err(s, out1) < 0.32, _sky_err(s, out1)
    assert 0.5 < loss1 / vis.size < 1.5              # χ² per complex visibility


def test_sky_prior_weight_helper(setup):
    cal = setup['cal']
    ref = np.asarray(setup['sky'])
    w = cal.sky_prior_weight(ref, 0.3)
    big = np.abs(ref) > 1e-3 * np.abs(ref).max()
    assert w.shape == ref.shape
    assert np.allclose(w[big], 1 / (0.3 * ref[big]) ** 2)
    assert np.all(np.isfinite(w))
    with pytest.raises(ValueError):
        cal.sky_prior_weight(ref, 0.0)


def test_continuation_schedule_bookkeeping(setup):
    s = setup
    w0 = s['power'] / s['beam'].size
    out, loss = s['cal'].fit_joint_sky_beam_gn_continuation(
        dict(s['p']), [(10 * w0, 1), (w0, 1)], gains='joint')
    h = s['cal'].last_gn_history
    assert sorted({e['stage'] for e in h}) == [0, 1]
    assert np.isfinite(loss)
    with pytest.raises(ValueError):
        s['cal'].fit_joint_sky_beam_gn_continuation(dict(s['p']), [])
    with pytest.raises(TypeError):
        s['cal'].fit_joint_sky_beam_gn_continuation(dict(s['p']), [(w0, 1)], n_outer=3)


@pytest.mark.convergence
def test_continuation_beats_direct_smoothness(setup):
    """At an intermediate smoothness weight the direct fit converges slowly
    (the beam absorbs sky error); stepping the weight down reaches a far
    better sky in the same number of steps."""
    s = setup
    w0 = s['power'] / s['beam'].size
    direct, _ = s['cal'].fit_joint_sky_beam_gn(dict(s['p']), n_outer=30, gains='joint',
                                               beam_smooth_weight=w0)
    cont, _ = s['cal'].fit_joint_sky_beam_gn_continuation(
        dict(s['p']), [(100 * w0, 10), (10 * w0, 10), (w0, 10)], gains='joint')
    e_d, e_c = _sky_err(s, direct), _sky_err(s, cont)
    print("direct", e_d, "continuation", e_c)
    assert e_c < 0.5 * e_d, (e_c, e_d)                     # measured 0.16 vs 0.73
