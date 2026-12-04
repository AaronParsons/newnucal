"""Declination gauge (sky <-> beam exchange along declination) and the joint
Gauss-Newton sky+beam solver."""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import jax.numpy as jnp
import pytest
from astropy.time import Time

from newnucal.array import HERAArray
from newnucal.basis import SkyBasis, BeamBasis
from newnucal.sky import SkyModel
from newnucal.beam import BeamModel
from newnucal.simulate import compute_rotation_matrices
from newnucal.calibrator import Calibrator

from astropy.coordinates import EarthLocation

HERA_LOC = EarthLocation.from_geodetic(lat=-30.72152612068926, lon=21.42830382686301, height=1051.69)

FREQS = np.linspace(140e6, 160e6, 16, endpoint=False)
NTIME = 8


def _h(dec):
    return 1.0 + 0.3 * np.sin(3.0 * dec)


@pytest.fixture(scope="module")
def setup():
    """Noise-free closed loop: sky nside 8, beam nside 32 (4x, as required),
    8 samples over 4 h, sky masked to pixels that rise."""
    sky_m = SkyModel(8, FREQS, SkyBasis.from_dpss(FREQS, 60e-9))
    beam_m = BeamModel(32, FREQS, BeamBasis.from_dpss(FREQS, 60e-9))
    t0 = Time("2018-08-31T04:02:30", scale="utc")
    times = Time(np.linspace(t0.jd, t0.jd + 4 / 24, NTIME), format="jd")
    rot = compute_rotation_matrices(times, HERA_LOC)
    arr = HERAArray.from_hex(2)
    rng = np.random.default_rng(1)
    spec = (1 + rng.random(sky_m.npix))[:, None] * (FREQS / 150e6)[None, :] ** -2.5
    sky_true = jnp.array(sky_m.project(spec))
    beam_true = jnp.array(beam_m.coeffs)
    zeros = np.zeros((NTIME, len(FREQS), len(arr.bls)), complex)
    cal0 = Calibrator(arr, beam_m, sky_m, FREQS, rot, zeros)
    vis = np.asarray(cal0._jit_simulate_variable_beam(sky_true, beam_true, cal0.rot_matrices))
    cal = Calibrator(arr, beam_m, sky_m, FREQS, rot, vis)
    cal.apply_sky_mask(cal.build_sky_mask_altitude(0.0))
    gp0 = {k: v for k, v in cal.init_params().items() if k in cal._GAIN_PARAM_KEYS}
    power = float(np.sum(np.abs(vis) ** 2))
    return dict(cal=cal, sky=sky_true, beam=beam_true, gp=gp0, power=power, rng=rng)


def _rel_loss(s, sky, beam):
    p = {'sky_coeffs': sky, 'beam_coeffs': beam, **s['gp']}
    return s['cal'].calc_loss(p, explicit_beam=True) / s['power']


class TestDecGauge:

    def test_exchange_preserves_visibilities(self, setup):
        """S/h(δ), B·h(δ) is a null direction; B·h(δ) alone is not."""
        s = setup
        g = s['cal']._dec_gauge_geometry()
        sky_h = s['sky'] / _h(g['dec_sky'])[:, None]
        beam_h = s['beam'] * _h(g['dec_beam'])[:, None]
        exchanged = _rel_loss(s, sky_h, beam_h)
        beam_only = _rel_loss(s, s['sky'], beam_h)
        assert exchanged < 1e-5, f"exchange changed loss by {exchanged:.2e} of data power"
        assert beam_only > 1e-2, f"control changed loss by only {beam_only:.2e}"

    def test_remove_degen_dec_recovers_reference_gauge(self, setup):
        s = setup
        cal = s['cal']
        g = cal._dec_gauge_geometry()
        sky_h = s['sky'] / _h(g['dec_sky'])[:, None]
        beam_h = s['beam'] * _h(g['dec_beam'])[:, None]
        out = cal.remove_degen({'sky_coeffs': sky_h, 'beam_coeffs': beam_h},
                               which=('dec',))       # reference = initial beam = truth
        act = np.asarray(cal._pixel_indices)
        scale = np.abs(np.asarray(s['sky'])).max()
        err = np.abs(np.asarray(out['sky_coeffs'])[act] - np.asarray(s['sky'])[act]).max() / scale
        err0 = np.abs(np.asarray(sky_h)[act] - np.asarray(s['sky'])[act]).max() / scale
        assert err < 1e-2 and err0 > 0.2, (err, err0)
        # The projection itself preserves visibilities.
        assert _rel_loss(s, out['sky_coeffs'], out['beam_coeffs']) < 1e-5

    def test_remove_degen_dec_active_sky_shape(self, setup):
        cal = setup['cal']
        act = np.asarray(cal._pixel_indices)
        sky_act = setup['sky'][act]
        out = cal.remove_degen({'sky_coeffs': sky_act, 'beam_coeffs': setup['beam']},
                               which=('dec',))
        assert out['sky_coeffs'].shape == sky_act.shape
        # Beam already equals the reference: h = 1, nothing moves.
        np.testing.assert_allclose(np.asarray(out['sky_coeffs']), np.asarray(sky_act),
                                   rtol=1e-6, atol=1e-12)

    def test_remove_degen_dec_requires_beam(self, setup):
        with pytest.raises(ValueError):
            setup['cal'].remove_degen({'sky_coeffs': setup['sky'], 'beam_coeffs': None},
                                      which=('dec',))


class TestJointGaussNewton:

    def _start(self, s):
        rng = np.random.default_rng(7)
        sky0 = s['sky'] * (1 + 0.2 * rng.standard_normal(s['sky'].shape[0]))[:, None]
        beam0 = s['beam'] + 0.05 * float(jnp.abs(s['beam']).max()) * rng.standard_normal(s['beam'].shape)
        return {'sky_coeffs': sky0, 'beam_coeffs': beam0, **s['gp']}

    def test_joint_gn_converges_fast_and_monotonically(self, setup):
        s = setup
        p0 = self._start(s)
        start = _rel_loss(s, p0['sky_coeffs'], p0['beam_coeffs'])
        out, loss = s['cal'].fit_joint_sky_beam_gn(p0, n_outer=4, gains='joint')
        losses = [h['loss'] for h in s['cal'].last_gn_history]
        assert all(b <= a for a, b in zip(losses, losses[1:]))
        assert loss / s['power'] < 1e-4 * start, (start, loss / s['power'])
        assert out['sky_coeffs'].shape[0] == s['sky'].shape[0]     # full-sky output
        assert out['beam_coeffs'].shape == s['beam'].shape
        assert np.isclose(loss, s['cal'].calc_loss(out, explicit_beam=True), rtol=1e-6)

    def test_fixed_gains_untouched(self, setup):
        s = setup
        out, _ = s['cal'].fit_joint_sky_beam_gn(self._start(s), n_outer=1, gains='fixed')
        for k in s['cal']._GAIN_PARAM_KEYS:
            np.testing.assert_array_equal(np.asarray(out[k]), np.asarray(s['gp'][k]))

    def test_bad_gains_mode(self, setup):
        with pytest.raises(ValueError):
            setup['cal'].fit_joint_sky_beam_gn(self._start(setup), gains='nope')


def test_lbfgs_with_sky_mask_returns_full_sky(setup):
    """Regression: fit_joint_sky_beam_lbfgs passed the bare sky array to
    _params_to_full_space, which raised whenever a sky mask was applied."""
    s = setup
    p0 = {'sky_coeffs': s['sky'], 'beam_coeffs': s['beam'], **s['gp']}
    out, _ = s['cal'].fit_joint_sky_beam_lbfgs(
        p0, n_outer=1, lbfgs_maxiter=2, solve_every={'gains': 1, 'rfi': 0})
    assert out['sky_coeffs'].shape[0] == s['sky'].shape[0]


def test_gain_refinement_reaches_least_squares(setup):
    """Gauss-Newton refinement lowers the per-channel loss of the log-ratio gain
    estimate when the model is imperfect, and its gradient vanishes."""
    import jax
    from newnucal.gains import apply_gains
    cal = setup['cal']
    sky_act = cal._ensure_sky_is_active(setup['sky'])
    v = cal._jit_simulate_variable_beam(sky_act * 1.2, setup['beam'], cal.rot_matrices)
    rng = np.random.default_rng(5)
    pert = 0.3 * (rng.standard_normal(v.shape) + 1j * rng.standard_normal(v.shape))
    v = v * (1 + pert)                                  # imperfect model
    w = cal._effective_weights()
    cal.gain_refine_iters = 0
    g0, l0 = cal._gain_solve_and_loss_from_vis(v, cal.data, w)
    cal.gain_refine_iters = 10
    g1, l1 = cal._gain_solve_and_loss_from_vis(v, cal.data, w)
    cal.gain_refine_iters = 0
    assert float(l1) < float(l0)
    loss = lambda g: jnp.sum(w * jnp.abs(cal.data - apply_gains(v, g['log_amp'], g['phase'], g['phi'], cal.bls)) ** 2)
    gr0 = jax.grad(loss)(g0)['log_amp']
    gr1 = jax.grad(loss)(g1)['log_amp']
    assert float(jnp.abs(gr1).max()) < 1e-3 * float(jnp.abs(gr0).max())
