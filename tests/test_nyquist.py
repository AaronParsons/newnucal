"""Band-limited (time, frequency) node grid for the forward model."""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import jax.numpy as jnp
import pytest
from astropy.time import Time
from astropy.coordinates import EarthLocation

from newnucal import nyquist as nq
from newnucal.array import HERAArray
from newnucal.basis import SkyBasis, BeamBasis, dpss_matrix
from newnucal.sky import SkyModel
from newnucal.beam import BeamModel
from newnucal.simulate import compute_rotation_matrices
from newnucal.calibrator import Calibrator

HERA_LOC = EarthLocation.from_geodetic(lat=-30.72152612068926, lon=21.42830382686301,
                                       height=1051.69)


class TestMaps:

    def test_in_band_signal_reproduced_exactly(self):
        x = np.linspace(140e6, 160e6, 80, endpoint=False)
        M, nodes = nq.bandlimited_interp_matrix(x, 300e-9, oversample=1.5)
        U = dpss_matrix(x, 300e-9, eigenval_cutoff=1e-12)
        rng = np.random.default_rng(0)
        y = U @ (rng.standard_normal(U.shape[1]) + 1j * rng.standard_normal(U.shape[1]))
        assert nodes.size < x.size
        np.testing.assert_allclose(M @ y[nodes], y, atol=1e-8 * np.abs(y).max())

    def test_too_few_nodes_raises(self):
        x = np.linspace(0, 1, 50)
        with pytest.raises(ValueError):
            nq.bandlimited_interp_matrix(x, 10.0, nodes=[0, 49])

    def test_time_segments_block_diagonal(self):
        t = np.concatenate([np.arange(30) * 30.0, 5000 + np.arange(20) * 30.0])
        Mt, nodes = nq.time_interp_matrix(t, 3e-3)
        assert len(nq.contiguous_segments(t)) == 2
        first = nodes < 30
        assert np.all(Mt[:30][:, ~first] == 0) and np.all(Mt[30:][:, first] == 0)

    def test_apply_adjoint(self):
        rng = np.random.default_rng(1)
        Mt, Mf = rng.standard_normal((9, 4)), rng.standard_normal((7, 3))
        a = rng.standard_normal((4, 3, 5)) + 1j * rng.standard_normal((4, 3, 5))
        b = rng.standard_normal((9, 7, 5)) + 1j * rng.standard_normal((9, 7, 5))
        lhs = np.vdot(b, np.asarray(nq.apply_tf(Mt, Mf, a)))
        rhs = np.vdot(np.asarray(nq.apply_tf_adjoint(Mt, Mf, b)), a)
        assert np.isclose(lhs, rhs)


NT, NF = 48, 48
FREQS = np.linspace(140e6, 160e6, NF, endpoint=False)
ETA = 60e-9


@pytest.fixture(scope="module")
def pair():
    """Native and node-grid calibrators on the same noise-free data."""
    sky_m = SkyModel(8, FREQS, SkyBasis.from_dpss(FREQS, ETA))
    beam_m = BeamModel(32, FREQS, BeamBasis.from_dpss(FREQS, ETA))
    t0 = Time("2018-08-31T04:02:30", scale="utc")
    t_sec = np.arange(NT) * 60.0
    rot = compute_rotation_matrices(Time(t0.jd + t_sec / 86400, format="jd"), HERA_LOC)
    arr = HERAArray.from_hex(2)
    bmax = float(np.max(np.linalg.norm(np.asarray(arr.bls)[:, :2], axis=1)))
    rng = np.random.default_rng(2)
    sky = jnp.array(sky_m.project(
        (1 + rng.random(sky_m.npix))[:, None] * (FREQS / 150e6)[None, :] ** -2.5))
    zeros = np.zeros((NT, NF, len(arr.bls)), complex)
    cal0 = Calibrator(arr, beam_m, sky_m, FREQS, rot, zeros)
    vis = np.asarray(cal0._jit_simulate_variable_beam(sky, jnp.array(beam_m.coeffs),
                                                      cal0.rot_matrices))
    nyq = nq.build_resampler(t_sec, FREQS, bmax, ETA, ETA, oversample=1.5)
    native = Calibrator(arr, beam_m, sky_m, FREQS, rot, vis)
    nodes = Calibrator(arr, beam_m, sky_m, FREQS, rot, vis, nyquist=nyq)
    return dict(native=native, nodes=nodes, sky=sky, beam=jnp.array(beam_m.coeffs),
                vis=vis, nyq=nyq)


class TestCalibratorNodes:

    def test_node_grid_is_smaller(self, pair):
        nyq = pair['nyq']
        assert nyq['t_nodes'].size < NT and nyq['f_nodes'].size < NF
        assert pair['nodes'].rot_matrices.shape[0] == nyq['t_nodes'].size
        assert pair['nodes'].ntime == NT and pair['nodes'].nfreq == NF

    def test_simulate_matches_native(self, pair):
        p = {'sky_coeffs': pair['sky'], 'beam_coeffs': pair['beam']}
        v_nodes = np.asarray(pair['nodes']._jit_simulate_variable_beam(
            p['sky_coeffs'], p['beam_coeffs'], pair['nodes'].rot_matrices))
        assert v_nodes.shape == pair['vis'].shape
        err = np.linalg.norm(v_nodes - pair['vis']) / np.linalg.norm(pair['vis'])
        assert err < 5e-3, err

    def test_init_params_native_gain_shapes(self, pair):
        p = pair['nodes'].init_params()
        assert p['log_amp'].shape == (NT, NF) and p['phi'].shape == (NT, 2, NF)

    def test_gn_and_cg_run_on_nodes(self, pair):
        cal = pair['nodes']
        p0 = cal.init_params()
        p0['sky_coeffs'] = pair['sky'] * 1.3
        p0['beam_coeffs'] = pair['beam']
        start = cal.calc_loss(p0, explicit_beam=True)
        _, loss = cal.fit_joint_sky_beam_gn(p0, n_outer=3)
        assert loss < 1e-3 * start
        gp = {k: p0[k] for k in cal._GAIN_PARAM_KEYS}
        _, loss_cg = cal.fit_sky_cg(p0['sky_coeffs'], gp, maxiter=20)
        assert loss_cg < 1e-2 * cal.calc_loss({'sky_coeffs': p0['sky_coeffs'], **gp})

    def test_dirty_solvers_refuse_nodes(self, pair):
        cal = pair['nodes']
        p0 = cal.init_params()
        with pytest.raises(NotImplementedError):
            cal.init_alternating_dirty_state(p0)

    def test_bad_map_shapes(self, pair):
        nyq = dict(pair['nyq'], Mt=pair['nyq']['Mt'][:-1])
        c = pair['native']
        with pytest.raises(ValueError):
            Calibrator(HERAArray.from_hex(2), c.beam_model,
                       SkyModel(8, FREQS, SkyBasis.from_dpss(FREQS, ETA)),
                       FREQS, c.rot_matrices, pair['vis'], nyquist=nyq)
