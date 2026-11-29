"""Band-limited (Nyquist) resampling of visibilities in time and frequency.

A drift-scan visibility is band-limited along both data axes:

* in delay, to |τ| ≤ |b|/c + τ_sky + τ_beam (geometric delay plus the
  spectral support of the sky × beam product);
* in fringe rate, to |f| ≤ ω_E (|b| + D) ν_max / c (the sky's motion through
  the fringes plus the beam's own transit; D the dish diameter).

So the forward model only needs to be evaluated on a set of nodes that
samples those supports, and native-resolution visibilities follow from a
fixed linear map. This module builds those maps from DPSS bases: with U the
DPSS basis (native grid, half-width = the support) and U_c its rows at the
nodes, ``M = U pinv(U_c)`` reproduces any signal in span(U) exactly from its
node values. Gains, flags, weights and projectors then act on native samples.

The map is applied separably: ``V_native[T, F, b] = Mt[T, t] V_c[t, f, b] Mf[F, f]``.
"""

import numpy as np

from .basis import dpss_matrix
from .utils import C

OMEGA_EARTH = 7.2921159e-5  # sidereal rotation rate, rad/s


def delay_support(bmax_m, eta_sky=0.0, eta_beam=0.0):
    """Half-width (s) of a visibility's delay support."""
    return float(bmax_m) / C + float(eta_sky) + float(eta_beam)


def fringe_rate_support(bmax_m, freq_max_hz, dish_diameter_m=14.6):
    """Half-width (Hz) of a visibility's fringe-rate support (zenith drift)."""
    return OMEGA_EARTH * (float(bmax_m) + float(dish_diameter_m)) * float(freq_max_hz) / C


def choose_nodes(n_native, n_modes, oversample=1.5):
    """Evenly spaced node indices (endpoints included) for n_modes DPSS modes."""
    m = int(min(n_native, max(2, np.ceil(oversample * n_modes))))
    return np.unique(np.round(np.linspace(0, n_native - 1, m)).astype(int))


def bandlimited_interp_matrix(x, half_width, oversample=1.5, nodes=None,
                              eigenval_cutoff=1e-12):
    """Map node values to all samples of a uniformly spaced axis.

    Parameters
    ----------
    x : array (n,)
        Uniformly spaced sample positions (Hz for frequency, s for time).
    half_width : float
        Support half-width in the reciprocal unit (s for delay, Hz for
        fringe rate).
    oversample : float
        Nodes per DPSS mode (ignored if ``nodes`` is given).
    nodes : array of int, optional
        Node indices into ``x``.
    eigenval_cutoff : float
        DPSS eigenvalue cutoff; sets the out-of-band leakage of the map.

    Returns
    -------
    M : ndarray (n, n_nodes)
    nodes : ndarray of int (n_nodes,)
    """
    x = np.asarray(x, dtype=np.float64)
    if x.size < 2:
        return np.ones((x.size, x.size)), np.arange(x.size)
    U = dpss_matrix(x, half_width, eigenval_cutoff=eigenval_cutoff).astype(np.float64)
    if nodes is None:
        nodes = choose_nodes(x.size, U.shape[1], oversample)
    nodes = np.asarray(nodes, dtype=int)
    if nodes.size < U.shape[1]:
        raise ValueError(f"{nodes.size} nodes cannot determine {U.shape[1]} DPSS modes")
    M = U @ np.linalg.pinv(U[nodes])
    return M, nodes


def contiguous_segments(t, gap_factor=1.5):
    """Split sample times into runs with no gap larger than gap_factor × median step."""
    t = np.asarray(t, dtype=np.float64)
    if t.size < 2:
        return [np.arange(t.size)]
    dt = np.diff(t)
    breaks = np.where(dt > gap_factor * np.median(dt))[0] + 1
    return np.split(np.arange(t.size), breaks)


def time_interp_matrix(t_sec, half_width_hz, oversample=1.5, gap_factor=1.5,
                       eigenval_cutoff=1e-12):
    """Block-diagonal time map over contiguous segments.

    Returns
    -------
    Mt : ndarray (ntime, n_nodes)
    nodes : ndarray of int (n_nodes,), indices into t_sec
    """
    t = np.asarray(t_sec, dtype=np.float64)
    blocks, node_list = [], []
    for seg in contiguous_segments(t, gap_factor):
        M, nd = bandlimited_interp_matrix(t[seg], half_width_hz, oversample,
                                          eigenval_cutoff=eigenval_cutoff)
        blocks.append(M)
        node_list.append(seg[nd])
    nodes = np.concatenate(node_list)
    Mt = np.zeros((t.size, nodes.size))
    r = c = 0
    for M in blocks:
        Mt[r:r + M.shape[0], c:c + M.shape[1]] = M
        r += M.shape[0]
        c += M.shape[1]
    return Mt, nodes


def apply_tf(Mt, Mf, vis_nodes):
    """Expand node visibilities (t_nodes, f_nodes, nbls) to native (T, F, nbls)."""
    import jax.numpy as jnp
    return jnp.einsum('Tt,tfb,Ff->TFb', Mt, vis_nodes, Mf)


def apply_tf_adjoint(Mt, Mf, vis_native):
    """Adjoint of :func:`apply_tf`: native (T, F, nbls) -> nodes (t, f, nbls)."""
    import jax.numpy as jnp
    return jnp.einsum('Tt,TFb,Ff->tfb', Mt, vis_native, Mf)


def build_resampler(times_sec, freqs, bmax_m, eta_sky=0.0, eta_beam=0.0,
                    oversample=1.5, pad=1.0, dish_diameter_m=14.6,
                    gap_factor=1.5, eigenval_cutoff=1e-12):
    """Node grid and maps for ``Calibrator(..., nyquist=...)``.

    Parameters
    ----------
    times_sec : array (ntime,)
        Sample times in seconds (any origin); gaps split the time axis into
        independently interpolated segments.
    freqs : array (nfreq,)
        Uniformly spaced channel frequencies (Hz).
    bmax_m : float
        Longest baseline fitted (m).
    eta_sky, eta_beam : float
        Delay half-widths (s) of the sky and beam spectral bases.
    oversample : float
        Nodes per DPSS mode. 1.5 reproduced simulated HERA visibilities to
        ~1e-6 in frequency and to the beam-interpolation floor in time.
    pad : float
        Multiplier on both support estimates.

    Returns
    -------
    dict with ``t_nodes``, ``f_nodes``, ``Mt`` (ntime, nt), ``Mf`` (nfreq, nf),
    and the supports used, ``delay_support`` (s) and ``fringe_rate_support`` (Hz).
    """
    freqs = np.asarray(freqs, dtype=np.float64)
    tau = pad * delay_support(bmax_m, eta_sky, eta_beam)
    fr = pad * fringe_rate_support(bmax_m, freqs.max(), dish_diameter_m)
    Mf, f_nodes = bandlimited_interp_matrix(freqs, tau, oversample,
                                            eigenval_cutoff=eigenval_cutoff)
    Mt, t_nodes = time_interp_matrix(times_sec, fr, oversample, gap_factor,
                                     eigenval_cutoff=eigenval_cutoff)
    return dict(t_nodes=t_nodes, f_nodes=f_nodes, Mt=Mt, Mf=Mf,
                delay_support=tau, fringe_rate_support=fr)
