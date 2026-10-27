"""
Fixed-beam drift-scan imaging, streamed over time.

With the beam held fixed and gains folded into the weights, the visibilities are
linear in the sky's spectral coefficients,

    V[t, f, b] = sum_p B(R_t p, f) H(R_t p) S[p, f] exp(+2 pi i f/c b . R_t p),
    S[p, f]    = sum_k c[p, k] A[f, k],

with p an equatorial HEALPix pixel, R_t the equatorial -> topocentric rotation,
B the power beam (bilinear in a topocentric HEALPix table, as ForwardModel does),
H the horizon and A the sky's spectral basis.  This is the same operator as
ForwardModel's 2-D hex-rect path with a fixed beam; :class:`DriftScanOperator`
evaluates it and its exact adjoint one time sample at a time, with finufft
directly, so memory does not grow with the number of samples.  ForwardModel and
Calibrator keep every sample's geometry (beam values, NUFFT points) in memory,
which limits them to a few hundred samples at sky nside 128 or more; a full
drift scan has thousands.

:class:`DriftScanProblem` adds per-visibility weights, a time-mean projector per
block of samples (to match data whose zero fringe rate was filtered), and a ridge
prior, and solves the normal equations by preconditioned conjugate gradients.
"""

from __future__ import annotations

import os
import time as _time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import healpy
import numpy as np

from .hexrect import axial_grid_size, hex_lattice_matrix
from .utils import C


def _finufft():
    import finufft
    return finufft


class DriftScanOperator:
    """Linear map from sky spectral coefficients to visibilities, fixed beam.

    Parameters
    ----------
    array : HERAArray
        Baselines (``bls``, ``bl_grid``) in the order of the visibility axis.
    freqs : array_like, (nfreq,) Hz
    rot_matrices : array_like, (ntime, 3, 3)
        Equatorial -> topocentric (x East, y North, z up) rotations, as from
        :func:`newnucal.simulate.compute_rotation_matrices`.
    beam_power : array_like, (npix_beam, nfreq)
        Power beam on a topocentric HEALPix grid (RING ordering, phi = azimuth from
        East through North), the table ForwardModel interpolates.
    sky_nside : int
        Equatorial HEALPix resolution of the sky.
    A_sky : array_like, (nfreq, nmodes)
        Sky spectral basis.
    sky_pixels : array_like of int, optional
        Equatorial pixels that are free parameters (default: all).  Pixels outside
        the set contribute nothing.
    eps : float
        finufft tolerance.  Types 1 and 2 with one tolerance are adjoint to
        rounding, so the operator pair stays consistent for CG at any eps.
    nthreads : int, optional
        Worker threads over time samples (default: ``os.cpu_count()``).  Each
        transform runs single-threaded; finufft releases the GIL.
    cache_geometry : bool
        Keep each sample's geometry after first use: the above-horizon pixels,
        the beam there (float32) and their lattice coordinates, about
        ``npix / 2 * (4 nfreq + 20)`` bytes per sample.  Computing it holds the
        GIL for most of its cost, so without the cache threads scale poorly.
    """

    def __init__(self, array, freqs, rot_matrices, beam_power, sky_nside, A_sky,
                 sky_pixels=None, eps: float = 1e-6, nthreads: int | None = None,
                 cache_geometry: bool = False):
        self.freqs = np.asarray(freqs, dtype=np.float64)
        self.rot = np.asarray(rot_matrices, dtype=np.float64)
        self.beam_power = np.ascontiguousarray(beam_power, dtype=np.float64)
        if self.beam_power.shape[1] != self.freqs.size:
            raise ValueError("beam_power must be (npix_beam, nfreq)")
        self.beam_nside = healpy.npix2nside(self.beam_power.shape[0])
        self.sky_nside = int(sky_nside)
        self.A = np.asarray(A_sky, dtype=np.float64)
        if self.A.shape[0] != self.freqs.size:
            raise ValueError("A_sky must be (nfreq, nmodes)")
        npix = healpy.nside2npix(self.sky_nside)
        self.sky_pixels = (np.arange(npix) if sky_pixels is None
                           else np.asarray(sky_pixels, dtype=np.int64))
        self.eq = np.array(healpy.pix2vec(self.sky_nside, self.sky_pixels)).T  # (npix_act, 3)
        self.eps = float(eps)
        self.nthreads = int(nthreads or os.cpu_count() or 1)

        self.nbls = int(np.asarray(array.bls).shape[0])
        self.lat_mat = hex_lattice_matrix(array)                  # (2, 2) m
        self.n_q, self.n_r = axial_grid_size(array.bl_grid)
        g = np.asarray(array.bl_grid)[:, :2].astype(np.int64)
        self.q_idx = g[:, 0] + self.n_q // 2
        self.r_idx = g[:, 1] + self.n_r // 2
        if len(set(zip(self.q_idx.tolist(), self.r_idx.tolist()))) != self.nbls:
            raise ValueError("baselines must map to distinct lattice points")
        self._geom = [None] * self.ntime if cache_geometry else None

    @property
    def ntime(self) -> int:
        return self.rot.shape[0]

    @property
    def nfreq(self) -> int:
        return self.freqs.size

    @property
    def nmodes(self) -> int:
        return self.A.shape[1]

    @property
    def npix(self) -> int:
        return self.sky_pixels.size

    # -- per-sample geometry --------------------------------------------------

    def geometry(self, t):
        """(up, beam, xi) for sample t: pixels above the horizon (indices into the
        active set), the beam there (n_up, nfreq), and their dual-lattice
        coordinates xi = A_lat^T s (2, n_up) in metres."""
        if self._geom is not None and self._geom[t] is not None:
            return self._geom[t]
        topo = self.eq @ self.rot[t].T
        up = np.nonzero(topo[:, 2] > 0)[0]
        s = topo[up]
        th = np.arccos(np.clip(s[:, 2], -1.0, 1.0))
        ph = np.mod(np.arctan2(s[:, 1], s[:, 0]), 2 * np.pi)
        px, w = healpy.get_interp_weights(self.beam_nside, th, ph)
        beam = w[0][:, None] * self.beam_power[px[0]]
        for i in range(1, 4):
            beam += w[i][:, None] * self.beam_power[px[i]]
        xi = self.lat_mat.T @ s[:, :2].T
        if self._geom is not None:
            self._geom[t] = (up.astype(np.int32), beam.astype(np.float32), xi)
            return self._geom[t]
        return up, beam, xi

    # -- forward / adjoint ------------------------------------------------------

    def _forward_one(self, t, coeffs):
        fi = _finufft()
        up, beam, xi = self.geometry(t)
        a = (coeffs[up] @ self.A.T) * beam                          # (n_up, nfreq) real
        out = np.empty((self.nfreq, self.nbls), dtype=np.complex128)
        for k, nu in enumerate(self.freqs):
            kk = 2 * np.pi * nu / C
            grid = fi.nufft2d1(kk * xi[0], kk * xi[1], a[:, k].astype(np.complex128),
                               (self.n_q, self.n_r), isign=+1, eps=self.eps, nthreads=1)
            out[k] = grid[self.q_idx, self.r_idx]
        return out

    def _adjoint_one(self, t, vis_fb):
        fi = _finufft()
        up, beam, xi = self.geometry(t)
        acc = np.empty((up.size, self.nfreq))
        grid = np.zeros((self.n_q, self.n_r), dtype=np.complex128)
        for k, nu in enumerate(self.freqs):
            kk = 2 * np.pi * nu / C
            grid[self.q_idx, self.r_idx] = vis_fb[k]
            acc[:, k] = fi.nufft2d2(kk * xi[0], kk * xi[1], grid, isign=-1,
                                    eps=self.eps, nthreads=1).real
        return up, (acc * beam) @ self.A                            # (n_up, nmodes)

    def _chunks(self, n):
        """Contiguous index ranges, one per worker thread."""
        edges = np.linspace(0, n, min(self.nthreads, max(n, 1)) + 1).astype(int)
        return [range(a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a]

    def _accumulate(self, fn, shape, n):
        """sum_i fn(i) scattered into an array of `shape`: each worker thread sums
        its own contiguous range into a private array, so per-sample results never
        queue up in memory and the main thread does one sum per worker."""
        def work(rng):
            acc = np.zeros(shape)
            for i in rng:
                up, g = fn(i)
                acc[up] += g
            return acc
        with ThreadPoolExecutor(self.nthreads) as ex:
            return sum(ex.map(work, self._chunks(n)))

    def forward(self, coeffs, times=None):
        """Visibilities (ntime, nfreq, nbls) complex for coeffs (npix, nmodes)."""
        coeffs = np.asarray(coeffs, dtype=np.float64)
        ts = np.arange(self.ntime) if times is None else np.asarray(times)
        out = np.empty((ts.size, self.nfreq, self.nbls), dtype=np.complex128)

        def work(rng):
            for i in rng:
                out[i] = self._forward_one(ts[i], coeffs)
        with ThreadPoolExecutor(self.nthreads) as ex:
            list(ex.map(work, self._chunks(ts.size)))
        return out

    def adjoint(self, vis, times=None):
        """Re(L^H vis): (npix, nmodes) real, for vis (ntime, nfreq, nbls) complex."""
        ts = np.arange(self.ntime) if times is None else np.asarray(times)
        return self._accumulate(lambda i: self._adjoint_one(ts[i], vis[i]),
                                (self.npix, self.nmodes), ts.size)

    def beam_weight(self, vis_weight_tf=None):
        """Per-pixel, per-frequency sum over samples of the squared beam times a
        (ntime, nfreq) weight: the diagonal of the normal operator in pixel space
        up to the per-pixel PSF peak (nbls * weight).  (npix, nfreq)."""
        w = np.ones((self.ntime, self.nfreq)) if vis_weight_tf is None else vis_weight_tf

        def one(t):
            up, beam, _ = self.geometry(t)
            return up, beam.astype(np.float64) ** 2 * w[t]
        return self._accumulate(one, (self.npix, self.nfreq), self.ntime)


def block_mean_projector(blocks, weights=None):
    """Return P(v) removing each block's time mean per (freq, baseline).

    ``blocks`` (ntime,) labels contiguous groups of samples.  With ``weights``
    (ntime, nfreq, nbls) >= 0 the mean is weighted; P is then a weighted
    projector (idempotent, and self-adjoint in the weighted inner product), which
    is what the weighted normal equations need: minimising
    sum w |P(d - L c)|^2 with this P is the same as fitting d - L c with one free
    complex offset per (block, freq, baseline).
    """
    blocks = np.asarray(blocks)
    labels = np.unique(blocks)
    sel = [np.nonzero(blocks == b)[0] for b in labels]

    def P(v):
        out = np.array(v, dtype=np.complex128, copy=True)
        for s in sel:
            if weights is None:
                out[s] -= out[s].mean(axis=0, keepdims=True)
            else:
                w = weights[s]
                den = w.sum(axis=0, keepdims=True)
                m = (w * out[s]).sum(axis=0, keepdims=True) / np.where(den > 0, den, 1.0)
                out[s] -= np.where(den > 0, m, out[s].mean(axis=0, keepdims=True))
        return out
    return P


class MModePreconditioner:
    """Block-diagonal (m-mode) preconditioner for a drift scan.

    Between samples the sky only rotates about the celestial pole, so for samples
    spread uniformly over a sidereal day, time-independent weights and no
    projector, the normal operator commutes with rotations in right ascension.
    On a HEALPix ring of n equally spaced pixels it is then diagonal in the ring's
    azimuthal Fourier index m: with K_j(psi) the response (beam x horizon x
    fringe, per frequency and baseline) to a point on ring j at hour angle psi
    and K^_j(m) its Fourier series coefficient,

        S^T N S = sum_m S^(m)^H D_m S^(m),   S^_jk(m) = sum_i S_jik e^{-i m phi_ji},
        D_m[(j,k),(j',k')] = sum_{f,b} (sum_t w_tfb) conj(K^_jfb(m) A_fk) K^_j'fb(m) A_fk'.

    A real sky pairs m with -m, so the real normal operator's blocks are
    (D_m + conj D_{-m}) / 2.  This class builds those blocks for the equatorial
    belt (rings with 4 nside pixels, |dec| < 41.8 deg, all of which must be
    active), adds the prior, and inverts them; pixels outside the belt get the
    per-pixel (Jacobi) block.  Coupling between the belt and the caps, the
    data's gaps and time-varying weights, and the projector are left out: the
    result is SPD and close to N^-1, and CG corrects the rest.

    Parameters
    ----------
    op : DriftScanOperator
    weights : (ntime, nfreq, nbls) visibility weights, gains' |g|^2 included
    lam : float or (npix,) prior strength
    psi_oversample : int
        Hour-angle samples per ring pixel when computing K^ (aliasing control).
    jacobi_floor : float
        Relative floor on the cap pixels' diagonal, as in DriftScanProblem.jacobi.
    fold_aliases : bool
        Include the time frequencies m + q n that fold onto pixel index m (default).
        Off, only q = 0 is kept, which is wrong wherever fringes or beam edges
        put power beyond a ring's Nyquist; kept for comparison.
    block_days : float, optional
        Mean length, in sidereal days, of the blocks whose time mean the problem's
        projector removes.  Removing a box's mean passes a fraction
        1 - sinc^2(m L) of the power at m cycles per day; each term of D_m is
        scaled by it.
    """

    def __init__(self, op: DriftScanOperator, weights, lam, psi_oversample: int = 2,
                 jacobi_floor: float = 1e-6, block_days: float | None = None,
                 fold_aliases: bool = True):
        nside = op.sky_nside
        n = 4 * nside
        self.n = n
        lam_p = np.broadcast_to(np.ravel(np.asarray(lam, dtype=np.float64)), (op.npix,)) \
            if np.size(lam) > 1 else np.full(op.npix, float(lam))
        pos = np.full(healpy.nside2npix(nside), -1, dtype=np.int64)
        pos[op.sky_pixels] = np.arange(op.npix)
        first = 2 * nside * (nside - 1) + np.arange(2 * nside + 1) * n   # belt ring starts
        belt = first[:, None] + np.arange(n)[None, :]
        full = np.all(pos[belt] >= 0, axis=1)
        if not full.all():
            raise ValueError("every belt ring must be active")
        self.belt_pos = pos[belt]                                        # (nring, n)
        nring = belt.shape[0]
        theta, phi0 = healpy.pix2ang(nside, first)
        self.phi0 = phi0
        in_belt = np.zeros(op.npix, bool)
        in_belt[self.belt_pos.ravel()] = True
        self.cap_pos = np.nonzero(~in_belt)[0]
        lam_belt = lam_p[self.belt_pos]
        if not np.allclose(lam_belt, lam_belt.mean(axis=1, keepdims=True)):
            raise ValueError("the prior must be uniform along each belt ring")
        lam_ring = lam_belt[:, 0]

        K = op.nmodes
        A = op.A
        wsum = np.sum(np.asarray(weights, dtype=np.float64), axis=0)       # (nfreq, nbls)
        # ring points at hour-angle grid psi, via the first sample's rotation
        n_psi = psi_oversample * n
        psi = 2 * np.pi * np.arange(n_psi) / n_psi
        st, ct = np.sin(theta), np.cos(theta)
        eq = np.stack([st[:, None] * np.cos(psi)[None, :], st[:, None] * np.sin(psi)[None, :],
                       np.broadcast_to(ct[:, None], (nring, n_psi))], -1).reshape(-1, 3)
        topo = eq @ op.rot[0].T
        up = topo[:, 2] > 0
        th = np.arccos(np.clip(topo[:, 2], -1, 1))
        ph = np.mod(np.arctan2(topo[:, 1], topo[:, 0]), 2 * np.pi)
        px, wi = healpy.get_interp_weights(op.beam_nside, th, ph)
        bls = np.asarray(op.lat_mat @ np.stack([op.q_idx - op.n_q // 2,
                                                op.r_idx - op.n_r // 2]))  # (2, nbls) m
        m_idx = np.fft.fftfreq(n, 1.0 / n).astype(int)                    # m for FFT order
        # Time frequencies m + q n beyond the ring's Nyquist fold onto pixel index m:
        # S^_j(m + q n) = e^{-i q n phi_j0} S^_j(m).  Each is a separate time
        # frequency of the data, so each adds its own term to D_m.
        m_full = np.fft.fftfreq(n_psi, 1.0 / n_psi).astype(int)
        qs = sorted(set(((m_full - ((m_full + n // 2) % n - n // 2)) // n).tolist()))
        if not fold_aliases:
            qs = [0]
        D = np.zeros((n, nring * K, nring * K), dtype=np.complex128)
        for f, nu in enumerate(op.freqs):
            beam = sum(wi[i] * op.beam_power[px[i], f] for i in range(4)) * up
            ph_b = np.exp(2j * np.pi * nu / C * (topo[:, :2] @ bls))         # (npts, nbls)
            Kt = (beam[:, None] * ph_b).reshape(nring, n_psi, -1)
            # K^(m) = (1/n_psi) sum_l K(psi_l) e^{+i m psi_l}, |m| < n_psi / 2
            Kf = np.fft.ifft(Kt, axis=1)
            Q = np.zeros((n, nring, nring), dtype=np.complex128)
            for q in qs:
                mm = m_idx + q * n
                ok = np.abs(mm) < n_psi // 2
                if not ok.any():
                    continue
                Kh = Kf[:, mm[ok] % n_psi, :] * np.exp(-1j * q * n * phi0)[:, None, None]
                if block_days:
                    Kh = Kh * np.sqrt(1.0 - np.sinc(mm[ok] * block_days) ** 2)[None, :, None]
                Q[ok] += np.einsum("jmb,b,kmb->mjk", np.conj(Kh), wsum[f], Kh)
            AA = np.outer(A[f], A[f])                                       # (K, K)
            D += np.einsum("mjl,kq->mjklq", Q, AA).reshape(n, nring * K, nring * K)
        neg = (-m_idx) % n
        D = 0.5 * (D + np.conj(D[neg]))
        D += np.diag(np.repeat(lam_ring, K) / n)[None]
        self.D = D
        self.Dinv = np.linalg.inv(D)
        self.m_idx = m_idx
        self.nring, self.K = nring, K

        # Jacobi blocks for the caps
        if self.cap_pos.size:
            dcap = op.beam_weight(np.sum(weights, axis=2))[self.cap_pos]
            dcap = dcap + jacobi_floor * dcap.max()
            blocks = np.einsum("fk,pf,fl->pkl", A, dcap, A) + \
                lam_p[self.cap_pos, None, None] * np.eye(K)
            self.cap_inv = np.linalg.inv(blocks)

    def _belt_apply(self, r, blocks, scale):
        """scale * F^H blocks F r on the belt, F_m,ji = e^{-i m phi_ji}."""
        n, K, nring = self.n, self.K, self.nring
        rb = r[self.belt_pos]                                              # (nring, n, K)
        # r^_jk(m) = sum_i r_jik e^{-i m phi_ji} = e^{-i m phi_j0} FFT_i
        ph = np.exp(-1j * self.m_idx[None, :] * self.phi0[:, None])        # (nring, n)
        rh = np.fft.fft(rb, axis=1) * ph[:, :, None]
        rh = rh.transpose(1, 0, 2).reshape(n, nring * K)
        yh = np.einsum("mab,mb->ma", blocks, rh).reshape(n, nring, K).transpose(1, 0, 2)
        # sum_m y^_jk(m) e^{+i m phi_ji} = n IFFT(y^ e^{+i m phi_j0})
        return (scale * n) * np.fft.ifft(yh * np.conj(ph)[:, :, None], axis=1).real

    def __call__(self, r):
        """M r ~ N^-1 r: (1/n^2) F^H D^-1 F on the belt, Jacobi on the caps."""
        out = np.empty_like(r)
        out[self.belt_pos] = self._belt_apply(r, self.Dinv, 1.0 / self.n ** 2)
        if self.cap_pos.size:
            out[self.cap_pos] = np.einsum("pkl,pl->pk", self.cap_inv, r[self.cap_pos])
        return out

    def approx_normal(self, x):
        """The approximation it inverts, F^H D F x, on the belt (caps set to zero):
        compare with the true normal operator to see how well its assumptions hold."""
        out = np.zeros_like(x)
        out[self.belt_pos] = self._belt_apply(x, self.D, 1.0)
        return out


@dataclass
class CGResult:
    x: np.ndarray
    n_iter: int
    converged: bool
    rel_resid: list = field(default_factory=list)
    objective: list = field(default_factory=list)
    seconds: float = 0.0


class DriftScanProblem:
    """Weighted least squares for the sky with a ridge prior.

    Minimises, over coefficients c (npix, nmodes),

        J(c) = sum w |P(d - L c)|^2 + sum_pk lam_pk (c_pk - c0_pk)^2

    with L the operator (gains, if any, folded in as a complex (nfreq,) or
    (ntime, nfreq) factor), w the visibility weights, P the block time-mean
    projector, and lam >= 0 the prior strength: a scalar, per pixel (npix,), or per
    coefficient (npix, nmodes), i.e. the inverse prior variance of each
    coefficient in the units of the weights.  With P the weighted
    projector, the normal equations are

        (L^H W P L + Lam) c = L^H W P d + Lam c0.
    """

    def __init__(self, op: DriftScanOperator, data, weights, blocks=None, gain=None,
                 prior=None, prior_lam=None):
        self.op = op
        self.w = np.asarray(weights, dtype=np.float64)
        self.P = (block_mean_projector(blocks, self.w) if blocks is not None
                  else (lambda v: v))
        if gain is None:
            self.g = np.ones((1, op.nfreq, 1), dtype=np.complex128)
        else:
            g = np.asarray(gain, dtype=np.complex128)
            self.g = g[None, :, None] if g.ndim == 1 else g[:, :, None]
        self.d = np.asarray(data, dtype=np.complex128)
        self.Pd = self.P(self.d)
        self.c0 = (np.zeros((op.npix, op.nmodes)) if prior is None
                   else np.asarray(prior, dtype=np.float64))
        lam = np.asarray(0.0 if prior_lam is None else prior_lam, dtype=np.float64)
        if lam.ndim == 1:
            lam = lam[:, None]
        self.lam = np.array(np.broadcast_to(lam, (op.npix, op.nmodes)))

    def model(self, c):
        return self.g * self.op.forward(c)

    def residual(self, c):
        """P(d - g L c): the residual the fit sees, (ntime, nfreq, nbls)."""
        return self.Pd - self.P(self.model(c))

    def objective(self, c, resid=None):
        r = self.residual(c) if resid is None else resid
        return float(np.sum(self.w * np.abs(r) ** 2) + np.sum(self.lam * (c - self.c0) ** 2))

    def _LH(self, v):
        return self.op.adjoint(np.conj(self.g) * v)

    def normal(self, c):
        return self._LH(self.w * self.P(self.model(c))) + self.lam * c

    def rhs(self):
        return self._LH(self.w * self.Pd) + self.lam * self.c0

    def jacobi(self, floor=1e-6):
        """Diagonal preconditioner: the pixel-space normal-operator diagonal,
        sum_t,b w |g|^2 B^2 per (pixel, frequency), projected onto the spectral
        basis per pixel (an (nmodes, nmodes) block per pixel), plus the prior."""
        wtf = np.sum(self.w * np.abs(self.g) ** 2, axis=2)          # (ntime, nfreq)
        d = self.op.beam_weight(wtf)                                 # (npix, nfreq)
        d = d + floor * d.max()
        A = self.op.A
        blocks = np.einsum("fk,pf,fl->pkl", A, d, A) + self.lam[:, :, None] * np.eye(A.shape[1])[None]
        inv = np.linalg.inv(blocks)
        return lambda r: np.einsum("pkl,pl->pk", inv, r)

    def solve(self, x0=None, maxiter=50, tol=1e-6, precond=None, callback=None,
              verbose=False):
        """Preconditioned CG on the normal equations.

        ``precond`` is a function r -> M^{-1} r (SPD), e.g. :meth:`jacobi`.
        Records, per iteration, the relative residual |b - N x| / |b| and
        q(x) = x^T N x - 2 b^T x, which differs from J(x) by a constant.  q is
        updated through the CG recurrence (q drops by alpha r.z per step), which
        costs nothing extra; evaluating J directly would cost a forward pass."""
        t0 = _time.time()
        x = (np.array(self.c0, copy=True) if x0 is None else np.array(x0, dtype=np.float64))
        b = self.rhs()
        r = b - self.normal(x)
        M = precond if precond is not None else (lambda v: v)
        z = M(r)
        p = z.copy()
        rz = float(np.sum(r * z))
        bnorm = float(np.sqrt(np.sum(b * b))) or 1.0
        # Quadratic value relative to its value at x: q(x) = x^T N x - 2 b^T x
        q = float(np.sum(x * (b - r)) - 2 * np.sum(b * x))
        res = CGResult(x=x, n_iter=0, converged=False)
        res.rel_resid.append(float(np.sqrt(np.sum(r * r))) / bnorm)
        res.objective.append(q)
        for it in range(1, maxiter + 1):
            Np = self.normal(p)
            pNp = float(np.sum(p * Np))
            if pNp <= 0:
                break
            alpha = rz / pNp
            x += alpha * p
            r -= alpha * Np
            q -= alpha * rz                       # q drops by alpha * r.z each step
            rel = float(np.sqrt(np.sum(r * r))) / bnorm
            res.rel_resid.append(rel)
            res.objective.append(q)
            res.n_iter = it
            if verbose:
                print(f"    cg {it:4d}  |r|/|b| {rel:.3e}  dq {q - res.objective[0]:+.6e}  "
                      f"{_time.time() - t0:.0f}s", flush=True)
            if callback is not None and callback(it, x) is False:
                break
            if rel < tol:
                res.converged = True
                break
            z = M(r)
            rz_new = float(np.sum(r * z))
            p = z + (rz_new / rz) * p
            rz = rz_new
        res.x = x
        res.seconds = _time.time() - t0
        return res
