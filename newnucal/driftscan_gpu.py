"""
Drift-scan operator on a GPU (cupy and two CUDA kernels), by direct sums.

Baselines sit on a hexagonal lattice, b = A_lat (q, r) with integer q, r, so the
fringe factorises along the lattice axes,

    exp(i k b . s) = exp(i k q xi_1) exp(i k r xi_2),    xi = A_lat^T s,  k = 2 pi f / c,

and one sample's visibility at frequency f on baseline (q_b, r_b) is

    V_b = sum_p a_p E1[p, q_b] E2[p, r_b],      E1[p, q] = exp(i k q xi_1p), ...

with adjoint a'_p = Re sum_b conj(E1[p, q_b] E2[p, r_b]) v_b.  Each pixel needs only
the powers of its two fringe steps exp(i k xi_1p), exp(i k xi_2p), which the kernels
generate by complex multiplication instead of storing E1 and E2:

* forward: a block builds a tile of both power tables in shared memory and each
  thread sums it into its baselines; every block writes its own partial sums,
  added afterwards, so the result does not depend on scheduling;
* adjoint: each pixel gets a thread, which keeps its table of r powers in shared
  memory and walks its q powers in registers, summing the baselines (sorted by q,
  visibilities in shared memory) of each q in turn.

The cost is n_up * nbls per (sample, frequency), against a 2-D NUFFT per (sample,
frequency), on which cufinufft spends about 2 ms of fixed overhead at these sizes.

Each pixel's phase k xi is reduced modulo 2 pi in float64 and its powers are taken in
complex64, so the operator agrees with :class:`DriftScanOperator` to about 1e-6
relative, and its forward and adjoint are adjoint to the same level.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import healpy
import numpy as np

from .driftscan import DriftScanOperator
from .utils import C


def _cupy():
    import cupy
    return cupy


MAX_AXIS = 64          # lattice coordinates per axis
MAX_BLS = 8 * 256      # baselines (the forward's per-thread accumulators x block size)

_SRC = r"""
#define NJ 8

__device__ inline float2 cmul(float2 a, float2 b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// out[i] = amp exp(i (n0 + i) kx), i < n; phases reduced modulo 2 pi in float64
__device__ inline void powers(double kx, int n0, int n, float amp, float2* out) {
    const double tp = 6.283185307179586;
    double th = kx - tp * floor(kx / tp);
    double t0 = n0 * th;
    t0 -= tp * floor(t0 / tp);
    double s, c, s0, c0;
    sincos(th, &s, &c);
    sincos(t0, &s0, &c0);
    float2 w = make_float2((float)c, (float)s);
    float2 z = make_float2(amp * (float)c0, amp * (float)s0);
    for (int i = 0; i < n; i++) { out[i] = z; z = cmul(z, w); }
}

// part[f, blk, b] = sum_{p in blk} a[f, p] e^{i k_f (q_b xi1_p + r_b xi2_p)}
extern "C" __global__ void fwd(const double* xi1, const double* xi2, const double* k,
                               const float* a, const int* qb, const int* rb, int nbls,
                               int nup, int nq, int nr, int q0, int r0, int ppb, int tile,
                               float2* part) {
    extern __shared__ float2 sh[];
    float2* Ls = sh;
    float2* Es = sh + tile * nq;
    int f = blockIdx.y, b = blockIdx.x, nblk = gridDim.x;
    int p_begin = b * ppb, p_end = min(p_begin + ppb, nup);
    double kf = k[f];
    float2 acc[NJ];
    int qj[NJ], rj[NJ];
    for (int j = 0; j < NJ; j++) {
        acc[j] = make_float2(0.f, 0.f);
        int o = threadIdx.x + j * blockDim.x;
        qj[j] = o < nbls ? qb[o] : 0;
        rj[j] = o < nbls ? rb[o] : 0;
    }
    for (int t0 = p_begin; t0 < p_end; t0 += tile) {
        int nt = min(tile, p_end - t0);
        for (int i = threadIdx.x; i < nt; i += blockDim.x) {
            int p = t0 + i;
            powers(kf * xi1[p], q0, nq, a[(long)f * nup + p], Ls + i * nq);
            powers(kf * xi2[p], r0, nr, 1.0f, Es + i * nr);
        }
        __syncthreads();
        for (int j = 0; j < NJ; j++) {
            if (threadIdx.x + j * blockDim.x >= nbls) break;
            float2 s = acc[j];
            for (int i = 0; i < nt; i++) {
                float2 l = Ls[i * nq + qj[j]], e = Es[i * nr + rj[j]];
                s.x += l.x * e.x - l.y * e.y;
                s.y += l.x * e.y + l.y * e.x;
            }
            acc[j] = s;
        }
        __syncthreads();
    }
    for (int j = 0; j < NJ; j++) {
        int o = threadIdx.x + j * blockDim.x;
        if (o < nbls) part[((long)f * nblk + b) * nbls + o] = acc[j];
    }
}

// back[f, p] = Re sum_b e^{-i k_f (q_b xi1_p + r_b xi2_p)} v[f, perm[b]], baselines
// sorted by q with group q occupying [qoff[q], qoff[q + 1]).  Each thread keeps its
// r-power table in shared memory (column tid) and walks its q powers in registers.
extern "C" __global__ void adj(const double* xi1, const double* xi2, const double* k,
                               const float2* v, const int* perm, const int* rb,
                               const int* qoff, int nbls, int nup, int nq, int nr, int q0,
                               int r0, float* back) {
    extern __shared__ float2 sh[];
    float2* vs = sh;                                  // nbls
    float2* E2 = sh + nbls;                           // nr x blockDim
    int* rs = (int*)(E2 + nr * blockDim.x);           // nbls
    int* qo = rs + nbls;                              // nq + 1
    int f = blockIdx.y, tid = threadIdx.x, nth = blockDim.x;
    for (int o = tid; o < nbls; o += nth) {
        vs[o] = v[(long)f * nbls + perm[o]];
        rs[o] = rb[o];
    }
    for (int o = tid; o <= nq; o += nth) qo[o] = qoff[o];
    __syncthreads();
    int p = blockIdx.x * nth + tid;
    if (p >= nup) return;
    double kf = k[f];
    const double tp = 6.283185307179586;
    // r powers into this thread's column of E2
    {
        double th = -kf * xi2[p];
        th -= tp * floor(th / tp);
        double t0 = r0 * th;
        t0 -= tp * floor(t0 / tp);
        double s, c, s0, c0;
        sincos(th, &s, &c);
        sincos(t0, &s0, &c0);
        float2 w = make_float2((float)c, (float)s), z = make_float2((float)c0, (float)s0);
        for (int r = 0; r < nr; r++) { E2[r * nth + tid] = z; z = cmul(z, w); }
    }
    float2 w1, z1;
    {
        double th = -kf * xi1[p];
        th -= tp * floor(th / tp);
        double t0 = q0 * th;
        t0 -= tp * floor(t0 / tp);
        double s, c, s0, c0;
        sincos(th, &s, &c);
        sincos(t0, &s0, &c0);
        w1 = make_float2((float)c, (float)s);
        z1 = make_float2((float)c0, (float)s0);
    }
    float tot = 0.f;
    for (int q = 0; q < nq; q++) {
        int o0 = qo[q], o1 = qo[q + 1];
        if (o1 > o0) {
            float2 inner = make_float2(0.f, 0.f);
            for (int o = o0; o < o1; o++) {
                float2 e = E2[rs[o] * nth + tid], g = vs[o];
                inner.x += e.x * g.x - e.y * g.y;
                inner.y += e.x * g.y + e.y * g.x;
            }
            tot += z1.x * inner.x - z1.y * inner.y;
        }
        z1 = cmul(z1, w1);
    }
    back[(long)f * nup + p] = tot;
}
"""
_MODULES = {}


def _kernel(name):
    cp = _cupy()
    dev = cp.cuda.runtime.getDevice()
    if dev not in _MODULES:
        _MODULES[dev] = cp.RawModule(code=_SRC)
    return _MODULES[dev].get_function(name)


class GPUDriftScanOperator(DriftScanOperator):
    """:class:`DriftScanOperator` evaluated on a GPU.

    Same arguments and interface (numpy in, numpy out), plus

    device : int
        CUDA device.
    points_per_block : int
        Pixels each forward block sums; one partial sum per block and baseline is
        written.

    The geometry is always cached on the device: per sample, the above-horizon
    pixels and their bilinear beam-interpolation indices and weights, 36 bytes per
    pixel (about 14 MB per sample at sky nside 256), computed on the host with
    healpy the first time it is needed.  The beam table (float32) and everything
    else are evaluated on the device from these.  ``nthreads`` sets the host
    threads for that first pass; ``eps`` and ``cache_geometry`` are ignored.
    """

    def __init__(self, *args, device: int = 0, points_per_block: int = 2048, **kwargs):
        kwargs["cache_geometry"] = False
        super().__init__(*args, **kwargs)
        cp = _cupy()
        if max(self.n_q, self.n_r) > MAX_AXIS:
            raise ValueError(f"lattice grid {self.n_q} x {self.n_r} exceeds {MAX_AXIS} per axis")
        if self.nbls > MAX_BLS:
            raise ValueError(f"{self.nbls} baselines exceed {MAX_BLS}")
        self.device = int(device)
        self.ppb = int(points_per_block)
        # forward tile: pixels per shared-memory tile, within 40 kB
        self.tile = int(min(256, 40960 // (8 * (self.n_q + self.n_r))))
        # adjoint threads per block: their r-power tables share 32 kB
        self.adj_threads = int(max(32, min(256, 32768 // (8 * self.n_r)) // 32 * 32))
        with cp.cuda.Device(self.device):
            self._eq = cp.asarray(self.eq)
            self._table = cp.asarray(self.beam_power, dtype=cp.float32)
            self._A = cp.asarray(self.A, dtype=cp.float32)
            self._latT = cp.asarray(self.lat_mat.T)
            self._k = cp.asarray(2 * np.pi * self.freqs / C)
            self._qb = cp.asarray(self.q_idx, dtype=cp.int32)
            self._rb = cp.asarray(self.r_idx, dtype=cp.int32)
            # adjoint: baselines sorted by q, and each q's range in that order
            perm = np.lexsort((self.r_idx, self.q_idx))
            self._perm = cp.asarray(perm, dtype=cp.int32)
            self._rb_sorted = cp.asarray(self.r_idx[perm], dtype=cp.int32)
            self._qoff = cp.asarray(np.searchsorted(self.q_idx[perm], np.arange(self.n_q + 1)),
                                    dtype=cp.int32)
        self._dgeom = [None] * self.ntime

    # -- geometry ---------------------------------------------------------------

    def _host_interp(self, t):
        topo = self.eq @ self.rot[t].T
        up = np.nonzero(topo[:, 2] > 0)[0]
        s = topo[up]
        th = np.arccos(np.clip(s[:, 2], -1.0, 1.0))
        ph = np.mod(np.arctan2(s[:, 1], s[:, 0]), 2 * np.pi)
        px, w = healpy.get_interp_weights(self.beam_nside, th, ph)
        return up.astype(np.int32), px.astype(np.int32), w.astype(np.float32)

    def build_geometry(self, times=None):
        """Compute (on the host, threaded) and upload any samples' geometry not yet
        on the device."""
        cp = _cupy()
        ts = [t for t in (range(self.ntime) if times is None else times)
              if self._dgeom[t] is None]
        if not ts:
            return
        with ThreadPoolExecutor(self.nthreads) as ex, cp.cuda.Device(self.device):
            for t, (up, px, w) in zip(ts, ex.map(self._host_interp, ts)):
                self._dgeom[t] = (cp.asarray(up), cp.asarray(px), cp.asarray(w))

    def _device_geometry(self, t):
        """(up, beam (n_up, nfreq) float32, xi1, xi2 (n_up,) float64) on the device."""
        cp = _cupy()
        if self._dgeom[t] is None:
            self.build_geometry([t])
        up, px, w = self._dgeom[t]
        beam = w[0][:, None] * self._table[px[0]]
        for i in range(1, 4):
            beam += w[i][:, None] * self._table[px[i]]
        s = self._eq[up] @ cp.asarray(self.rot[t][:2].T)            # (n_up, 2) x, y
        xi = s @ self._latT.T                                        # (n_up, 2)
        return up, beam, cp.ascontiguousarray(xi[:, 0]), cp.ascontiguousarray(xi[:, 1])

    def _grid_args(self, nup):
        return (np.int32(self.nbls), np.int32(nup), np.int32(self.n_q), np.int32(self.n_r),
                np.int32(-(self.n_q // 2)), np.int32(-(self.n_r // 2)))

    # -- forward / adjoint ------------------------------------------------------

    def _forward_dev(self, t, coeffs_dev, out_dev):
        """Write the sample's (nfreq, nbls) visibilities into out_dev."""
        cp = _cupy()
        up, beam, xi1, xi2 = self._device_geometry(t)
        a = cp.ascontiguousarray(((coeffs_dev[up] @ self._A.T) * beam).T)   # (nfreq, n_up)
        nup = int(up.size)
        nblk = -(-nup // self.ppb)
        part = cp.empty((self.nfreq, nblk, self.nbls), dtype=cp.complex64)
        _kernel("fwd")((nblk, self.nfreq), (256,),
                       (xi1, xi2, self._k, a, self._qb, self._rb, *self._grid_args(nup),
                        np.int32(self.ppb), np.int32(self.tile), part),
                       shared_mem=8 * self.tile * (self.n_q + self.n_r))
        out_dev[:] = part.sum(axis=1, dtype=cp.complex128)

    def _adjoint_dev(self, t, vis_dev, acc_dev):
        """acc_dev[up] += Re(L_t^H vis_t), (npix, nmodes)."""
        cp = _cupy()
        up, beam, xi1, xi2 = self._device_geometry(t)
        nup = int(up.size)
        back = cp.empty((self.nfreq, nup), dtype=cp.float32)
        nth = self.adj_threads
        _kernel("adj")((-(-nup // nth), self.nfreq), (nth,),
                       (xi1, xi2, self._k, cp.ascontiguousarray(vis_dev), self._perm,
                        self._rb_sorted, self._qoff, *self._grid_args(nup), back),
                       shared_mem=12 * self.nbls + 4 * (self.n_q + 1) + 8 * self.n_r * nth)
        acc_dev[up] += (back.T * beam) @ self._A

    def forward(self, coeffs, times=None):
        """Visibilities (ntime, nfreq, nbls) complex128 for coeffs (npix, nmodes)."""
        cp = _cupy()
        ts = np.arange(self.ntime) if times is None else np.asarray(times)
        with cp.cuda.Device(self.device):
            self.build_geometry(ts)
            c = cp.asarray(coeffs, dtype=cp.float32)
            buf = cp.empty((ts.size, self.nfreq, self.nbls), dtype=cp.complex128)
            for i, t in enumerate(ts):
                self._forward_dev(t, c, buf[i])
            return buf.get()

    def adjoint(self, vis, times=None):
        """Re(L^H vis): (npix, nmodes) float64, for vis (ntime, nfreq, nbls)."""
        cp = _cupy()
        ts = np.arange(self.ntime) if times is None else np.asarray(times)
        with cp.cuda.Device(self.device):
            self.build_geometry(ts)
            v = cp.asarray(vis, dtype=cp.complex64)
            acc = cp.zeros((self.npix, self.nmodes), dtype=cp.float32)
            for i, t in enumerate(ts):
                self._adjoint_dev(t, v[i], acc)
            return acc.get().astype(np.float64)

    def beam_weight(self, vis_weight_tf=None):
        """As :meth:`DriftScanOperator.beam_weight`, on the device."""
        cp = _cupy()
        with cp.cuda.Device(self.device):
            self.build_geometry()
            w = (cp.ones((self.ntime, self.nfreq), dtype=cp.float32) if vis_weight_tf is None
                 else cp.asarray(vis_weight_tf, dtype=cp.float32))
            acc = cp.zeros((self.npix, self.nfreq), dtype=cp.float64)
            for t in range(self.ntime):
                up, beam, _, _ = self._device_geometry(t)
                acc[up] += (beam ** 2 * w[t]).astype(cp.float64)
            return acc.get()
