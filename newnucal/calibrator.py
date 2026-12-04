"""
Calibrator — ties together ForwardModel, gain parameters, and optimisation.
"""

import signal as _signal
import time as _time
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import jax
import jax.numpy as jnp
import healpy

from .array import HERAArray
from .beam import BeamModel
from .basis import basis_project
from .simulate import ForwardModel
from . import nyquist as _nyq
from .gains import apply_gains, init_gain_params
from .rfi import (
    prepare_initial_channel_weights,
    fit_channel_weights_local_chi2_exponential,
)
from .utils import DTYPE_R_JAX, DTYPE_R_NPY, DTYPE_C_JAX, C


DEFAULT_JOINT_SOLVE_EVERY = {'gains': 4, 'rfi': 2}


def _subset_freqs(model, f_nodes):
    """Shallow copy of a Sky/BeamModel whose basis keeps only node channels.

    Coefficients are unchanged (same modes), so parameters carry over.
    """
    import copy
    out = copy.copy(model)
    out.basis = copy.copy(model.basis)
    out.basis.A = np.asarray(model.basis.A)[f_nodes]
    if getattr(model, 'freqs', None) is not None:
        out.freqs = np.asarray(model.freqs)[f_nodes]
    return out


class _StopFitFlag:
    def __init__(self):
        self.stop = False

    def __call__(self, signum, frame):
        self.stop = True
        print("\n  [stop requested — finishing current iteration and returning]", flush=True)

    @staticmethod
    def install(flag):
        try:
            return _signal.signal(_signal.SIGINT, flag)
        except (ValueError, OSError):
            return None

    @staticmethod
    def restore(old_handler):
        if old_handler is not None:
            try:
                _signal.signal(_signal.SIGINT, old_handler)
            except (ValueError, OSError):
                pass


class AndersonAccelerator:
    """Anderson acceleration buffer for fixed-point iterations.

    Accumulates iterates and residuals in a sliding window, then proposes a
    mixed candidate via constrained least-squares.  Works on flat numpy arrays;
    the caller is responsible for flattening inputs and reshaping outputs.

    Parameters
    ----------
    history : int
        Maximum number of past iterates to keep.  ``0`` disables AA.
    start : int
        Number of plain steps to take before the first AA proposal.
        The step counter increments after each :meth:`push` call, so
        ``start=2`` activates AA from the third push onward (consistent
        with the original per-loop counter behaviour).
    damping : float
        Mixing weight: proposal = ``(1-damping)*g_plain + damping*g_aa``.
    ridge : float
        Tikhonov regularisation coefficient for the least-squares solve,
        applied relative to the Gram-matrix trace.
    """

    def __init__(
        self,
        history: int,
        start: int = 2,
        damping: float = 0.5,
        ridge: float = 1e-4,
        step_gain_max: float = 20.0,
        min_step_gain: float = 0.1,
        step_gain_factor: float = 2.0,
    ):
        self.history    = history
        self.start      = start
        self.damping    = damping
        self.ridge      = ridge
        self._step_gain_max = step_gain_max
        self._min_step_gain = min_step_gain
        self._step_gain_factor = step_gain_factor
        self.step_gain = 1.0
        self.last_push_boosted = False
        self._hist_g: deque[np.ndarray] = deque(maxlen=history)
        self._hist_f: deque[np.ndarray] = deque(maxlen=history)
        self._step = 0

    def push(
        self, x_flat: np.ndarray, g_flat: np.ndarray
    ) -> np.ndarray | None:
        """Record one plain step and return an AA-mixed candidate, or None.

        Parameters
        ----------
        x_flat : np.ndarray, shape (n,)
            Current iterate, flattened to 1-D float64.
        g_flat : np.ndarray, shape (n,)
            Plain fixed-point step result, flattened to 1-D float64.

        Returns
        -------
        np.ndarray or None
            Damped AA proposal ``(1-damping)*g_flat + damping*g_aa``, or
            ``None`` when AA is disabled, not yet active, or the mixing
            coefficients fail validity checks (non-finite beta values).
        """
        if self.history == 0:
            self.last_push_boosted = False
            return None

        self.last_push_boosted = False
        f_flat = g_flat - x_flat
        self._hist_g.append(g_flat.copy())
        self._hist_f.append(f_flat.copy())

        candidate = None
        if self._step >= self.start and len(self._hist_f) >= 2:
            F    = np.stack(self._hist_f, axis=0)
            beta = self._solve_coeffs(F, self.ridge)
            if beta is not None and np.all(np.isfinite(beta)):
                g_aa = np.tensordot(beta, np.stack(self._hist_g, axis=0), axes=1)
                candidate = (1.0 - self.damping) * g_flat + self.damping * g_aa
            else:
                # Gram ill-conditioned or non-finite beta: boost step_gain and clear history
                self.step_gain = min(self.step_gain * self._step_gain_factor, self._step_gain_max)
                self.last_push_boosted = True
                self.clear(reset_step_gain=False)

        self._step += 1
        return candidate

    def clear(self, reset_step_gain: bool = True):
        """Reset history and step counter.

        Parameters
        ----------
        reset_step_gain : bool
            If True (default), also reset step_gain to 1.0. Set to False when
            clearing history as part of step_gain adjustment.
        """
        self._hist_g.clear()
        self._hist_f.clear()
        self._step = 0
        if reset_step_gain:
            self.step_gain = 1.0

    def report_step_gain(self, eff_gain: float):
        """Persist the effective step gain used by the caller.

        Parameters
        ----------
        eff_gain : float
            Step gain multiplier that was successfully used (or 0 if no improvement).
        """
        if eff_gain > 0:
            self.step_gain = eff_gain
        else:
            self.step_gain = max(self.step_gain / self._step_gain_factor, self._min_step_gain)

    @staticmethod
    def _solve_coeffs(F: np.ndarray, ridge: float = 1e-8) -> np.ndarray | None:
        """Constrained least-squares mixing coefficients.

        Solves ``min ||F^T beta||`` subject to ``sum(beta) = 1`` with
        Tikhonov regularisation ``ridge * trace(G) * I`` added to the
        Gram matrix ``G = F F^T``.

        Returns None if Gram matrix is ill-conditioned (eigenvalue ratio > 1/ridge),
        signalling that larger plain steps should be tried.

        Parameters
        ----------
        F : np.ndarray, shape (m, n)
            Residual matrix whose rows are past residuals ``f_i = g_i - x_i``.

        Returns
        -------
        beta : np.ndarray, shape (m,) or None
        """
        n = F.shape[0]
        assert n >= 2  # only call when len(hist_f) >= 2
        gram = F @ F.T
        eigs = np.linalg.eigvalsh(gram)  # ascending order: eigs[-1] is largest
        eig_max = eigs[-1]
        # Check conditioning: if largest eigenvalue >> second-largest, skip AA
        eig_second = eigs[-2]
        if eig_max * ridge > eig_second:
            return None  # ill-conditioned: signal that larger steps are needed

        gram = gram + ridge * eig_max * np.eye(n, dtype=gram.dtype)
        kkt = np.block([
            [gram, np.ones((n, 1), dtype=gram.dtype)],
            [np.ones((1, n), dtype=gram.dtype), np.zeros((1, 1), dtype=gram.dtype)],
        ])
        rhs = np.zeros(n + 1, dtype=gram.dtype)
        rhs[-1] = 1.0
        sol = np.linalg.lstsq(kkt, rhs, rcond=None)[0]
        return sol[:n]


@dataclass
class AlternatingDirtyFitState:
    """Persistent state for resumable fit_alternating_dirty runs."""
    params: dict
    settings: dict = field(default_factory=dict)
    loss: float | None = None
    reduced_chi2: float | None = None
    step: int = 0

    sky_acc: AndersonAccelerator | None = None
    beam_acc: AndersonAccelerator | None = None

    eff_sky: float | None = None
    eff_beam: float | None = None
    eff_gains: float | None = None

    n_sky: int = 0
    n_beam: int = 0
    n_gains: int = 0

    n_since_sky: int = 0
    n_since_beam: int = 0
    n_since_gains: int = 0

    beam_dirty_pending: bool = False
    stop_reason: str | None = None
    subtract_static_sky: bool = False  # Whether to subtract cached static sky from data


@dataclass
class JointSkyBeamDirtyFitState:
    """Persistent state for resumable fit_joint_sky_beam_dirty runs."""
    params: dict
    settings: dict = field(default_factory=dict)
    loss: float | None = None
    reduced_chi2: float | None = None
    step: int = 0

    joint_acc: AndersonAccelerator | None = None

    eff_joint: float | None = None
    eff_gains: float | None = None
    eff_rfi: float | None = None

    n_joint: int = 0
    n_gains: int = 0
    n_rfi: int = 0

    n_since_joint: int = 0
    n_since_gains: int = 0
    n_since_rfi: int = 0

    stop_reason: str | None = None
    subtract_static_sky: bool = False
    rfi_history: list | None = None


class Calibrator:
    _GAIN_PARAM_KEYS = ('log_amp', 'phase', 'phi')

    @staticmethod
    def _joint_solve_every_or_default(solve_every: dict | None) -> dict:
        if solve_every is None:
            return dict(DEFAULT_JOINT_SOLVE_EVERY)
        return dict(solve_every)

    def __init__(
        self,
        array: HERAArray,
        beam_model: BeamModel,
        sky_model,
        freqs,
        rot_matrices,
        data,
        eps: float = 1e-6,
        eta_max: float | None = None,
        eta_padding: float = 0.0,
        channel_weights=None,
        inv_noise_var=None,
        noise_sigma=None,
        method: str = '2d',
        t_chunk_size: int = 12,
        project_out_time_mean: bool = False,
        nyquist: dict | None = None,
        gain_refine_iters: int = 0,
    ):
        """
        Parameters
        ----------
        sky_model : SkyModel
            Sky model providing ``nside`` and the spectral basis ``A_sky``.
        method : {'3d', '2d'}
            Forward-model path.  ``'2d'`` uses per-frequency type-1 2D NUFFTs on
            the compact hex-rect grid — typically 10–30× faster when the
            channel spacing satisfies the critical Nyquist condition (default).
            ``'3d'`` uses a single type-3 NUFFT per time step.
        t_chunk_size : int, optional
            Number of time steps to process per chunk in simulate.
            Default 12 (~6–12× memory reduction for 96-time observations).
            Set to ntime to disable chunking.
        project_out_time_mean : bool, optional
            If True, apply the projector ``P(x) = x − mean_t(x)`` (per baseline
            and channel) to both the data (once, here) and every simulated
            model visibility.  Use when the data have had a fringe-rate-zero
            notch applied (e.g. HERA FR0-filtered LST stacks): the sky model
            cannot represent the missing near-static component, so the fit
            must be carried out in the projected subspace.  ``P`` is linear,
            idempotent and self-adjoint, so L-BFGS gradients remain exact;
            dirty-map adjoint steps remain exact when weights are constant in
            time and a good approximation otherwise.  Requires ``ntime > 1``.
        nyquist : dict, optional
            Evaluate the forward model only on band-limited (time, frequency)
            nodes and expand to the native samples with fixed DPSS maps, as
            built by :func:`newnucal.nyquist.build_resampler` (keys
            ``t_nodes``, ``f_nodes``, ``Mt``, ``Mf``). Data, weights, gains and
            the time-mean projector stay at native resolution, so per-channel
            gains and soft RFI weights keep their meaning while the NUFFT cost
            scales with the node count. ``self.rot_matrices`` then holds the
            node times. Dirty-map solvers are not supported in this mode (use
            CG, L-BFGS or Gauss-Newton).
        gain_refine_iters : int, optional
            Exact Gauss-Newton refinements applied after the closed-form
            (log-ratio) gain solve; see :meth:`_refine_gains`. 0 keeps the
            log-ratio estimate. The refinement makes each gain solve the exact
            least-squares optimum (it matters when model phase errors approach
            π, where the log ratio wraps), but it does not remove the floor
            that alternating gains with sky/beam updates leaves; for that use
            ``fit_joint_sky_beam_gn(gains='joint')``.
        """
        if method not in ('3d', '2d'):
            raise ValueError(f"method must be '3d' or '2d', got {method!r}")
        self.method = method
        self.t_chunk_size = t_chunk_size
        self.gain_refine_iters = int(gain_refine_iters)

        self.freqs = jnp.array(freqs, dtype=DTYPE_R_JAX)
        self.rot_matrices = jnp.array(rot_matrices, dtype=DTYPE_R_JAX)
        self.data = jnp.array(data, dtype=DTYPE_C_JAX)
        self.project_out_time_mean = bool(project_out_time_mean)
        if self.project_out_time_mean:
            if self.data.shape[0] < 2:
                raise ValueError(
                    "project_out_time_mean requires ntime > 1 "
                    f"(got ntime={self.data.shape[0]})"
                )
            self.data = self.data - jnp.mean(self.data, axis=0, keepdims=True)
        self.bls = jnp.array(array.bls, dtype=DTYPE_R_JAX)
        self.log_ch_weights = jnp.zeros(self.data.shape[:2], dtype=DTYPE_R_JAX)
        self.inv_noise_var = jnp.ones(self.data.shape[:2], dtype=DTYPE_R_JAX)
        self._inv_noise_var_np = np.ones(self.data.shape[:2], dtype=DTYPE_R_NPY)
        self.visibility_weights = jnp.ones(self.data.shape, dtype=DTYPE_R_JAX)
        self._visibility_weights_np = np.ones(self.data.shape, dtype=DTYPE_R_NPY)
        self._visibility_weight_metadata = None
        self._visibility_weight_generation = 0

        self.A_sky = np.asarray(sky_model.A, dtype=DTYPE_R_NPY)  # (nfreq, nmodes)
        sky_nside  = sky_model.nside
        self.beam_model = beam_model

        # Optional band-limited node grid for the forward model.
        self.nyquist = nyquist
        self.rot_matrices_native = self.rot_matrices
        fwd_sky, fwd_beam, fwd_freqs = sky_model, beam_model, freqs
        if nyquist is not None:
            t_nodes = np.asarray(nyquist['t_nodes'], dtype=int)
            f_nodes = np.asarray(nyquist['f_nodes'], dtype=int)
            Mt = np.asarray(nyquist['Mt'], dtype=DTYPE_R_NPY)
            Mf = np.asarray(nyquist['Mf'], dtype=DTYPE_R_NPY)
            ntime_n, nfreq_n = self.data.shape[:2]
            if Mt.shape != (ntime_n, t_nodes.size) or Mf.shape != (nfreq_n, f_nodes.size):
                raise ValueError(
                    f"nyquist maps Mt {Mt.shape}, Mf {Mf.shape} do not match data "
                    f"({ntime_n}, {nfreq_n}) and nodes ({t_nodes.size}, {f_nodes.size})")
            self._nyq_Mt = jnp.array(Mt, dtype=DTYPE_R_JAX)
            self._nyq_Mf = jnp.array(Mf, dtype=DTYPE_R_JAX)
            self.rot_matrices = self.rot_matrices[t_nodes]
            fwd_freqs = np.asarray(freqs)[f_nodes]
            fwd_sky = _subset_freqs(sky_model, f_nodes)
            fwd_beam = _subset_freqs(beam_model, f_nodes)

        self.fwd = ForwardModel(
            array,
            fwd_sky,
            fwd_beam,
            fwd_freqs,
            eps=eps,
            eta_max=eta_max,
            eta_padding=eta_padding,
            method=method,
        )
        self.fwd.precompute_time_geometry(self.rot_matrices)

        self.pixel_mask = None  # No mask initially
        self.beam_mask = None   # No beam mask initially
        self._npix_full = self.fwd.npix_sky  # Store original full-sky size (before any masking)
        self._active_size = self._npix_full   # cached; updated by apply_sky_mask
        self._pixel_indices = None            # int32 indices of active pixels; None means all
        self._cached_static_vis = None        # Cached visibility of static (unmasked) pixels
        self._static_sky_cached = False       # Whether static sky contribution is cached

        self._select_methods()
        self._jit_loss = jax.jit(self._loss)
        self._jit_val_grad = jax.jit(jax.value_and_grad(self._loss))
        self._jit_loss_variable_beam = jax.jit(self._loss_variable_beam)
        self._jit_residual_variable_beam = jax.jit(self._residual_variable_beam)
        self._jit_residual_and_loss_variable_beam = jax.jit(self._residual_and_loss_variable_beam)
        self._jit_residual_and_loss_beam_spec_horizon = jax.jit(self._residual_and_loss_beam_spec_horizon)
        self._jit_rfi_residual_and_observed_power_variable_beam = jax.jit(
            self._rfi_residual_and_observed_power_variable_beam
        )
        self._jit_simulate = jax.jit(self._sim_fn)
        self._jit_simulate_variable_beam = jax.jit(self._var_beam_sim_fn)
        self._jit_gain_solve_and_loss = jax.jit(self._gain_solve_and_loss_from_vis)
        self._compile_adjoint_updates()
        self._variable_beam_eval_cache = None  # (sky, beam, log_amp, phase, phi, weighted_resid_for_adjoint, loss)

        # L-BFGS solver + helpers are built lazily on the first call to
        # fit_joint_sky_beam_lbfgs and cached so repeated calls don't recompile.
        # _recompile_jit() resets them when masks / shapes change.
        self._lbfgs_solver = None
        self._lbfgs_grad_unscaled = None
        self._lbfgs_diag_gn_fn = None  # jit'd diagonal GN preconditioner
        self._lbfgs_solver_cfg = None  # (maxiter, history_size, tol, linesearch)
        self._cg_adj = None            # cached gain-free adjoint for fit_sky_cg
        self._cg_adj_size = None
        self._dec_gauge_geom = None    # cached declination geometry for the 'dec' gauge

        self.set_channel_weights(channel_weights)
        self.set_inv_noise_var(inv_noise_var)
        if noise_sigma is not None:
            self.set_noise_sigma(noise_sigma)

        # Warn if there are permanently below-horizon pixels
        altitude_mask = self.build_sky_mask_altitude(min_altitude_deg=0.0)
        npix_below_horizon = int((~altitude_mask).sum())
        if npix_below_horizon > 0:
            npix_above_horizon = int(altitude_mask.sum())
            print(f"  WARNING: {npix_below_horizon} sky pixels are never above the horizon. "
                  f"Call cal.apply_sky_mask(cal.build_sky_mask_altitude(...)) to remove them before fitting.")
            print(f"  ({npix_above_horizon} above-horizon pixels retained after cut)")

    def _select_methods(self):
        """Bind forward/adjoint callables based on self.method. Only JIT the selected path."""
        if self.method == '2d':
            sim_fn          = lambda sc, rm: self.fwd.simulate_2d(sc, rm, t_chunk_size=self.t_chunk_size)
            var_beam_sim_fn = self.fwd.simulate_variable_beam_2d
            self._sky_update_fn     = self.fwd.accumulate_equatorial_sky_update_2d
            self._beam_update_fn    = self.fwd.accumulate_beam_update_2d
            self._combined_update_fn = self.fwd.accumulate_sky_and_beam_update_2d
        else:  # method == '3d'
            sim_fn          = lambda sc, rm: self.fwd.simulate_3d(sc, rm, t_chunk_size=self.t_chunk_size)
            var_beam_sim_fn = self.fwd.simulate_variable_beam_3d
            self._sky_update_fn     = self.fwd.accumulate_equatorial_sky_update_3d
            self._beam_update_fn    = self.fwd.accumulate_beam_update_3d
            self._combined_update_fn = self.fwd.accumulate_sky_and_beam_update_3d

        if getattr(self, 'nyquist', None) is not None:
            # Forward model on the nodes, expanded to native (t, f) samples.
            Mt, Mf = self._nyq_Mt, self._nyq_Mf
            base_sim, base_var = sim_fn, var_beam_sim_fn
            sim_fn = lambda sc, rm: _nyq.apply_tf(Mt, Mf, base_sim(sc, rm))
            var_beam_sim_fn = lambda sc, bc, rm: _nyq.apply_tf(Mt, Mf, base_var(sc, bc, rm))

        if self.project_out_time_mean:
            # P(x) = x − mean_t(x) applied to every simulated visibility, so
            # all consumers (loss, residuals, gain solve, static-sky cache,
            # public simulate) operate in the projected subspace that matches
            # the projected data.
            def _project(vis):
                return vis - jnp.mean(vis, axis=0, keepdims=True)
            self._sim_fn          = lambda sc, rm: _project(sim_fn(sc, rm))
            self._var_beam_sim_fn = lambda sc, bc, rm: _project(var_beam_sim_fn(sc, bc, rm))
        else:
            self._sim_fn          = sim_fn
            self._var_beam_sim_fn = var_beam_sim_fn

    def _compile_adjoint_updates(self):
        """Compile selected dirty-map adjoint update functions."""
        self._jit_sky_update_fn = jax.jit(self._sky_update_fn)
        self._jit_beam_update_fn = jax.jit(self._beam_update_fn)
        self._jit_combined_update_fn = jax.jit(self._combined_update_fn)

    def _clear_loss_caches(self):
        self._fit_gains_linear_cache = None
        self._fit_gains_linear_variable_beam_cache = None
        self._variable_beam_eval_cache = None

    def _require_native_grid(self, what):
        if getattr(self, 'nyquist', None) is not None:
            raise NotImplementedError(
                f"{what} uses per-sample dirty-map adjoints and does not support the "
                "nyquist node grid; use fit_sky_cg, fit_joint_sky_beam_lbfgs or "
                "fit_joint_sky_beam_gn")

    def _get_active_size(self):
        """Return number of active pixels after masking."""
        return self._active_size

    def _ensure_sky_is_active(self, sky_coeffs):
        """Convert full-sky to active pixels if needed, return active sky."""
        if sky_coeffs.shape[0] == self._npix_full:
            if self._pixel_indices is not None:
                return sky_coeffs[self._pixel_indices]
            return sky_coeffs
        elif sky_coeffs.shape[0] == self._active_size:
            return sky_coeffs
        else:
            raise ValueError(
                f"sky_coeffs size {sky_coeffs.shape[0]} doesn't match "
                f"full {self._npix_full} or active {self._active_size}"
            )

    def _beam_coeffs_full(self, beam_coeffs):
        """Return full-beam coefficients, expanding masked input if needed."""
        if beam_coeffs is None:
            return None

        npix_full = healpy.nside2npix(self.beam_model.nside)
        if np.shape(beam_coeffs)[0] == npix_full:
            return beam_coeffs

        bc = jnp.array(beam_coeffs, dtype=DTYPE_R_JAX)
        if self.beam_mask is not None and bc.shape[0] == int(self.beam_mask.sum()):
            full = jnp.array(self.fwd._beam_coeffs_full, dtype=DTYPE_R_JAX)
            return full.at[self.fwd._beam_indices].set(bc)

        raise ValueError(
            f"beam_coeffs size {bc.shape[0]} doesn't match full beam {npix_full}"
            + (
                f" or active beam {int(self.beam_mask.sum())}"
                if self.beam_mask is not None else ""
            )
        )

    def _params_to_active_space(self, params):
        """Convert parameter dict from full-sky to active pixels if masked.

        Only sky_coeffs are masked; beam_coeffs are always full-size.
        """
        out = {}
        if 'sky_coeffs' in params and params['sky_coeffs'] is not None:
            out['sky_coeffs'] = self._ensure_sky_is_active(params['sky_coeffs'])
        else:
            out['sky_coeffs'] = params.get('sky_coeffs')

        # Beam coeffs are exposed as full-size parameters. For backward
        # compatibility, masked beam input is expanded against the current cache.
        out['beam_coeffs'] = self._beam_coeffs_full(params.get('beam_coeffs'))

        for key in self._GAIN_PARAM_KEYS:
            out[key] = params.get(key)
        return out

    def _params_to_full_space(self, params_active, params_input_full=None):
        """Convert parameter dict from active space back to full-sky.

        Only sky_coeffs are expanded to full-sky; beam_coeffs are never masked.
        Unsolved sky pixels keep their original values from params_input_full.
        """
        if self.pixel_mask is None:
            return params_active

        out = {}

        # Expand sky_coeffs to full-sky
        if 'sky_coeffs' in params_active and params_active['sky_coeffs'] is not None:
            val_active = np.asarray(params_active['sky_coeffs'])
            if val_active.shape[0] == self._npix_full:
                out['sky_coeffs'] = jnp.array(val_active, dtype=DTYPE_R_JAX)
            else:
                nmodes = val_active.shape[1] if val_active.ndim > 1 else 1
                val_full = np.zeros((self._npix_full, nmodes), dtype=val_active.dtype)
                if params_input_full is not None and 'sky_coeffs' in params_input_full:
                    orig = params_input_full['sky_coeffs']
                    if orig is not None and orig.shape[0] == self._npix_full:
                        val_full[:] = np.asarray(orig)
                val_full[self._pixel_indices] = val_active
                out['sky_coeffs'] = jnp.array(val_full, dtype=DTYPE_R_JAX)
        else:
            out['sky_coeffs'] = params_active.get('sky_coeffs')

        # Beam coeffs are exposed as full-size parameters.
        out['beam_coeffs'] = self._beam_coeffs_full(params_active.get('beam_coeffs'))

        # Log-space channel weights (pass through as-is)
        out['log_ch_weights'] = params_active.get('log_ch_weights')

        for key in self._GAIN_PARAM_KEYS:
            out[key] = params_active.get(key)
        return out

    def _effective_weights(self):
        weights_tf = (jnp.exp(self.log_ch_weights) * self.inv_noise_var)[:, :, None]
        return (weights_tf * self.visibility_weights).astype(DTYPE_R_JAX)

    def _effective_tf_weights_np(self):
        """Return channel/noise weights without baseline visibility weights."""
        return np.asarray(
            jax.device_get(jnp.exp(self.log_ch_weights)), dtype=DTYPE_R_NPY
        ) * self._inv_noise_var_np

    def _effective_dof_weights(self):
        """Weights that count retained samples for reduced chi2."""
        return jnp.exp(self.log_ch_weights)[:, :, None] * self.visibility_weights

    def _weighted_chi2(self, resid):
        """Weighted chi2 using current channel/noise and visibility weights.

        IMPORTANT: resid must be UNweighted. If resid is already weighted (e.g., from
        _residual_variable_beam or _residual_and_loss_variable_beam), this will apply
        weights twice, resulting in incorrect chi2. Use unweighted residuals here.
        """
        w = self._effective_weights()
        return jnp.sum(w * (jnp.abs(resid) ** 2))

    def _weighted_mean_chi2(self, resid):
        w = self._effective_weights()
        den = jnp.maximum(jnp.sum(w), 1e-12)
        return self._weighted_chi2(resid) / den

    def _loss(self, params, weights):
        """Loss function with weights passed explicitly to avoid JIT constant baking."""
        sky_coeffs = self._ensure_sky_is_active(params['sky_coeffs'])
        vis_model = self._sim_fn(sky_coeffs, self.rot_matrices)
        vis_cal = apply_gains(vis_model, params['log_amp'], params['phase'], params['phi'], self.bls)
        return jnp.sum(weights * (jnp.abs(self.data - vis_cal) ** 2))

    def _loss_variable_beam(self, params, weights):
        """Loss function (variable beam) with weights passed explicitly."""
        sky_coeffs = self._ensure_sky_is_active(params['sky_coeffs'])
        vis_model = self._var_beam_sim_fn(
            sky_coeffs, params['beam_coeffs'], self.rot_matrices
        )
        vis_cal = apply_gains(vis_model, params['log_amp'], params['phase'], params['phi'], self.bls)
        return jnp.sum(weights * (jnp.abs(self.data - vis_cal) ** 2))

    def _residual_and_loss_variable_beam(self, params, weights):
        """Compute residual and loss from a single forward simulate.

        Returns (weighted_resid_for_adjoint, loss_scalar) with vis_model shared between them.
        This avoids the cost of computing vis_model twice: once for the residual (used
        in the adjoint step) and once for the loss (used in acceptance testing).

        The returned residual is already weighted by weights and is intended for the adjoint
        computation. It should NOT be passed to _weighted_chi2() as that would apply weights
        twice. The loss is computed in data space: sum(weights * |data - apply_gains(vis_model)|^2).
        """
        sky_coeffs = self._ensure_sky_is_active(params['sky_coeffs'])
        vis_model = self._var_beam_sim_fn(
            sky_coeffs, params['beam_coeffs'], self.rot_matrices
        )
        # Loss: data space
        vis_cal = apply_gains(vis_model, params['log_amp'], params['phase'], params['phi'], self.bls)
        loss = jnp.sum(weights * (jnp.abs(self.data - vis_cal) ** 2))

        # Weighted residual for adjoint: gain-calibrated model space with weights applied
        inv_log_amp = -params['log_amp']
        inv_phase = -params['phase']
        inv_phi = -params['phi']
        data_cal = apply_gains(self.data, inv_log_amp, inv_phase, inv_phi, self.bls)
        weighted_resid_for_adjoint = (data_cal - vis_model) * weights.astype(DTYPE_C_JAX)

        return weighted_resid_for_adjoint, loss

    def _residual_and_loss_beam_spec_horizon(self, params, beam_spec_h_all, weights):
        """Compute variable-beam residual/loss from precomputed beam spectra."""
        sky_coeffs = self._ensure_sky_is_active(params['sky_coeffs'])
        vis_model = self.fwd.simulate_2d_with_beam_spec_horizon(
            sky_coeffs, beam_spec_h_all
        )
        vis_cal = apply_gains(vis_model, params['log_amp'], params['phase'], params['phi'], self.bls)
        loss = jnp.sum(weights * (jnp.abs(self.data - vis_cal) ** 2))

        data_cal = apply_gains(
            self.data, -params['log_amp'], -params['phase'], -params['phi'], self.bls
        )
        weighted_resid_for_adjoint = (data_cal - vis_model) * weights.astype(DTYPE_C_JAX)
        return weighted_resid_for_adjoint, loss

    def _eval_joint_candidate(
        self,
        sky_coeffs,
        beam_coeffs,
        gain_params,
        weights,
        *,
        beam_spec_h_all=None,
        delta_beam_spec_h_all=None,
        beam_alpha=None,
    ):
        """Evaluate a joint candidate, reusing linearly parameterized beam spectra if available."""
        if (
            beam_spec_h_all is not None
            and delta_beam_spec_h_all is not None
            and beam_alpha is not None
            and self.method == '2d'
        ):
            candidate_spec_h = beam_spec_h_all + beam_alpha * delta_beam_spec_h_all
            return self._jit_residual_and_loss_beam_spec_horizon(
                {'sky_coeffs': sky_coeffs, **gain_params}, candidate_spec_h, weights
            )
        return self._jit_residual_and_loss_variable_beam(
            {'sky_coeffs': sky_coeffs, 'beam_coeffs': beam_coeffs, **gain_params},
            weights,
        )

    def calc_loss(self, params, explicit_beam: bool | None = None):
        if explicit_beam is None:
            explicit_beam = params.get('beam_coeffs') is not None
        if explicit_beam and params.get('beam_coeffs') is not None:
            params = dict(params)
            params['beam_coeffs'] = self._beam_coeffs_full(params['beam_coeffs'])
        # Fast path: return the loss already computed by fit_gains_linear when
        # called immediately after with the same (sky_coeffs, gain_params) arrays.
        # Object-identity checks are safe because JAX arrays are immutable.
        if not explicit_beam:
            cache = getattr(self, '_fit_gains_linear_cache', None)
            if cache is not None:
                sc, gp, cached_loss = cache
                if (params.get('sky_coeffs') is sc
                        and params.get('log_amp') is gp.get('log_amp')
                        and params.get('phase') is gp.get('phase')
                        and params.get('phi') is gp.get('phi')):
                    return cached_loss
        else:
            # Fast path for explicit_beam: check if we cached this loss after a step
            cache = getattr(self, '_variable_beam_eval_cache', None)
            if cache is not None:
                sc, bc, la, ph, phi, resid, cached_loss = cache
                if (params.get('sky_coeffs') is sc
                        and params.get('beam_coeffs') is bc
                        and params.get('log_amp') is la
                        and params.get('phase') is ph
                        and params.get('phi') is phi):
                    return cached_loss
        w = self._effective_weights()
        if explicit_beam:
            return float(self._jit_loss_variable_beam(params, w))
        return float(self._jit_loss(params, w))

    def calc_chi2(self, params, explicit_beam: bool | None = None):
        return self.calc_loss(params, explicit_beam=explicit_beam)

    def estimate_num_params(self, params=None):
        if params is None:
            return 0
        npar = 0
        if 'sky_coeffs' in params and params['sky_coeffs'] is not None:
            npar += int(np.prod(np.shape(params['sky_coeffs'])))
        if 'beam_coeffs' in params and params['beam_coeffs'] is not None:
            npar += int(np.prod(np.shape(params['beam_coeffs'])))
        for key in ('log_amp', 'phase', 'phi'):
            if key in params and params[key] is not None:
                npar += int(np.prod(np.shape(params[key])))
        return npar


    def set_channel_weights(self, log_ch_weights=None):
        """Set per-time/per-frequency log-space soft reliability weights.

        Parameters
        ----------
        log_ch_weights : array_like or None
            Shape ``(ntime, nfreq)`` or ``(nfreq,)``. Log-space weights where
            0 = weight 1.0 (no downweighting), -inf = weight 0. Values are clipped
            to (-inf, 0]. ``None`` restores zero log-weights (unit weights).
        """
        if log_ch_weights is None:
            arr = jnp.zeros(self.data.shape[:2], dtype=DTYPE_R_JAX)
        else:
            arr = jnp.array(log_ch_weights, dtype=DTYPE_R_JAX)
            if arr.ndim == 1:
                arr = jnp.broadcast_to(arr[None, :], self.data.shape[:2])
            elif arr.shape != self.data.shape[:2]:
                raise ValueError(
                    f"log_ch_weights must have shape {(self.ntime, self.nfreq)} "
                    f"or {(self.nfreq,)}, got {arr.shape}"
                )
        self.log_ch_weights = jnp.clip(arr, -jnp.inf, 0.0).astype(DTYPE_R_JAX)
        self._clear_loss_caches()

    def set_visibility_weights(self, visibility_weights=None):
        """Set per-visibility objective weights.

        Parameters
        ----------
        visibility_weights : array_like or None
            Non-negative weights broadcastable as ``(nbls,)``,
            ``(nfreq, nbls)``, or ``(ntime, nfreq, nbls)``. ``None`` restores
            unit weights. These weights multiply channel weights and inverse
            noise variance in losses, gain solves, and adjoint residuals.
        """
        target_shape = (self.ntime, self.nfreq, self.nbls)
        if visibility_weights is None:
            arr_np = np.ones(target_shape, dtype=DTYPE_R_NPY)
        else:
            arr_np = np.asarray(visibility_weights, dtype=DTYPE_R_NPY)
            if arr_np.shape == (self.nbls,):
                arr_np = np.broadcast_to(arr_np[None, None, :], target_shape)
            elif arr_np.shape == (self.nfreq, self.nbls):
                arr_np = np.broadcast_to(arr_np[None, :, :], target_shape)
            elif arr_np.shape == (self.ntime, self.nfreq, self.nbls):
                pass
            else:
                raise ValueError(
                    "visibility_weights must have shape "
                    f"{(self.nbls,)}, {(self.nfreq, self.nbls)}, or "
                    f"{target_shape}; got {arr_np.shape}"
                )
            arr_np = np.array(arr_np, dtype=DTYPE_R_NPY, copy=True)
        arr_np = np.clip(arr_np, 0.0, np.inf).astype(DTYPE_R_NPY)
        self._visibility_weights_np = arr_np
        self.visibility_weights = jnp.array(arr_np, dtype=DTYPE_R_JAX)
        self._visibility_weight_metadata = None
        self._visibility_weight_generation += 1
        self._clear_loss_caches()
        return self

    def _baseline_resolution_taper_metadata(
        self,
        weights,
        sky_nside: int,
        ell_factor: float,
        transition: float,
    ):
        weights = np.asarray(weights, dtype=DTYPE_R_NPY)
        bl_len = np.linalg.norm(np.asarray(self.bls, dtype=DTYPE_R_NPY), axis=1)
        freqs = np.asarray(self.freqs, dtype=DTYPE_R_NPY)
        ell = 2.0 * np.pi * freqs[:, None] * bl_len[None, :] / C
        ell_factor = float(ell_factor)
        required_nside = float(np.max(ell) / ell_factor) if ell.size else 0.0
        if required_nside <= 0.0:
            nside_excess_factor = np.inf
        else:
            nside_excess_factor = float(sky_nside) / required_nside
        return {
            "kind": "baseline_resolution_taper",
            "sky_nside": int(sky_nside),
            "ell_factor": ell_factor,
            "transition": float(transition),
            "required_nside": required_nside,
            "nside_excess_factor": nside_excess_factor,
            "frac_downweighted": float(np.mean(weights < 1.0 - 1e-6)),
            "frac_zero": float(np.mean(weights <= 1e-6)),
            "min_weight": float(np.min(weights)) if weights.size else 1.0,
            "mean_weight": float(np.mean(weights)) if weights.size else 1.0,
            "nfreq": int(self.nfreq),
            "nbls": int(self.nbls),
        }

    def baseline_resolution_taper_summary(self):
        """Return diagnostics for the active baseline-resolution taper, if any."""
        if (
            self._visibility_weight_metadata is None
            or self._visibility_weight_metadata.get("kind") != "baseline_resolution_taper"
        ):
            return None
        return dict(self._visibility_weight_metadata)

    def _format_resolution_taper_summary(self):
        summary = self.baseline_resolution_taper_summary()
        if summary is None:
            return None
        down = summary["frac_downweighted"]
        zero = summary["frac_zero"]
        if down > 0.0:
            return (
                "  [resolution taper]: "
                f"{100.0 * down:.1f}% baseline-freq cells downweighted "
                f"({100.0 * zero:.1f}% zero); "
                f"mean_w={summary['mean_weight']:.3f}, min_w={summary['min_weight']:.3f}; "
                f"sky_nside={summary['sky_nside']} "
                f"(required~{summary['required_nside']:.1f})"
            )
        factor = summary["nside_excess_factor"]
        factor_s = "inf" if not np.isfinite(factor) else f"{factor:.2f}x"
        return (
            "  [resolution taper]: no baseline-freq cells downweighted; "
            f"sky_nside={summary['sky_nside']} is {factor_s} "
            f"the array max-resolution requirement "
            f"(required~{summary['required_nside']:.1f})"
        )

    def _maybe_report_resolution_taper(self, state, verbose: bool):
        if not verbose:
            return
        generation = state.settings.get("_resolution_taper_report_generation")
        if generation == self._visibility_weight_generation:
            return
        line = self._format_resolution_taper_summary()
        if line is not None:
            print(line)
        state.settings["_resolution_taper_report_generation"] = self._visibility_weight_generation

    def baseline_resolution_taper(
        self,
        sky_nside: int | None = None,
        *,
        ell_factor: float = 2.0,
        transition: float = 0.2,
    ):
        """Return an NSIDE-dependent baseline support taper.

        The cutoff is based on ``ell_max = ell_factor * sky_nside`` and
        ``ell ~= 2*pi*u`` where ``u = baseline_length / wavelength``. The
        returned array has shape ``(nfreq, nbls)`` and is intended for
        :meth:`set_visibility_weights`.
        """
        if sky_nside is None:
            sky_nside = int(self.fwd.sky_model.nside)
        ell_max = float(ell_factor) * float(sky_nside)
        if ell_max <= 0:
            raise ValueError("ell_factor * sky_nside must be positive")
        transition = float(transition)
        if not (0.0 <= transition < 1.0):
            raise ValueError("transition must be in [0, 1)")

        bl_len = np.linalg.norm(np.asarray(self.bls, dtype=DTYPE_R_NPY), axis=1)
        freqs = np.asarray(self.freqs, dtype=DTYPE_R_NPY)
        u = freqs[:, None] * bl_len[None, :] / C
        u_max = ell_max / (2.0 * np.pi)

        if transition == 0.0:
            weights = (u <= u_max).astype(DTYPE_R_NPY)
        else:
            u0 = (1.0 - transition) * u_max
            x = np.clip((u - u0) / max(u_max - u0, 1e-30), 0.0, 1.0)
            weights = 0.5 * (1.0 + np.cos(np.pi * x))
            weights = np.where(u <= u0, 1.0, weights)
            weights = np.where(u >= u_max, 0.0, weights)
        return weights.astype(DTYPE_R_NPY)

    def set_baseline_resolution_taper(
        self,
        sky_nside: int | None = None,
        *,
        ell_factor: float = 2.0,
        transition: float = 0.2,
    ):
        """Apply an NSIDE-dependent visibility taper for baseline support."""
        if sky_nside is None:
            sky_nside = int(self.fwd.sky_model.nside)
        weights = self.baseline_resolution_taper(
            sky_nside, ell_factor=ell_factor, transition=transition
        )
        self.set_visibility_weights(weights)
        self._visibility_weight_metadata = self._baseline_resolution_taper_metadata(
            weights,
            sky_nside=int(sky_nside),
            ell_factor=ell_factor,
            transition=transition,
        )
        return self

    def set_inv_noise_var(self, inv_noise_var=None):
        """Set per-time/per-frequency inverse noise variance."""
        if inv_noise_var is None:
            arr = jnp.ones(self.data.shape[:2], dtype=DTYPE_R_JAX)
        else:
            arr = jnp.array(inv_noise_var, dtype=DTYPE_R_JAX)
            if arr.ndim == 1:
                arr = jnp.broadcast_to(arr[None, :], self.data.shape[:2])
            elif arr.shape != self.data.shape[:2]:
                raise ValueError(
                    f"inv_noise_var must have shape {(self.ntime, self.nfreq)} "
                    f"or {(self.nfreq,)}, got {arr.shape}"
                )
        self.inv_noise_var = jnp.clip(arr, 0.0, jnp.inf).astype(DTYPE_R_JAX)
        self._inv_noise_var_np = np.asarray(
            jax.device_get(self.inv_noise_var), dtype=DTYPE_R_NPY
        )
        self._clear_loss_caches()

    def set_noise_sigma(self, noise_sigma=None):
        """Set per-time/per-frequency noise sigma.

        Parameters
        ----------
        noise_sigma : array_like or None
            Shape ``(ntime, nfreq)`` or ``(nfreq,)``. ``None`` restores unit
            variance.
        """
        if noise_sigma is None:
            self.set_inv_noise_var(None)
            return
        arr = jnp.array(noise_sigma, dtype=DTYPE_R_JAX)
        if arr.ndim == 1:
            arr = jnp.broadcast_to(arr[None, :], self.data.shape[:2])
        elif arr.shape != self.data.shape[:2]:
            raise ValueError(
                f"noise_sigma must have shape {(self.ntime, self.nfreq)} "
                f"or {(self.nfreq,)}, got {arr.shape}"
            )
        arr = jnp.clip(arr, 1e-20, jnp.inf)
        self.inv_noise_var = (1.0 / (arr ** 2)).astype(DTYPE_R_JAX)
        self._inv_noise_var_np = np.asarray(
            jax.device_get(self.inv_noise_var), dtype=DTYPE_R_NPY
        )
        self._clear_loss_caches()

    def calc_reduced_chi2(self, params, explicit_beam: bool | None = None, subtract_params=0):
        """Approximate reduced chi-squared under the current weights/noise model.

        The denominator is the effective number of data points (sum of channel
        weights times number of baselines), optionally minus the number of free
        parameters.  The default ``subtract_params=0`` gives chi2 per data
        point, which equals 1 when the noise model is correct.  Pass
        ``subtract_params='auto'`` to subtract the full parameter count, or an
        integer to subtract a specific number.

        Note: uses ``self._effective_weights()``, which folds in
        ``log_ch_weights``. The numerator contains ``w·|r|²`` for soft-flagged
        channels — and ``w·|r|²`` does NOT shrink to zero as ``w → 0`` because
        the optimizer is free to let ``|r|`` grow at heavily-downweighted
        channels (one unit of χ² gain on clean channels is "paid for" with
        ``1/w`` units of χ² loss on the flagged one). For an RFI-robust
        diagnostic that excludes flagged channels outright, use
        :meth:`calc_reduced_chi2_excluding_chans`.
        """
        chi2 = self.calc_chi2(params, explicit_beam=explicit_beam)
        if subtract_params == 'auto':
            npar = self.estimate_num_params(params)
        else:
            npar = int(subtract_params)
        dof = max(float(jnp.sum(self._effective_dof_weights())) - npar, 1.0)
        return float(chi2 / dof)

    def calc_reduced_chi2_excluding_chans(
        self, params, exclude_chans=None, explicit_beam: bool | None = None,
        use_visibility_weights: bool = False,
    ):
        """Reduced chi² over (non-excluded) channels using only the radiometric
        ``inv_noise_var`` — log_ch_weights are ignored. Matches the convention
        of a notebook helper like ``chi² = sum |r|²/σ² / N_kept_vis`` with the
        named channels removed entirely.

        With ``use_visibility_weights=True`` the current per-visibility
        weights are applied to both the chi² and the DOF count.  Use this
        whenever the fit support is restricted (flags, FR0 cuts, the
        baseline-resolution taper): otherwise the statistic is dominated by
        cells the fit was deliberately told to ignore — e.g. under the
        nside resolution taper, the unweighted version judges the model on
        long baselines it cannot represent.

        Use this in lieu of :meth:`calc_reduced_chi2` whenever the optimizer
        has been allowed to push residuals up at soft-flagged channels — the
        excluded channels contribute nothing here, so the value reflects true
        model quality on the clean spectrum.

        Parameters
        ----------
        params : dict
        exclude_chans : iterable of int, optional
            Channel indices to drop. ``None`` = use all channels.
        explicit_beam : bool, optional
            Whether to use the variable-beam path. Auto-detected from
            ``params['beam_coeffs']`` if not given.

        Returns
        -------
        float
        """
        if explicit_beam is None:
            explicit_beam = params.get('beam_coeffs') is not None

        sky_active = self._ensure_sky_is_active(params['sky_coeffs'])
        if explicit_beam and params.get('beam_coeffs') is not None:
            beam_full = self._beam_coeffs_full(params['beam_coeffs'])
            vis_model = self._jit_simulate_variable_beam(
                sky_active, beam_full, self.rot_matrices
            )
        else:
            vis_model = self._jit_simulate(sky_active, self.rot_matrices)
        vis_cal = apply_gains(
            vis_model, params['log_amp'], params['phase'], params['phi'], self.bls
        )
        resid_sq = jnp.abs(self.data - vis_cal) ** 2     # (T, F, B)

        if exclude_chans is not None and np.asarray(exclude_chans).size > 0:
            keep_f = np.ones(self.nfreq, dtype=DTYPE_R_NPY)
            for c in exclude_chans:
                keep_f[int(c)] = 0.0
            n_kept_chans = float(np.sum(keep_f))
            keep_jax = jnp.asarray(keep_f, dtype=DTYPE_R_JAX)
        else:
            n_kept_chans = float(self.nfreq)
            keep_jax = jnp.ones(self.nfreq, dtype=DTYPE_R_JAX)

        weights_tf = self.inv_noise_var * keep_jax[None, :]   # (T, F)
        if use_visibility_weights:
            w_vis = self.visibility_weights                    # (T, F, B)
            chi2 = float(jnp.sum(resid_sq * weights_tf[:, :, None] * w_vis))
            n_vis_kept = float(jnp.sum(keep_jax[None, :, None] * w_vis))
        else:
            chi2 = float(jnp.sum(resid_sq * weights_tf[:, :, None]))
            n_vis_kept = n_kept_chans * float(self.ntime) * float(resid_sq.shape[2])
        return chi2 / max(n_vis_kept, 1.0)


    def init_params(self):
        npix_sky = self._npix_full
        nmodes_sky = self.A_sky.shape[1]
        return {
            'sky_coeffs':  jnp.zeros((npix_sky, nmodes_sky), dtype=DTYPE_R_JAX),
            'beam_coeffs': jnp.array(self.fwd._beam_coeffs_full),
            'log_ch_weights': jnp.zeros((self.ntime, self.nfreq), dtype=DTYPE_R_JAX),
            **init_gain_params(self.ntime, self.nfreq),
        }

    def init_sky_from_flux(self, flux):
        return jnp.array(basis_project(np.asarray(flux), self.A_sky), dtype=DTYPE_R_JAX)

    def simulate(self, params):
        """Return gain-calibrated model visibilities for the given parameters.

        Parameters
        ----------
        params : dict
            Must include ``sky_coeffs``, ``log_amp``, ``phase``, ``phi``.
            If ``beam_coeffs`` is present, ``simulate_variable_beam`` is used;
            otherwise the precomputed beam cache is used.
            sky_coeffs can be full-sky or masked format.

        Returns
        -------
        vis : jnp.ndarray, shape (ntime, nfreq, nbls), complex64
        """
        sky_coeffs = self._ensure_sky_is_active(params['sky_coeffs'])
        if 'beam_coeffs' in params:
            beam_coeffs = self._beam_coeffs_full(params['beam_coeffs'])
            vis_model = self._jit_simulate_variable_beam(
                sky_coeffs, beam_coeffs, self.rot_matrices
            )
        else:
            vis_model = self._sim_fn(sky_coeffs, self.rot_matrices)
        return apply_gains(
            vis_model, params['log_amp'], params['phase'], params['phi'], self.bls
        )

    def _invert_gains(self, gain_params):
        """Return gain parameters with negated log_amp, phase, and phi."""
        return {k: -gain_params[k] for k in self._GAIN_PARAM_KEYS}

    def calibrated_residual(self, params):
        inv = self._invert_gains(params)
        data_cal = apply_gains(self.data, inv['log_amp'], inv['phase'], inv['phi'], self.bls)
        sky_coeffs = self._ensure_sky_is_active(params['sky_coeffs'])
        vis_model = self._sim_fn(sky_coeffs, self.rot_matrices)
        resid = data_cal - vis_model
        return resid * self._effective_weights().astype(DTYPE_C_JAX)

    def calibrated_residual_variable_beam(self, params):
        inv = self._invert_gains(params)
        data_cal = apply_gains(self.data, inv['log_amp'], inv['phase'], inv['phi'], self.bls)
        sky_coeffs = self._ensure_sky_is_active(params['sky_coeffs'])
        vis_model = self._jit_simulate_variable_beam(
            sky_coeffs, params['beam_coeffs'], self.rot_matrices
        )
        resid = data_cal - vis_model
        return resid * self._effective_weights().astype(DTYPE_C_JAX)

    def calibrated_residual_variable_beam_unweighted(self, params):
        """Gain-calibrated residual without channel_weights or inv_noise_var.

        Returns raw residual (data_cal - vis_model). Intended for RFI weight fitting
        and diagnostics, NOT for adjoint updates. Lets fit_channel_weights_local_chi2_exponential()
        apply inv_noise_var once, as intended, avoiding double-counting of the noise
        model and current soft weights.
        """
        inv = self._invert_gains(params)
        data_cal = apply_gains(self.data, inv['log_amp'], inv['phase'], inv['phi'], self.bls)
        sky_coeffs = self._ensure_sky_is_active(params['sky_coeffs'])
        vis_model = self._jit_simulate_variable_beam(
            sky_coeffs, params['beam_coeffs'], self.rot_matrices
        )
        return data_cal - vis_model

    def _rfi_residual_and_observed_power_variable_beam(self, params):
        """Return RFI residual and observed-domain loss power from one simulation.

        The RFI detector uses the gain-calibrated residual, while the optimizer
        loss is measured before gain inversion as ``data - gain(model)``.
        Returning both avoids a second variable-beam forward model after an RFI
        weight update.
        """
        sky_coeffs = self._ensure_sky_is_active(params['sky_coeffs'])
        beam_coeffs = self._beam_coeffs_full(params['beam_coeffs'])
        vis_model = self._var_beam_sim_fn(
            sky_coeffs, beam_coeffs, self.rot_matrices
        )
        vis_cal = apply_gains(
            vis_model, params['log_amp'], params['phase'], params['phi'], self.bls
        )
        data_cal = apply_gains(
            self.data, -params['log_amp'], -params['phase'], -params['phi'], self.bls
        )
        rfi_resid = data_cal - vis_model
        observed_power = jnp.abs(self.data - vis_cal) ** 2
        return rfi_resid, observed_power

    def _residual_variable_beam(self, params, weights):
        """Weighted residual function (variable beam) for adjoint computation.

        Returns weighted residual: (data_cal - vis_model) * weights. This is intended
        for adjoint updates and should NOT be passed to _weighted_chi2() as that would
        apply weights twice. Inverts gains, applies them to data, and simulates
        visibilities inside the jitted function to minimize Python-level overhead.
        """
        sky_coeffs = self._ensure_sky_is_active(params['sky_coeffs'])
        inv_log_amp = -params['log_amp']
        inv_phase = -params['phase']
        inv_phi = -params['phi']

        data_cal = apply_gains(self.data, inv_log_amp, inv_phase, inv_phi, self.bls)
        vis_model = self._var_beam_sim_fn(
            sky_coeffs, params['beam_coeffs'], self.rot_matrices
        )
        return (data_cal - vis_model) * weights.astype(DTYPE_C_JAX)

    # ------------------------------------------------------------------
    # Pixel-cut helpers
    # ------------------------------------------------------------------

    def apply_sky_mask(self, mask):
        """Apply an arbitrary pixel mask controlling which pixels are solved.

        Pixels where mask is True will be simulated and solved for.
        Pixels where mask is False are left at their original values.

        Applying a new mask supersedes any previously-applied mask, allowing
        you to iterate on different masks without recreating the Calibrator.

        Parameters
        ----------
        mask : array_like, shape (npix_full,)
            Boolean mask of pixels to keep.
        """
        mask = np.asarray(mask, dtype=bool)
        if mask.shape[0] != self._npix_full:
            raise ValueError(
                f"mask size {mask.shape[0]} != full sky npix_full {self._npix_full}"
            )

        self.pixel_mask = mask.copy()
        self._active_size = int(mask.sum())
        self._pixel_indices = np.where(mask)[0].astype(np.int32)
        self.fwd.apply_sky_mask(mask)
        self.fwd.precompute_time_geometry(self.rot_matrices)
        self._recompile_jit()

        n_keep = int(mask.sum())
        n_drop = int((~mask).sum())
        print(f'  Pixel mask: {n_keep} pixels retained, {n_drop} removed.')


    def build_sky_mask_altitude(self, min_altitude_deg=0.0):
        """Build mask for sky pixels above minimum altitude.

        Computes the maximum altitude reached by each sky pixel across all times,
        and returns a mask of pixels that reach the specified minimum altitude.

        Parameters
        ----------
        min_altitude_deg : float, optional
            Minimum altitude in degrees. Default 0 (horizon).
            Use 0 to remove permanently below-horizon pixels.

        Returns
        -------
        np.ndarray, dtype bool, shape (npix_full,)
            Boolean mask where True indicates pixels above the altitude threshold.
        """
        return self.fwd.build_sky_mask_altitude(self.rot_matrices, min_altitude_deg)

    def build_beam_mask_altitude(self, min_altitude_deg=0.0):
        """Build mask for beam pixels above minimum altitude.

        The beam is fixed in the topocentric frame. Returns pixels with
        altitude >= min_altitude_deg.

        Parameters
        ----------
        min_altitude_deg : float, optional
            Minimum altitude in degrees. Default 0 (horizon).
            Use 0 to remove permanently below-horizon pixels.

        Returns
        -------
        np.ndarray, dtype bool, shape (npix_beam_full,)
            Boolean mask where True indicates pixels above altitude threshold.
        """
        return self.fwd.build_beam_mask_altitude(self.rot_matrices, min_altitude_deg)

    def build_sky_mask_from_beam_pixels(self, beam_pixel_mask):
        """Build mask for sky pixels illuminated by selected beam pixels.

        Given a mask of beam pixels, returns a mask of sky pixels whose
        HEALPix interpolation neighborhood touches at least one of the
        selected beam pixels. This is the reverse operation of selecting
        beam pixels that touch a given set of sky pixels.

        Parameters
        ----------
        beam_pixel_mask : array_like, shape (npix_beam_full,), dtype bool
            Boolean mask of beam pixels to consider. Sky pixels are selected if
            their interpolation stencil touches any beam pixel where mask is True.

        Returns
        -------
        sky_mask : np.ndarray, shape (npix_full,), dtype bool
            True for sky pixels whose interpolation touches selected beam pixels.

        Example
        -------
        Select beam pixels at high altitude, then find which sky pixels they illuminate:

            beam_mask = cal.build_beam_mask_altitude(max_zenith_angle_deg=45.0)
            sky_mask = cal.build_sky_mask_from_beam_pixels(beam_mask)
            cal.apply_sky_mask(sky_mask)
        """
        return self.fwd.build_sky_mask_from_beam_pixels(beam_pixel_mask)

    def build_beam_mask_from_sky_pixels(self, sky_pixel_mask):
        """Build mask for beam pixels illuminated by selected sky pixels.

        Given a mask of sky pixels, returns a mask of beam pixels that are
        touched by at least one of the selected sky pixels' HEALPix interpolation
        neighborhoods. This is the reverse operation of selecting sky pixels
        illuminated by a given set of beam pixels.

        Parameters
        ----------
        sky_pixel_mask : array_like, dtype bool
            Boolean mask of sky pixels to consider. The shape depends on whether
            a sky mask has been applied:
            - If no sky mask applied: shape (npix_full,)
            - If sky mask applied: shape (npix_masked,)
            Beam pixels are selected if they appear in the interpolation
            neighborhood of any sky pixel where mask is True.

        Returns
        -------
        beam_mask : np.ndarray, shape (npix_beam_full,), dtype bool
            True for beam pixels that touch selected sky pixels' neighborhoods.

        Example
        -------
        Select high-altitude sky pixels, then find which beam pixels illuminate them:

            sky_mask = cal.build_sky_mask_altitude(min_altitude_deg=30.0)
            beam_mask = cal.build_beam_mask_from_sky_pixels(sky_mask)
            cal.apply_beam_mask(beam_mask)
        """
        return self.fwd.build_beam_mask_from_sky_pixels(sky_pixel_mask)

    def cache_static_sky_coeffs(self, sky_coeffs):
        """Cache visibility contribution of unmasked (static) sky pixels.

        Uses the currently applied pixel_mask to identify static pixels
        (those where mask is False). Simulates their contribution and caches it
        for efficient subtraction during fitting via the subtract_static_sky flag.

        Parameters
        ----------
        sky_coeffs : array, shape (npix_full, nmodes_sky)
            Full-sky coefficients. Pixels where pixel_mask is False are treated
            as static and their visibilities are cached.

        Raises
        ------
        ValueError
            If no pixel mask has been applied.
        """
        if self.pixel_mask is None:
            raise ValueError("No pixel mask applied. Cannot cache static sky.")

        sky_coeffs = np.asarray(sky_coeffs, dtype=DTYPE_R_NPY)
        if sky_coeffs.shape[0] != self._npix_full:
            raise ValueError(
                f"sky_coeffs shape {sky_coeffs.shape[0]} != npix_full {self._npix_full}"
            )

        static_mask_full = ~self.pixel_mask
        if not np.any(static_mask_full):
            self._cached_static_vis = jnp.zeros_like(self.data)
            self._static_sky_cached = True
            return

        solve_mask = self.pixel_mask.copy()
        static_sky = sky_coeffs[static_mask_full]

        # Temporarily point the forward model at the static pixels so their
        # visibility contribution can be simulated with the same operator.
        self.fwd.apply_sky_mask(static_mask_full)
        self.fwd.precompute_time_geometry(self.rot_matrices)
        try:
            self._cached_static_vis = self._sim_fn(
                jnp.array(static_sky, dtype=DTYPE_R_JAX), self.rot_matrices
            )
        finally:
            self.fwd.apply_sky_mask(solve_mask)
            self.fwd.precompute_time_geometry(self.rot_matrices)
            self._recompile_jit()
        self._static_sky_cached = True

    def expand_sky_to_full(self, sky_coeffs_masked):
        """Expand masked sky coefficients back onto the full sky grid."""
        if self._pixel_indices is None:
            raise RuntimeError('No pixel mask has been applied.')
        sky = np.asarray(sky_coeffs_masked, dtype=DTYPE_R_NPY)
        full = np.zeros((self._npix_full, sky.shape[1]), dtype=DTYPE_R_NPY)
        full[self._pixel_indices] = sky
        return full

    def apply_beam_mask(self, mask):
        """Apply an arbitrary beam pixel mask controlling which pixels are updated.

        Beam pixels where mask is True will be updated during dirty beam steps.
        Beam pixels where mask is False are left at their original values.

        Note: Beam masks are permanent and cannot be removed; create a new Calibrator
        if you need to work with different masks.

        Parameters
        ----------
        mask : array_like, shape (npix_beam_full,)
            Boolean mask of beam pixels to update.
        """
        mask = np.asarray(mask, dtype=bool)
        npix_beam_full = len(mask)
        if npix_beam_full != healpy.nside2npix(self.beam_model.nside):
            raise ValueError(
                f"mask size {npix_beam_full} != beam npix_full {healpy.nside2npix(self.beam_model.nside)}"
            )

        self.beam_mask = mask.copy()
        self.fwd.apply_beam_mask(mask)
        self.fwd.precompute_time_geometry(self.rot_matrices)
        self._recompile_jit()

        n_keep = int(mask.sum())
        n_drop = int((~mask).sum())
        print(f'  Beam mask: {n_keep} pixels retained, {n_drop} removed.')

    def fit_gains_linear(self, sky_coeffs, subtract_static_sky=False):
        """Solve for gains with sky held fixed.

        Parameters
        ----------
        sky_coeffs : array, shape (npix,) or (npix, nmodes)
            Sky coefficients. Can be full-sky or active (masked) pixels.
        subtract_static_sky : bool, optional
            If True, subtract cached static sky contribution from data before fitting.
            Requires cache_static_sky_coeffs() to be called first.

        Returns
        -------
        gain_params : dict
            Gain parameters (per time/frequency, same for full/masked).
        loss : float
            Chi-squared loss.
        """
        if subtract_static_sky:
            if not self._static_sky_cached:
                raise RuntimeError("Static sky not cached. Call cache_static_sky_coeffs() first.")
            data_for_fit = self.data - self._cached_static_vis
        else:
            data_for_fit = self.data

        sky_active = self._ensure_sky_is_active(sky_coeffs)
        vis_model = self._jit_simulate(sky_active, self.rot_matrices)

        weights = self._effective_weights()
        den = weights * jnp.abs(vis_model) ** 2
        g_opt = (weights * data_for_fit * jnp.conj(vis_model)) / (den + 1e-30)
        # Zero-weight samples give g_opt = 0 → log(0) = -inf → 0·(-inf) = NaN
        # in the den-weighted sums.  Replace with 1 (log = 0); den = 0 there,
        # so the substitute contributes nothing.  (Same guard as
        # _gain_solve_and_loss_from_vis.)
        g_opt = jnp.where(jnp.abs(g_opt) > 1e-30, g_opt, 1.0 + 0.0j)
        log_g = jnp.log(g_opt + 0j)

        w_sum = den.sum(axis=2) + 1e-30
        log_amp = (den * jnp.real(log_g)).sum(axis=2) / w_sum

        X = jnp.column_stack([
            jnp.ones(self.nbls, dtype=DTYPE_R_JAX),
            self.bls[:, 0].astype(DTYPE_R_JAX),
            self.bls[:, 1].astype(DTYPE_R_JAX),
        ])

        Xy = jnp.einsum('bk,tfb->tfk', X, den * jnp.imag(log_g))
        XTX = jnp.einsum('bk,tfb,bl->tfkl', X, den, X)
        XTX = XTX + 1e-10 * jnp.eye(3, dtype=DTYPE_R_JAX)

        theta = jnp.linalg.solve(XTX, Xy[..., None])[..., 0]
        log_amp, theta = self._refine_gains(
            vis_model, data_for_fit, weights, log_amp, theta, X)

        gain_params = {
            'log_amp': log_amp.astype(DTYPE_R_JAX),
            'phase':   theta[:, :, 0].astype(DTYPE_R_JAX),
            'phi':     theta[:, :, 1:].transpose(0, 2, 1).astype(DTYPE_R_JAX),
        }
        # Temporarily adjust data for loss computation if subtracting static sky
        if subtract_static_sky:
            orig_data = self.data
            self.data = data_for_fit
            try:
                loss = float(self._jit_loss({'sky_coeffs': sky_active, **gain_params}, self._effective_weights()))
            finally:
                self.data = orig_data
        else:
            loss = float(self._jit_loss({'sky_coeffs': sky_active, **gain_params}, self._effective_weights()))
        self._fit_gains_linear_cache = (sky_active, gain_params, loss)
        return gain_params, loss

    def fit_gains_linear_variable_beam(self, sky_coeffs, beam_coeffs, subtract_static_sky=False):
        """Solve for gains with sky and beam held fixed (variable beam version).

        Used in joint sky+beam fitting to ensure gain solve uses the current beam,
        not the cached fixed beam.

        Parameters
        ----------
        sky_coeffs : array, shape (npix,) or (npix, nmodes)
            Sky coefficients. Can be full-sky or active (masked) pixels.
        beam_coeffs : array, shape (npix_beam, nmodes_beam)
            Beam coefficients to use (current joint state, not cached).
        subtract_static_sky : bool, optional
            If True, subtract cached static sky contribution from data before fitting.
            Requires cache_static_sky_coeffs() to be called first.

        Returns
        -------
        gain_params : dict
            Gain parameters (per time/frequency, same for full/masked).
        loss : float
            Chi-squared loss computed with the variable beam model.
        """
        if subtract_static_sky:
            if not self._static_sky_cached:
                raise RuntimeError("Static sky not cached. Call cache_static_sky_coeffs() first.")
            data_for_fit = self.data - self._cached_static_vis
        else:
            data_for_fit = self.data

        sky_active = self._ensure_sky_is_active(sky_coeffs)
        beam_coeffs = self._beam_coeffs_full(beam_coeffs)
        vis_model = self._jit_simulate_variable_beam(sky_active, beam_coeffs, self.rot_matrices)

        # Solve for gains and compute loss directly from vis_model (avoids redundant simulation)
        weights = self._effective_weights()
        gain_params, loss = self._jit_gain_solve_and_loss(vis_model, data_for_fit, weights)
        loss = float(loss)
        self._fit_gains_linear_variable_beam_cache = (sky_active, beam_coeffs, gain_params, loss)
        return gain_params, loss


    def _gain_solve_and_loss_from_vis(self, vis_model, data_for_fit, weights):
        """Solve for gains from pre-computed vis_model and compute loss directly.

        Avoids the redundant second simulation in the gain-fitting loop.

        Parameters
        ----------
        vis_model : jnp.ndarray, shape (ntime, nfreq, nbls), complex
            Pre-computed model visibilities.
        data_for_fit : jnp.ndarray, shape (ntime, nfreq, nbls), complex
            Data to fit against (possibly with static sky subtracted).
        weights : jnp.ndarray, shape (ntime, nfreq, nbls)
            Effective weights for each visibility.

        Returns
        -------
        gain_params : dict
            Gain parameters (log_amp, phase, phi).
        loss : float
            Loss computed directly from vis_model without recomputation.
        """
        amp2 = jnp.abs(vis_model) ** 2
        safe = amp2 > 1e-30

        # Compute gain ratio independent of weights to avoid 0*log(0) = NaN
        g_opt = jnp.where(
            safe,
            data_for_fit * jnp.conj(vis_model) / jnp.maximum(amp2, 1e-30),
            1.0 + 0.0j,
        )

        # Avoid log(0) from exactly zero data/model ratio
        g_opt = jnp.where(jnp.abs(g_opt) > 1e-30, g_opt, 1.0 + 0.0j)
        log_g = jnp.log(g_opt)

        # Apply weights only to reductions, not to the gain ratio itself
        den = weights * amp2

        w_sum = den.sum(axis=2) + 1e-30
        log_amp = (den * jnp.real(log_g)).sum(axis=2) / w_sum

        X = jnp.column_stack([
            jnp.ones(self.nbls, dtype=DTYPE_R_JAX),
            self.bls[:, 0].astype(DTYPE_R_JAX),
            self.bls[:, 1].astype(DTYPE_R_JAX),
        ])

        Xy = jnp.einsum('bk,tfb->tfk', X, den * jnp.imag(log_g))
        XTX = jnp.einsum('bk,tfb,bl->tfkl', X, den, X)
        XTX = XTX + 1e-10 * jnp.eye(3, dtype=DTYPE_R_JAX)

        theta = jnp.linalg.solve(XTX, Xy[..., None])[..., 0]
        log_amp, theta = self._refine_gains(
            vis_model, data_for_fit, weights, log_amp, theta, X)

        gain_params = {
            'log_amp': log_amp.astype(DTYPE_R_JAX),
            'phase':   theta[:, :, 0].astype(DTYPE_R_JAX),
            'phi':     theta[:, :, 1:].transpose(0, 2, 1).astype(DTYPE_R_JAX),
        }

        # Compute loss directly from vis_model without recomputation
        vis_cal = apply_gains(
            vis_model,
            gain_params['log_amp'],
            gain_params['phase'],
            gain_params['phi'],
            self.bls,
        )
        loss = jnp.sum(weights * jnp.abs(data_for_fit - vis_cal) ** 2)
        return gain_params, loss

    def _refine_gains(self, vis_model, data, weights, log_amp, theta, X):
        """Exact Gauss-Newton refinement of the per-(t, f) gain parameters.

        The log-ratio estimate (weighted mean of log(data/model) over
        baselines) is not the least-squares optimum when the model is
        imperfect: it weights log-errors, not visibility errors, and wraps
        phases beyond π. With m = g V and r = d - m, the Gauss-Newton normal
        equations decouple amplitude from phase,

            δ log_amp = Σ w Re(m* r) / Σ w |m|²
            δ θ = (Xᵀ D X)⁻¹ Xᵀ (w Im(m* r)),   D = w |m|²,  θ = (phase, φ_E, φ_N)

        Each (t, f) keeps a step only if it lowers that channel's loss, and
        halves its step length after a rejection.
        Runs ``self.gain_refine_iters`` times (0 = log-ratio estimate only).
        """
        n_iter = int(getattr(self, 'gain_refine_iters', 0))
        if n_iter <= 0:
            return log_amp, theta

        def model_of(la, th):
            phs = jnp.einsum('tfk,bk->tfb', th, X)
            return vis_model * jnp.exp(la[..., None] + 1j * phs)

        def local_loss(m):
            return jnp.sum(weights * jnp.abs(data - m) ** 2, axis=2)

        m = model_of(log_amp, theta)
        cur = local_loss(m)
        alpha = jnp.ones_like(log_amp)          # per-(t, f) step length
        for _ in range(n_iter):
            r = data - m
            p = weights * jnp.abs(m) ** 2
            mr = jnp.conj(m) * r * weights
            d_la = jnp.sum(mr.real, axis=2) / (jnp.sum(p, axis=2) + 1e-30)
            XtDX = jnp.einsum('bk,tfb,bl->tfkl', X, p, X) + 1e-10 * jnp.eye(3, dtype=DTYPE_R_JAX)
            d_th = jnp.linalg.solve(XtDX, jnp.einsum('bk,tfb->tfk', X, mr.imag)[..., None])[..., 0]
            la_new = log_amp + alpha * d_la
            th_new = theta + alpha[..., None] * d_th
            m_new = model_of(la_new, th_new)
            new = local_loss(m_new)
            ok = new < cur
            # Halve the step where it was rejected; restore it where accepted.
            alpha = jnp.where(ok, jnp.minimum(2.0 * alpha, 1.0), 0.5 * alpha)
            log_amp = jnp.where(ok, la_new, log_amp)
            theta = jnp.where(ok[..., None], th_new, theta)
            m = jnp.where(ok[..., None], m_new, m)
            cur = jnp.where(ok, new, cur)
        return log_amp, theta

    def _recompile_jit(self):
        """Recompile cached-beam JIT functions after precomputed arrays change."""
        self._select_methods()
        self._jit_loss = jax.jit(self._loss)
        self._jit_val_grad = jax.jit(jax.value_and_grad(self._loss))
        self._jit_loss_variable_beam = jax.jit(self._loss_variable_beam)
        self._jit_residual_variable_beam = jax.jit(self._residual_variable_beam)
        self._jit_residual_and_loss_variable_beam = jax.jit(self._residual_and_loss_variable_beam)
        self._jit_residual_and_loss_beam_spec_horizon = jax.jit(self._residual_and_loss_beam_spec_horizon)
        self._jit_rfi_residual_and_observed_power_variable_beam = jax.jit(
            self._rfi_residual_and_observed_power_variable_beam
        )
        self._jit_simulate = jax.jit(self._sim_fn)
        self._jit_simulate_variable_beam = jax.jit(self._var_beam_sim_fn)
        self._jit_gain_solve_and_loss = jax.jit(self._gain_solve_and_loss_from_vis)
        self._compile_adjoint_updates()
        self._variable_beam_eval_cache = None
        # Invalidate L-BFGS cache; shapes may have changed.
        self._lbfgs_solver = None
        self._lbfgs_grad_unscaled = None
        self._lbfgs_diag_gn_fn = None
        self._lbfgs_solver_cfg = None
        # Invalidate cached CG adjoint (geometry/masks changed).
        self._cg_adj = None
        self._cg_adj_size = None
        self._dec_gauge_geom = None
        self._gn_step_fn = None
        self._gn_diag_fn = None

    def compute_adjoint_updates(self, sky_coeffs, residual_vis, update_mode='both', **kwargs):
        """Unified interface for sky/beam adjoint updates.

        Computes corrections to sky and/or beam coefficients from calibrated
        residuals via dirty-map adjoints. The mode controls whether sky, beam,
        or both are updated; when both are updated, a single shared adjoint
        computation is used for efficiency.

        Parameters
        ----------
        sky_coeffs : array, shape (npix_sky, nmodes_sky)
            Sky coefficients (full-sky or active/masked). Required for mode='beam'
            and mode='both'; can be None for mode='sky'.
        residual_vis : array, shape (ntime, nfreq, nbls), complex
            Gain-calibrated residuals.
        update_mode : {'sky', 'beam', 'both'}
            Which parameters to update:
            - 'sky': sky coefficients only (uses beam_reg param)
            - 'beam': beam coefficients only (uses sky_reg param)
            - 'both': both parameters from shared adjoint (uses sky_step_size,
              beam_step_size, beam_reg, sky_reg params)
        **kwargs : dict
            Mode-specific keyword arguments. See Notes for details.

        Returns
        -------
        updates : dict
            Keys present depend on update_mode:
            - 'sky': always returned for modes 'sky' and 'both'
            - 'beam': always returned for modes 'beam' and 'both'
            Each value is the corresponding coefficient correction.

        Notes
        -----
        Keyword arguments by update_mode:

        For update_mode='sky':
            step_size : float, default 1.0
            beam_reg : float, default 1e-3
                Beam regularisation for division.

        For update_mode='beam':
            step_size : float, default 1.0
            sky_reg : float, default 1e-3
                Sky regularisation for division.

        For update_mode='both':
            sky_step_size : float, default 1.0
            beam_step_size : float, default 1.0
            beam_reg : float, default 1e-3
            sky_reg : float, default 1e-3

        The 'both' mode computes a single dirty-map adjoint and applies
        step-weighted sky and beam corrections in sequence (Jacobi coupling
        rather than Gauss-Seidel). This is more efficient than calling sky
        and beam updates separately, but the sequence reflects the shared
        residual linearisation. For tight control, use mode='sky' and
        mode='beam' separately with re-solved gains between.
        """
        self._require_native_grid('compute_adjoint_updates')
        if update_mode == 'sky':
            step_size = kwargs.get('step_size', 1.0)
            beam_reg = kwargs.get('beam_reg', 1e-3)
            sky_upd = self._jit_sky_update_fn(residual_vis, step_size=step_size, beam_reg=beam_reg)
            return {'sky': sky_upd}

        elif update_mode == 'beam':
            if sky_coeffs is None:
                raise ValueError("sky_coeffs is required for update_mode='beam'")
            step_size = kwargs.get('step_size', 1.0)
            sky_reg = kwargs.get('sky_reg', 1e-3)
            beam_upd = self._jit_beam_update_fn(sky_coeffs, residual_vis, step_size=step_size, sky_reg=sky_reg)
            return {'beam': beam_upd}

        elif update_mode == 'both':
            if sky_coeffs is None:
                raise ValueError("sky_coeffs is required for update_mode='both'")
            sky_step_size = kwargs.get('sky_step_size', 1.0)
            beam_step_size = kwargs.get('beam_step_size', 1.0)
            beam_reg = kwargs.get('beam_reg', 1e-3)
            sky_reg = kwargs.get('sky_reg', 1e-3)
            sky_upd, beam_upd = self._jit_combined_update_fn(
                sky_coeffs, residual_vis,
                sky_step_size=sky_step_size,
                beam_step_size=beam_step_size,
                beam_reg=beam_reg,
                sky_reg=sky_reg,
            )
            return {'sky': sky_upd, 'beam': beam_upd}

        else:
            raise ValueError(f"update_mode must be 'sky', 'beam', or 'both', got {update_mode!r}")

    def fit_beam_dirty(
        self,
        params,
        n_iter: int = 3,
        step_size: float = 0.5,
        sky_reg: float = 1e-3,
        verbose: bool = False,
    ):
        """Dirty-map beam update using explicit beam coefficients.

        This version avoids mutating the ForwardModel cache and recompiling JITs
        on every inner beam step.  Candidate beam states are evaluated through
        the explicit-beam forward path and the cache is updated only once at the
        end with the best accepted beam.

        Parameters are always returned in full-sky format.
        """
        self._require_native_grid('fit_beam_dirty')
        params_input = params
        params = self._params_to_active_space(params)

        sky_coeffs  = params['sky_coeffs']
        gain_params = {k: params[k] for k in self._GAIN_PARAM_KEYS}
        beam_coeffs = params['beam_coeffs']

        best_bc = beam_coeffs
        _w = self._effective_weights()
        best_loss_jax = self._jit_loss_variable_beam(
            {'sky_coeffs': sky_coeffs, 'beam_coeffs': beam_coeffs, **gain_params}, _w
        )
        current_bc = beam_coeffs

        for i in range(n_iter):
            resid = self.calibrated_residual_variable_beam(
                {'sky_coeffs': sky_coeffs, 'beam_coeffs': current_bc, **gain_params}
            )
            updates = self.compute_adjoint_updates(
                sky_coeffs, resid, update_mode='beam',
                step_size=step_size, sky_reg=sky_reg
            )
            delta_bc = updates['beam']
            trial_bc = current_bc + delta_bc
            loss_jax = self._jit_loss_variable_beam(
                {'sky_coeffs': sky_coeffs, 'beam_coeffs': trial_bc, **gain_params}, _w
            )

            # Use JAX operations to conditionally update (no blocking)
            improved = loss_jax < best_loss_jax
            best_loss_jax = jnp.where(improved, loss_jax, best_loss_jax)
            best_bc = jnp.where(improved, trial_bc, best_bc)
            current_bc = jnp.where(improved, trial_bc, current_bc)

            # Only materialize for verbose output (unavoidable if verbose)
            if verbose:
                loss_val = float(loss_jax)
                print(f'    dirty beam iter {i:03d}: loss={loss_val:.4e}')

        # Synchronize cached beam once at the end.
        self.fwd.update_beam_cache(best_bc)
        self._recompile_jit()

        params_out = {'sky_coeffs': sky_coeffs, 'beam_coeffs': best_bc, **gain_params}
        params_out_full = self._params_to_full_space(params_out, params_input)
        return params_out_full, float(best_loss_jax)

    def get_sky_beam_weighting(self):
        """Return design matrix normal (Gram) diagonal for all sky pixels.

        Computes the sum of squared beam-weighting coefficients across all times
        and frequencies. This is the effective per-pixel weighting in the fixed-point
        sky update iteration and is independent of data.

        Returns
        -------
        beam_weights : np.ndarray, shape (npix_full,)
            Sum of |beam_spec_h|² per sky pixel across all times and frequencies,
            where beam_spec_h = beam × horizon mask in topocentric frame.
            If a pixel mask has been applied, masked pixels have zero weighting.
        """
        ntime = self.ntime
        npix_sky = self._npix_full

        beam_weights_full = np.zeros(npix_sky, dtype=DTYPE_R_NPY)

        for tind in range(ntime):
            beam_spec_h = np.asarray(self.fwd._beam_spec_horizon_all[tind], dtype=DTYPE_R_NPY)
            weight = (beam_spec_h ** 2).sum(axis=-1)

            if self.pixel_mask is not None:
                # weight is in masked space; expand to full-sky before accumulating
                weight_full = np.zeros(npix_sky, dtype=DTYPE_R_NPY)
                weight_full[self.fwd._pixel_indices] = weight
                beam_weights_full += weight_full
            else:
                beam_weights_full += weight

        return beam_weights_full

    def get_beam_sky_weighting(self):
        """Return design matrix normal (Gram) diagonal for all beam pixels.

        Computes the sum of squared beam-weighting coefficients across all times,
        frequencies, and sky positions that illuminate each beam pixel. This is the
        effective per-pixel weighting in the fixed-point beam update iteration and
        is independent of data.

        Returns
        -------
        beam_weights : np.ndarray, shape (npix_beam_full,)
            Sum of weighted |beam_spec_h|² per beam pixel across all times, frequencies,
            and illuminated sky pixels. Higher values indicate beam pixels that are
            more strongly constrained by the observations.
        """
        npix_beam_full = healpy.nside2npix(self.beam_model.nside)
        beam_weights = np.zeros(npix_beam_full, dtype=DTYPE_R_NPY)

        # For each time, accumulate contributions from sky pixels that illuminate each beam pixel
        for tind in range(int(self.fwd._beam_spec_horizon_all.shape[0])):
            beam_spec_h = np.asarray(self.fwd._beam_spec_horizon_all[tind], dtype=DTYPE_R_NPY)
            weight_per_sky = (beam_spec_h ** 2).sum(axis=-1)  # (npix_sky, )

            # Get the beam interpolation stencil for this time
            px = np.asarray(self.fwd._interp_px_all[tind], dtype=np.int32)   # (4, npix_sky)
            wgt = np.asarray(self.fwd._interp_wgt_all[tind], dtype=DTYPE_R_NPY)  # (4, npix_sky)

            np.add.at(beam_weights, px.ravel(), (wgt ** 2 * weight_per_sky[None, :]).ravel())

        return beam_weights

    def fit_sky_dirty(
        self,
        sky_coeffs,
        gain_params,
        n_iter: int = 3,
        step_size: float = 0.5,
        beam_reg: float = 1e-3,
        momentum: float = 0.0,
        verbose: bool = False,
        subtract_static_sky: bool = False,
    ):
        """Dirty-map sky update with optional momentum.

        Parameters
        ----------
        sky_coeffs : array
            Sky coefficients (full-sky or active/masked).
        gain_params : dict
            Gain parameters.
        subtract_static_sky : bool, optional
            If True, subtract cached static sky contribution from data before fitting.
            Requires cache_static_sky_coeffs() to be called first.

        Returns
        -------
        best_sky : array
            Updated sky coefficients in full-sky format.
        best_loss : float
            Best loss achieved (computed on adjusted data if subtract_static_sky=True).
        """
        self._require_native_grid('fit_sky_dirty')
        if subtract_static_sky:
            if not self._static_sky_cached:
                raise RuntimeError("Static sky not cached. Call cache_static_sky_coeffs() first.")
            orig_data = self.data
            self.data = self.data - self._cached_static_vis
        else:
            orig_data = None

        try:
            sky_input_full = None
            sky_active = self._ensure_sky_is_active(sky_coeffs)
            if sky_coeffs.shape[0] == self._npix_full:
                sky_input_full = np.asarray(sky_coeffs)

            velocity = jnp.zeros_like(sky_active)
            best_sky_active = sky_active
            _w = self._effective_weights()
            best_loss_jax = self._jit_loss({'sky_coeffs': sky_active, **gain_params}, _w)

            for i in range(n_iter):
                resid = self.calibrated_residual({'sky_coeffs': sky_active, **gain_params})
                updates = self.compute_adjoint_updates(
                    sky_active, resid, update_mode='sky',
                    step_size=step_size, beam_reg=beam_reg
                )
                delta = updates['sky']
                velocity = momentum * velocity + delta
                sky_active = sky_active + velocity
                loss_jax = self._jit_loss({'sky_coeffs': sky_active, **gain_params}, _w)

                # Use JAX operations to conditionally update (no blocking)
                improved = loss_jax < best_loss_jax
                best_loss_jax = jnp.where(improved, loss_jax, best_loss_jax)
                best_sky_active = jnp.where(improved, sky_active, best_sky_active)

                # Only materialize for verbose output (unavoidable if verbose)
                if verbose:
                    loss_val = float(loss_jax)
                    print(f'    dirty iter {i:03d}: loss={loss_val:.4e}')

            best_sky_full = self._params_to_full_space(
                {'sky_coeffs': best_sky_active}, {'sky_coeffs': sky_input_full}
            )['sky_coeffs']
            return best_sky_full, float(best_loss_jax)
        finally:
            if orig_data is not None:
                self.data = orig_data

    def fit_sky_cg(
        self,
        sky_coeffs,
        gain_params,
        maxiter: int = 50,
        tol: float = 1e-8,
        precond: str | None = 'beam',
        precond_reg: float = 1e-3,
        prior_sky=None,
        prior_lambda: float = 0.0,
        verbose: bool = False,
    ):
        """Conjugate-gradient sky solve with beam and gains held fixed.

        With the beam cached and gains fixed, the model is exactly linear in
        the sky coefficients, ``V = g ⊙ (L s)``, so the weighted least-squares
        problem is a quadratic and preconditioned CG on the normal equations

            (Lg† W Lg) s  =  Lg† W d,      Lg = g ⊙ L

        is the optimal Krylov method — it replaces both the dirty fixed-point
        iteration (Richardson) and a generic quasi-Newton solver for this
        sub-problem.  Each CG iteration costs one forward + one adjoint
        evaluation (the same as one loss-plus-gradient).

        The ``project_out_time_mean`` projector, masks, channel weights and
        visibility weights are all folded in automatically (they enter through
        ``_sim_fn`` and ``_effective_weights``).

        Parameters
        ----------
        sky_coeffs : array, (npix_full | npix_active, nmodes)
            Initial sky coefficients (also the CG starting point).
        gain_params : dict with 'log_amp', 'phase', 'phi'
            Gains, held fixed.
        maxiter : int
            Maximum CG iterations.
        tol : float
            CG relative-residual tolerance.
        precond : {'beam', None}
            'beam' uses the per-pixel Gram-diagonal proxy from
            :meth:`get_sky_beam_weighting` as a Jacobi preconditioner —
            the normal operator has the squared condition number of the
            forward operator, and the dominant diagonal variation is the
            per-pixel beam weighting.
        precond_reg : float
            Relative floor added to the preconditioner diagonal.
        prior_sky : array, optional
            Prior sky coefficients (full-sky or active).  With
            ``prior_lambda > 0`` the solve becomes ridge regression toward
            the prior:  ``(N + λI) s = b + λ s_prior``.  This is the cure for
            low-weight pixels wandering to amplified noise: χ² is flat along
            weakly-constrained pixel directions, and preconditioned solvers
            walk them as fast as strong ones, so solution variance scales as
            1/weight unless a prior pins those directions.
        prior_lambda : float
            Prior strength *relative to the normal operator's scale*
            (measured by a Rayleigh quotient): pixels whose data constraint
            is below ``prior_lambda`` of typical stay at the prior; pixels
            constrained far above it follow the data.

        Returns
        -------
        sky_full : array
            Solution in full-sky format.
        loss : float
            Weighted loss at the solution.
        """
        from jax.scipy.sparse.linalg import cg as _cg

        sky_input_full = None
        sky_active = jnp.asarray(
            self._ensure_sky_is_active(sky_coeffs), dtype=DTYPE_R_JAX)
        if sky_coeffs.shape[0] == self._npix_full:
            sky_input_full = np.asarray(sky_coeffs)

        la = jnp.array(gain_params['log_amp'], dtype=DTYPE_R_JAX)
        ph = jnp.array(gain_params['phase'], dtype=DTYPE_R_JAX)
        phi = jnp.array(gain_params['phi'], dtype=DTYPE_R_JAX)
        weights = self._effective_weights()

        # Gains are elementwise, so fold them into the weights and the RHS:
        #   min_s sum w |d - g.(Ls)|^2  has normal equations
        #   Re L^H (w|g|^2 . L) s = Re L^H (w conj(g) . d)
        # which lets the operator pair (L, L^H) be gain-free and cached —
        # repeated calls with new gains do not retrace or recompile.
        g = apply_gains(jnp.ones_like(self.data), la, ph, phi, self.bls)
        wg2 = weights * jnp.abs(g) ** 2

        if self._cg_adj is None or self._cg_adj_size != sky_active.shape:
            # NOTE: jax.vjp at a real primal with a complex cotangent c
            # computes the UNconjugated transpose Re(L^T c); the adjoint
            # needed here is Re(L^H c) = Re(L^T conj(c)), hence the conj.
            # (Verified against jax.grad of the loss.)
            _, vjp_fn = jax.vjp(
                lambda s: self._sim_fn(s, self.rot_matrices),
                jnp.zeros_like(sky_active))
            self._cg_adj = jax.jit(lambda c: vjp_fn(jnp.conj(c))[0])
            self._cg_adj_size = sky_active.shape
        adj = self._cg_adj
        sim = self._jit_simulate          # shared compiled forward; L is linear

        def normal_op_jit(p):
            return adj(wg2 * sim(p, self.rot_matrices))

        b = adj(weights * jnp.conj(g) * self.data)

        lam = DTYPE_R_JAX(0.0)
        pr = None
        # Rayleigh quotient of N along b sets the operator's absolute scale
        # (used for the prior strength and the preconditioner calibration).
        scale = float(jnp.vdot(b, normal_op_jit(b)).real
                      / jnp.maximum(jnp.vdot(b, b).real, 1e-300))
        if prior_sky is not None and prior_lambda > 0:
            pr = self._ensure_sky_is_active(
                jnp.array(prior_sky, dtype=DTYPE_R_JAX))
            lam = DTYPE_R_JAX(prior_lambda * max(scale, 0.0))
            data_op = normal_op_jit
            normal_op_jit = lambda p: data_op(p) + lam * p
            b = b + lam * pr

        M = None
        if precond == 'beam':
            # Same (pixel, frequency)-diagonal preconditioning the dirty sky
            # update uses: divide by the time-summed apparent beam power
            # before re-projecting onto the spectral basis.  As an operator
            # on coefficients this is A^T D A with D > 0 diagonal — SPD, so
            # it is a valid CG preconditioner, and CG with the same
            # preconditioner dominates the dirty (Richardson) iteration per
            # matvec.  The prior's lam*I is folded in (in the same units via
            # the Rayleigh scale), otherwise a strong prior leaves the
            # preconditioner badly mismatched and CG stalls.
            w_pf = np.zeros(
                (self._get_active_size(), self.fwd.nfreq), dtype=DTYPE_R_NPY)
            for tind in range(int(self.fwd._beam_spec_horizon_all.shape[0])):
                bsh = np.asarray(
                    self.fwd._beam_spec_horizon_all[tind], dtype=DTYPE_R_NPY)
                w_pf += bsh ** 2
            w_pf += precond_reg * max(float(w_pf.max()), 1e-30)
            c_units = max(scale, 1e-300) / max(float(w_pf.mean()), 1e-300)
            w_pf_inv = jnp.array(
                1.0 / (c_units * w_pf + float(lam)), dtype=DTYPE_R_JAX)
            A_sky_j = jnp.array(self.fwd.A_sky, dtype=DTYPE_R_JAX)   # node frequencies
            M = jax.jit(lambda p: ((p @ A_sky_j.T) * w_pf_inv) @ A_sky_j)

        def _objective(s, data_loss):
            if prior_sky is not None and prior_lambda > 0:
                return float(data_loss) + float(lam) * float(jnp.sum((s - pr) ** 2))
            return float(data_loss)

        loss0 = self._jit_loss({'sky_coeffs': sky_active, **gain_params}, weights)
        sol, _info = _cg(normal_op_jit, b, x0=sky_active, maxiter=int(maxiter), tol=tol, M=M)
        loss = self._jit_loss({'sky_coeffs': sol, **gain_params}, weights)
        if verbose:
            print(f'    cg ({maxiter} iters max): loss {float(loss0):.4e} -> {float(loss):.4e}')

        # CG on a consistent SPD system should not increase the (regularized)
        # objective, but a very ill-conditioned normal operator with loose
        # maxiter can; keep the better of start/solution.
        if _objective(sol, loss) > _objective(sky_active, loss0):
            sol, loss = sky_active, loss0

        sky_full = self._params_to_full_space(
            {'sky_coeffs': sol}, {'sky_coeffs': sky_input_full}
        )['sky_coeffs']
        return sky_full, float(loss)

    def init_alternating_dirty_state(
        self,
        params,
        *,
        sky_beam_reg: float = 1e-5,
        sky_anderson_history: int = 0,
        sky_aa_start: int = 2,
        sky_aa_damping: float = 0.5,
        sky_aa_ridge: float = 1e-8,
        beam_sky_reg: float = 1e-3,
        beam_anderson_history: int | None = None,
        beam_aa_start: int = 1,
        beam_aa_damping: float = 0.5,
        beam_aa_ridge: float = 1e-8,
        sky_initial_step: float | list = 1.0,
        beam_initial_step: float | list = 1.0,
        sky_step_gain_factor: float = 2.0,
        beam_step_gain_factor: float = 2.0,
        solve_every: dict | None = None,
        eff_alpha: float = 0.4,
        target_reduced_chi2: float | None = None,
        reduced_chi2_check_every: int = 1,
    ):
        """Create a persistent state for resumable dirty alternating fits.

        Input params can be in full-sky or active (masked) format.
        Internal state uses active format; output params are always full-sky.
        """
        self._require_native_grid('init_alternating_dirty_state')
        if solve_every is None:
            solve_every = {}
        if beam_anderson_history is None:
            beam_anderson_history = sky_anderson_history

        params_active = self._params_to_active_space(params)

        state = AlternatingDirtyFitState(
            params={
                'sky_coeffs': params_active['sky_coeffs'],
                'beam_coeffs': params_active.get('beam_coeffs', self.fwd.beam_coeffs),
                'log_amp': params_active['log_amp'],
                'phase': params_active['phase'],
                'phi': params_active['phi'],
            },
            settings=dict(
                sky_beam_reg=sky_beam_reg,
                sky_initial_step=sky_initial_step,
                beam_sky_reg=beam_sky_reg,
                beam_initial_step=beam_initial_step,
                solve_every=dict(solve_every),
                eff_alpha=eff_alpha,
                target_reduced_chi2=target_reduced_chi2,
                reduced_chi2_check_every=max(int(reduced_chi2_check_every), 1),
            ),
            sky_acc=AndersonAccelerator(
                sky_anderson_history, sky_aa_start, sky_aa_damping,
                sky_aa_ridge,
                step_gain_factor=sky_step_gain_factor
            ),
            beam_acc=AndersonAccelerator(
                beam_anderson_history, beam_aa_start, beam_aa_damping,
                beam_aa_ridge,
                step_gain_factor=beam_step_gain_factor
            ),
        )

        # Store full input params for later expansion to full-sky
        state.settings['params_input_full'] = params

        # Only update beam cache and recompile JIT when the beam actually changed.
        new_bc = state.params['beam_coeffs']
        if not np.array_equal(np.asarray(new_bc), np.asarray(self.fwd.beam_coeffs)):
            self.fwd.update_beam_cache(new_bc)
            self._recompile_jit()
        state.loss = float(self._jit_loss(state.params, self._effective_weights()))
        if target_reduced_chi2 is not None:
            state.reduced_chi2 = self.calc_reduced_chi2(
                state.params, explicit_beam=True, subtract_params=0
            )
        return state

    def _sync_beam_cache_from_state(self, state: AlternatingDirtyFitState, recompile=True):
        """Sync ForwardModel beam cache from state, optionally skipping recompilation.

        Parameters
        ----------
        recompile : bool, optional
            If True (default), recompile calibrator JIT functions after cache update.
            Set to False during iterative fitting to defer recompilation.
        """
        self.fwd.update_beam_cache(state.params['beam_coeffs'])
        if recompile:
            self._recompile_jit()
        self._variable_beam_eval_cache = None  # Invalidate cache when beam parameters change
        state.beam_dirty_pending = False

    def init_joint_sky_beam_dirty_state(
        self,
        params,
        *,
        sky_beam_reg: float = 3e-3,
        joint_anderson_history: int = 0,
        joint_aa_start: int = 2,
        joint_aa_damping: float = 0.5,
        joint_aa_ridge: float = 1e-8,
        joint_initial_step: float | list = 1.2,
        joint_sky_initial_step: float | list | None = None,
        joint_beam_initial_step: float | list | None = None,
        joint_step_gain_factor: float = 2.0,
        beam_reg: float | None = None,
        sky_reg: float | None = None,
        solve_every: dict | None = None,
        eff_alpha: float = 0.4,
        target_reduced_chi2: float | None = None,
        reduced_chi2_check_every: int = 1,
        check_every: int = 1,
        rfi_regularization: float = 1.0,
        rfi_regularization_power: float = 2.0,
        rfi_log_min_weight: float = np.log(0.05),
        rfi_log_max_weight: float = 0.0,
        rfi_log_flagged_weight: float = np.log(0.05),
        rfi_smooth_width_chans: int = 17,
        rfi_log_threshold: float = np.log(3.0),
        rfi_gamma: float = 0.75,
        rfi_alpha_down: float = 0.20,
        rfi_alpha_up: float = 0.75,
        rfi_min_retention_per_update: float = 0.8,
        max_rfi_updates: int | None = None,
    ):
        """Create a persistent state for resumable joint sky/beam dirty fits.

        Input params can be in full-sky or active (masked) format.
        Internal state uses active format; output params are always full-sky.

        Parameters
        ----------
        check_every : int, default 1
            Compare Anderson acceleration vs plain step every N iterations.
            Set to >1 to reuse the previous AA/plain decision without checking
            the loss on intervening steps. This saves evaluations, but those
            intervening speculative AA steps are not guaranteed to be monotonic.
        rfi_regularization : float, default 1.0
            (Deprecated; kept for backward compatibility.)
        rfi_regularization_power : float, default 2.0
            (Deprecated; kept for backward compatibility.)
        rfi_log_min_weight : float, default log(0.05)
            Minimum allowed channel weight in log space.
        rfi_log_max_weight : float, default 0.0
            Maximum allowed channel weight in log space (0 = weight 1.0).
        rfi_log_flagged_weight : float, default log(0.05)
            Weight assigned to initially flagged channels in log space.
        rfi_smooth_width_chans : int, default 17
            Width of local chi² baseline filter (median + Gaussian).
        rfi_log_threshold : float, default log(3.0)
            Threshold for RFI detection in log space: ``log(threshold_ratio)``.
            Channels with log(chi²) > local_baseline + rfi_log_threshold are downweighted.
        rfi_gamma : float, default 0.75
            Exponential decay rate: w = exp(-gamma * log_excess).
        rfi_alpha_down : float, default 0.20
            Asymmetric smoothing: slow downweighting (requires repeated evidence).
        rfi_alpha_up : float, default 0.75
            Asymmetric smoothing: fast upweighting/recovery.
        rfi_min_retention_per_update : float, default 0.8
            Minimum retention fraction per update (direct space, 0–1).
            Prevents a single RFI update from dropping a channel by more than ``1 - 0.8 = 0.2``.
        max_rfi_updates : int, optional
            Maximum number of RFI weight updates to perform. If None, updates
            continue throughout the fit.
        """
        self._require_native_grid('init_joint_sky_beam_dirty_state')
        solve_every = self._joint_solve_every_or_default(solve_every)

        params_active = self._params_to_active_space(params)

        # Initialize log-space channel weights from params, default to zero log-space (weight 1.0).
        # Extract from original params, not params_active, since _params_to_active_space
        # doesn't handle log_ch_weights (it's not affected by masking).
        if 'log_ch_weights' in params:
            log_ch_weights_init = np.asarray(params['log_ch_weights'], dtype=DTYPE_R_NPY)
        else:
            log_ch_weights_init = np.zeros((self.ntime, self.nfreq), dtype=DTYPE_R_NPY)

        # Apply weights to calibrator instance BEFORE state creation so effective_weights() is correct
        self.set_channel_weights(log_ch_weights_init)
        # Sync back the broadcasted (ntime, nfreq) form so state.params and self.log_ch_weights always agree
        log_ch_weights_init = np.asarray(jax.device_get(self.log_ch_weights), dtype=DTYPE_R_NPY)

        state = JointSkyBeamDirtyFitState(
            params={
                'sky_coeffs': params_active['sky_coeffs'],
                'beam_coeffs': params_active.get('beam_coeffs', self.fwd.beam_coeffs),
                'log_amp': params_active['log_amp'],
                'phase': params_active['phase'],
                'phi': params_active['phi'],
                'log_ch_weights': log_ch_weights_init,
            },
            settings=dict(
                sky_beam_reg=sky_beam_reg,
                joint_initial_step=joint_initial_step,
                joint_sky_initial_step=joint_sky_initial_step,
                joint_beam_initial_step=joint_beam_initial_step,
                joint_beam_reg=sky_beam_reg if beam_reg is None else beam_reg,
                joint_sky_reg=sky_beam_reg if sky_reg is None else sky_reg,
                solve_every=solve_every,
                eff_alpha=eff_alpha,
                target_reduced_chi2=target_reduced_chi2,
                reduced_chi2_check_every=max(int(reduced_chi2_check_every), 1),
                check_every=max(int(check_every), 1),
                rfi_config={
                    'regularization': rfi_regularization,
                    'regularization_power': rfi_regularization_power,
                    'log_min_weight': rfi_log_min_weight,
                    'log_max_weight': rfi_log_max_weight,
                    'log_flagged_weight': rfi_log_flagged_weight,
                    'smooth_width_chans': rfi_smooth_width_chans,
                    'log_threshold': rfi_log_threshold,
                    'gamma': rfi_gamma,
                    'alpha_down': rfi_alpha_down,
                    'alpha_up': rfi_alpha_up,
                    'min_retention_per_update': rfi_min_retention_per_update,
                },
                max_rfi_updates=max_rfi_updates,
            ),
            joint_acc=AndersonAccelerator(
                joint_anderson_history, joint_aa_start, joint_aa_damping,
                joint_aa_ridge,
                step_gain_factor=joint_step_gain_factor
            ),
            rfi_history=[],
        )

        # Store full input params for later expansion to full-sky
        state.settings['params_input_full'] = params

        # Only update beam cache and recompile JIT when the beam actually changed.
        new_bc = state.params['beam_coeffs']
        if not np.array_equal(np.asarray(new_bc), np.asarray(self.fwd.beam_coeffs)):
            self.fwd.update_beam_cache(new_bc)
            self._recompile_jit()
        state.loss = float(self._jit_loss_variable_beam(state.params, self._effective_weights()))
        if target_reduced_chi2 is not None:
            state.reduced_chi2 = self.calc_reduced_chi2(
                state.params, explicit_beam=True, subtract_params=0
            )
        return state

    def _dirty_step_from_state(self, state: AlternatingDirtyFitState, verbose: bool = False):
        """Advance a persistent alternating-dirty state by one step."""
        if state.stop_reason is not None:
            return state

        s = state.settings
        gains_max_every = s['solve_every'].get('gains', 1)
        sky_max_every = s['solve_every'].get('sky_max', 0)
        beam_max_every = s['solve_every'].get('beam_max', 0)
        gains_enabled = (gains_max_every != 0)
        beam_enabled = (s['solve_every'].get('beam', 1) != 0)

        sky_coeffs = state.params['sky_coeffs']
        beam_coeffs = state.params['beam_coeffs']
        gain_params = {k: state.params[k] for k in self._GAIN_PARAM_KEYS}
        loss = float(state.loss)
        step = state.step
        weights = self._effective_weights()

        def _full_params(sky, beam, gains):
            return {'sky_coeffs': sky, 'beam_coeffs': beam, **gains}

        def _sky_plain_step(sky, gains, current_loss, step_gain=1.0):
            resid = self.calibrated_residual({'sky_coeffs': sky, **gains})
            # Get base update with step_size=1.0 to enable efficient scaling
            updates = self.compute_adjoint_updates(
                sky, resid, update_mode='sky',
                step_size=1.0, beam_reg=s['sky_beam_reg']
            )
            delta_base = updates['sky']

            best_sky = sky
            best_loss = current_loss
            eff_gain = 0.0
            initial_step = s.get('sky_initial_step', 1.0)

            # If initial_step is a list, do one-time line search to pick the best
            if isinstance(initial_step, (list, tuple)) and len(state.sky_acc._hist_f) == 0 and step_gain == 1.0:
                selected_step = 1.0
                for candidate_step in initial_step:
                    sky_trial = (sky + candidate_step * delta_base).astype(DTYPE_R_JAX)
                    loss_trial = float(self._jit_loss({'sky_coeffs': sky_trial, **gains}, weights))
                    if loss_trial < best_loss:
                        best_sky = sky_trial
                        best_loss = loss_trial
                        selected_step = candidate_step
                # Save the best step as a scalar for future use
                if best_loss < current_loss:
                    s['sky_initial_step'] = selected_step
                    if verbose:
                        print(f"      [initial line search: selected sky_initial_step={selected_step:.2f}]")
                eff_gain = 1.0  # Return 1.0 so report_step_gain(1.0) keeps step_gain=1.0
            else:
                # Normal retry loop: try current step_gain, then halve if unsuccessful
                gain_to_try = step_gain
                while gain_to_try >= state.sky_acc._min_step_gain:
                    sky_trial = (sky + gain_to_try * initial_step * delta_base).astype(DTYPE_R_JAX)
                    loss_trial = float(self._jit_loss({'sky_coeffs': sky_trial, **gains}, weights))
                    if loss_trial < best_loss:
                        best_sky = sky_trial
                        best_loss = loss_trial
                        eff_gain = gain_to_try
                    if best_loss < current_loss:
                        break
                    gain_to_try *= 0.5

            return best_sky, best_loss, eff_gain

        def _beam_plain_step(sky, beam, gains, current_loss, step_gain=1.0):
            # Try to reuse residual from the last accepted trial (same params)
            cache = self._variable_beam_eval_cache
            if (cache is not None
                    and cache[0] is sky and cache[1] is beam
                    and cache[2] is gains['log_amp']
                    and cache[3] is gains['phase']
                    and cache[4] is gains['phi']):
                resid = cache[5]
            else:
                resid = self.calibrated_residual_variable_beam(
                    {'sky_coeffs': sky, 'beam_coeffs': beam, **gains}
                )
            self._variable_beam_eval_cache = None  # consume cache
            # Get base update with step_size=1.0 to enable efficient scaling
            updates = self.compute_adjoint_updates(
                sky, resid, update_mode='beam',
                step_size=1.0, sky_reg=s['beam_sky_reg']
            )
            delta_bc_base = updates['beam']

            best_beam = beam
            best_loss = current_loss
            best_resid = resid
            eff_gain = 0.0
            initial_step = s.get('beam_initial_step', 1.0)

            # If initial_step is a list, do one-time line search to pick the best
            if isinstance(initial_step, (list, tuple)) and len(state.beam_acc._hist_f) == 0 and step_gain == 1.0:
                selected_step = 1.0
                for candidate_step in initial_step:
                    beam_trial = (beam + candidate_step * delta_bc_base).astype(DTYPE_R_JAX)
                    trial_resid, trial_loss_jax = self._jit_residual_and_loss_variable_beam(
                        {'sky_coeffs': sky, 'beam_coeffs': beam_trial, **gains},
                        weights,
                    )
                    loss_trial = float(trial_loss_jax)
                    if loss_trial < best_loss:
                        best_beam = beam_trial
                        best_loss = loss_trial
                        best_resid = trial_resid
                        selected_step = candidate_step
                # Save the best step as a scalar for future use
                if best_loss < current_loss:
                    s['beam_initial_step'] = selected_step
                    if verbose:
                        print(f"      [initial line search: selected beam_initial_step={selected_step:.2f}]")
                eff_gain = 1.0  # Return 1.0 so report_step_gain(1.0) keeps step_gain=1.0
            else:
                # Normal retry loop: try current step_gain, then halve if unsuccessful
                gain_to_try = step_gain
                while gain_to_try >= state.beam_acc._min_step_gain:
                    beam_trial = (beam + gain_to_try * initial_step * delta_bc_base).astype(DTYPE_R_JAX)
                    trial_resid, trial_loss_jax = self._jit_residual_and_loss_variable_beam(
                        {'sky_coeffs': sky, 'beam_coeffs': beam_trial, **gains},
                        weights,
                    )
                    loss_trial = float(trial_loss_jax)
                    if loss_trial < best_loss:
                        best_beam = beam_trial
                        best_loss = loss_trial
                        best_resid = trial_resid
                        eff_gain = gain_to_try
                    if best_loss < current_loss:
                        break
                    gain_to_try *= 0.5

            # Cache the accepted trial residual and loss for next step
            self._variable_beam_eval_cache = (sky, best_beam, gains['log_amp'], gains['phase'], gains['phi'], best_resid, best_loss)
            return best_beam, best_loss, eff_gain

        overdue = {}
        if sky_max_every > 0 and state.n_since_sky >= sky_max_every:
            overdue['sky'] = state.n_since_sky / sky_max_every
        if beam_enabled and beam_max_every > 0 and state.n_since_beam >= beam_max_every:
            overdue['beam'] = state.n_since_beam / beam_max_every
        if gains_enabled and gains_max_every > 0 and state.n_since_gains >= gains_max_every:
            overdue['gains'] = state.n_since_gains / gains_max_every

        if overdue:
            step_type = max(overdue, key=overdue.get)
        elif state.eff_gains is None and gains_enabled:
            step_type = 'gains'
        elif state.eff_sky is None:
            step_type = 'sky'
        elif state.eff_beam is None and beam_enabled:
            step_type = 'beam'
        else:
            cands = {'sky': state.eff_sky or 0.0}
            if beam_enabled:
                cands['beam'] = state.eff_beam or 0.0
            if gains_enabled:
                cands['gains'] = state.eff_gains or 0.0
            step_type = max(cands, key=cands.get)

        do_sky = (step_type == 'sky')
        do_gains = (step_type == 'gains')

        t_step = _time.perf_counter()
        loss_pre = loss

        if do_gains:
            if state.beam_dirty_pending:
                self._sync_beam_cache_from_state(state)
            sky_coeffs = state.params['sky_coeffs']
            gain_params, loss = self.fit_gains_linear(sky_coeffs)
            dt = max(_time.perf_counter() - t_step, 1e-3)
            dloss = max(0.0, loss_pre - loss)
            eff = dloss / (max(loss_pre, 1e-30) * dt)
            if state.eff_gains is None:
                state.eff_gains = eff
            else:
                ema = s['eff_alpha'] * eff + (1.0 - s['eff_alpha']) * state.eff_gains
                state.eff_gains = min(ema, eff)
            state.n_gains += 1
            state.n_since_gains = 0
            state.n_since_sky += 1
            state.n_since_beam += 1
            if verbose:
                print(f"    [gains {state.n_gains - 1:03d}]: loss={loss:.4e}  eff={eff:.2e} frac_Δloss/s")
        elif do_sky:
            if state.beam_dirty_pending:
                self._sync_beam_cache_from_state(state)
            sky_coeffs = state.params['sky_coeffs']
            sky_plain, loss_plain, eff_gain = _sky_plain_step(sky_coeffs, gain_params, loss, state.sky_acc.step_gain)
            state.sky_acc.report_step_gain(eff_gain)
            sky_next = sky_plain
            gain_next = gain_params
            loss_next = loss_plain
            used_aa = False
            cand_flat = state.sky_acc.push(
                np.asarray(sky_coeffs, dtype=DTYPE_R_NPY).ravel(),
                np.asarray(sky_plain, dtype=DTYPE_R_NPY).ravel(),
            )
            aa_proposed = False
            if cand_flat is not None:
                sky_cand = jnp.array(cand_flat.reshape(sky_coeffs.shape), dtype=DTYPE_R_JAX)
                gain_cand, _ = self.fit_gains_linear(sky_cand)
                loss_cand = float(self._jit_loss(_full_params(sky_cand, beam_coeffs, gain_cand), weights))
                aa_proposed = True
                if loss_cand < loss_plain:
                    sky_next = sky_cand
                    gain_next = gain_cand
                    loss_next = loss_cand
                    used_aa = True
            sky_coeffs = sky_next
            gain_params = gain_next
            loss = loss_next
            dt = max(_time.perf_counter() - t_step, 1e-3)
            dloss = max(0.0, loss_pre - loss)
            eff = dloss / (max(loss_pre, 1e-30) * dt)
            state.eff_sky = eff if state.eff_sky is None else s['eff_alpha'] * eff + (1.0 - s['eff_alpha']) * state.eff_sky
            state.n_sky += 1
            state.n_since_sky = 0
            state.n_since_beam += 1
            state.n_since_gains += 1
            if verbose:
                tag = 'AA' if used_aa else '  '
                line = f"    [sky {tag} {state.n_sky - 1:03d}]: loss={loss:.4e}  eff={eff:.2e} frac_Δloss/s  step_gain={state.sky_acc.step_gain:.2f}"
                if aa_proposed and not used_aa:
                    line += f"  [AA rejected: cand={loss_cand:.4e} vs plain={loss_plain:.4e}]"
                elif not aa_proposed and cand_flat is None and state.sky_acc.history > 0 and state.sky_acc._step > state.sky_acc.start and len(state.sky_acc._hist_f) >= 2:
                    line += "  [AA rejected: non-finite coefficients]"
                print(line)
        elif step_type == 'beam':
            beam_plain, loss_plain, eff_gain = _beam_plain_step(sky_coeffs, beam_coeffs, gain_params, loss, state.beam_acc.step_gain)
            state.beam_acc.report_step_gain(eff_gain)
            beam_next = beam_plain
            loss_next = loss_plain
            used_aa = False
            cand_flat = state.beam_acc.push(
                np.asarray(beam_coeffs, dtype=DTYPE_R_NPY).ravel(),
                np.asarray(beam_plain, dtype=DTYPE_R_NPY).ravel(),
            )
            if cand_flat is not None:
                beam_cand = jnp.array(cand_flat.reshape(beam_coeffs.shape), dtype=DTYPE_R_JAX)
                loss_cand = float(self._jit_loss_variable_beam(_full_params(sky_coeffs, beam_cand, gain_params), weights))
                if loss_cand < loss_plain:
                    beam_next = beam_cand
                    loss_next = loss_cand
                    used_aa = True
            beam_coeffs = beam_next
            loss = loss_next
            state.beam_dirty_pending = True
            dt = max(_time.perf_counter() - t_step, 1e-3)
            dloss = max(0.0, loss_pre - loss)
            eff = dloss / (max(loss_pre, 1e-30) * dt)
            state.eff_beam = eff if state.eff_beam is None else s['eff_alpha'] * eff + (1.0 - s['eff_alpha']) * state.eff_beam
            state.n_beam += 1
            state.n_since_sky += 1
            state.n_since_beam = 0
            state.n_since_gains += 1
            if verbose:
                tag = 'AA' if used_aa else '  '
                print(f"    [beam {tag} {state.n_beam - 1:03d}]: loss={loss:.4e}  eff={eff:.2e} frac_Δloss/s  step_gain={state.beam_acc.step_gain:.2f}")

        # Preserve log_ch_weights when updating params
        state.params = {
            'sky_coeffs': sky_coeffs,
            'beam_coeffs': beam_coeffs,
            'log_ch_weights': state.params.get('log_ch_weights', np.zeros((self.ntime, self.nfreq), dtype=DTYPE_R_NPY)),
            **gain_params
        }
        state.loss = float(loss)
        state.step += 1

        check_every = s['reduced_chi2_check_every']
        target = s['target_reduced_chi2']
        if target is not None and (state.step % check_every == 0):
            state.reduced_chi2 = self.calc_reduced_chi2(
                state.params, explicit_beam=True, subtract_params=0
            )
            if state.reduced_chi2 <= target:
                state.stop_reason = 'target_reduced_chi2'
        elif target is None:
            state.reduced_chi2 = None

        if verbose:
            elapsed = _time.perf_counter() - state.settings.setdefault('_t0', _time.perf_counter())
            eff_s = f'{state.eff_sky:.2e}' if state.eff_sky is not None else ' N/A  '
            eff_b = f'{state.eff_beam:.2e}' if state.eff_beam is not None else ' N/A  '
            eff_g = f'{state.eff_gains:.2e}' if state.eff_gains is not None else ' N/A  '
            msg = (f"  step {state.step - 1:04d} [{step_type:<11}]: chi2={state.loss:.4e}"
                   f"  eff[sky={eff_s} beam={eff_b} gains={eff_g}]"
                   f"  t={elapsed:.1f}s")
            if state.reduced_chi2 is not None:
                msg += f"  red_chi2={state.reduced_chi2:.4f}"
            print(msg)

        return state

    def _joint_sky_beam_dirty_step_from_state(self, state: JointSkyBeamDirtyFitState, verbose: bool = False):
        """Advance a persistent joint sky+beam dirty state by one step."""
        if state.stop_reason is not None:
            return state

        s = state.settings
        gains_max_every = s['solve_every'].get('gains', 1)
        gains_enabled = (gains_max_every != 0)

        sky_coeffs = state.params['sky_coeffs']
        beam_coeffs = state.params['beam_coeffs']
        gain_params = {k: state.params[k] for k in self._GAIN_PARAM_KEYS}
        loss = float(state.loss)
        step = state.step
        weights = self._effective_weights()

        t_step = _time.perf_counter()
        loss_pre = loss

        # Determine step type: gains or joint sky+beam
        overdue = {}
        if gains_enabled and gains_max_every > 0 and state.n_since_gains >= gains_max_every:
            overdue['gains'] = state.n_since_gains / gains_max_every

        if overdue or (state.eff_gains is None and gains_enabled):
            do_gains = True
        else:
            do_gains = False

        if do_gains:
            # Solve gains with sky and beam held fixed (use variable beam to match joint optimization)
            self._variable_beam_eval_cache = None  # invalidate cache when gains change
            sky_coeffs_for_gains = state.params['sky_coeffs']
            beam_coeffs_for_gains = state.params['beam_coeffs']
            gain_params, loss = self.fit_gains_linear_variable_beam(sky_coeffs_for_gains, beam_coeffs_for_gains)
            dt = max(_time.perf_counter() - t_step, 1e-3)
            dloss = max(0.0, loss_pre - loss)
            eff = dloss / (max(loss_pre, 1e-30) * dt)
            if state.eff_gains is None:
                state.eff_gains = eff
            else:
                ema = s['eff_alpha'] * eff + (1.0 - s['eff_alpha']) * state.eff_gains
                state.eff_gains = min(ema, eff)
            state.n_gains += 1
            state.n_since_gains = 0
            state.n_since_joint += 1
            if verbose:
                print(f"    [gains {state.n_gains - 1:03d}]: loss={loss:.4e}  eff={eff:.2e} frac_Δloss/s")
        else:
            # Joint sky+beam step with Anderson acceleration
            # Try to reuse residual from the last accepted trial (same params)
            cache = self._variable_beam_eval_cache
            if (cache is not None
                    and cache[0] is sky_coeffs and cache[1] is beam_coeffs
                    and cache[2] is gain_params['log_amp']
                    and cache[3] is gain_params['phase']
                    and cache[4] is gain_params['phi']):
                resid = cache[5]
            else:
                resid, _ = self._jit_residual_and_loss_variable_beam(
                    {'sky_coeffs': sky_coeffs, 'beam_coeffs': beam_coeffs, **gain_params},
                    weights,
                )
            self._variable_beam_eval_cache = None  # consume cache
            updates = self.compute_adjoint_updates(
                sky_coeffs, resid, update_mode='both',
                sky_step_size=1.0, beam_step_size=1.0,
                beam_reg=s.get('joint_beam_reg', s['sky_beam_reg']),
                sky_reg=s.get('joint_sky_reg', s['sky_beam_reg']),
            )
            delta_sky_base = updates['sky']
            delta_beam_base = updates['beam']
            beam_spec_h_all = None
            delta_beam_spec_h_all = None
            if self.method == '2d':
                beam_spec_h_all = self.fwd.beam_spec_horizon_from_coeffs_2d(
                    beam_coeffs, self.rot_matrices
                )
                delta_beam_spec_h_all = self.fwd.beam_spec_horizon_from_coeffs_2d(
                    delta_beam_base, self.rot_matrices
                )

            joint_sky_trial = sky_coeffs
            joint_beam_trial = beam_coeffs
            joint_loss_trial = loss
            joint_resid_trial = resid
            eff_gain = 0.0
            initial_step = s.get('joint_initial_step', 1.0)
            sky_initial_step = s.get('joint_sky_initial_step')
            beam_initial_step = s.get('joint_beam_initial_step')
            if sky_initial_step is None:
                sky_initial_step = initial_step
            if beam_initial_step is None:
                beam_initial_step = initial_step
            check_every = s.get('check_every', 1)
            is_check_step = (state.n_joint + 1) % check_every == 0

            list_line_search = (
                isinstance(sky_initial_step, (list, tuple))
                or isinstance(beam_initial_step, (list, tuple))
            )
            if list_line_search and len(state.joint_acc._hist_f) == 0 and state.joint_acc.step_gain == 1.0:
                # Line search on first iteration if initial_step is a list
                sky_steps = sky_initial_step if isinstance(sky_initial_step, (list, tuple)) else [sky_initial_step]
                beam_steps = beam_initial_step if isinstance(beam_initial_step, (list, tuple)) else [beam_initial_step]
                selected_sky_step = float(sky_steps[0])
                selected_beam_step = float(beam_steps[0])
                for candidate_sky_step in sky_steps:
                    for candidate_beam_step in beam_steps:
                        joint_sky_step = (sky_coeffs + candidate_sky_step * delta_sky_base).astype(DTYPE_R_JAX)
                        joint_beam_step = (beam_coeffs + candidate_beam_step * delta_beam_base).astype(DTYPE_R_JAX)
                        trial_resid, trial_loss_jax = self._eval_joint_candidate(
                            joint_sky_step, joint_beam_step, gain_params, weights,
                            beam_spec_h_all=beam_spec_h_all,
                            delta_beam_spec_h_all=delta_beam_spec_h_all,
                            beam_alpha=float(candidate_beam_step),
                        )
                        joint_loss_step = float(trial_loss_jax)
                        if joint_loss_step < joint_loss_trial:
                            joint_sky_trial = joint_sky_step
                            joint_beam_trial = joint_beam_step
                            joint_loss_trial = joint_loss_step
                            joint_resid_trial = trial_resid
                            selected_sky_step = float(candidate_sky_step)
                            selected_beam_step = float(candidate_beam_step)
                # Save scalar steps for future iterations, even if no candidate
                # improves. Otherwise one-sided list searches would reach the
                # normal retry loop with a list-valued step on the next pass.
                s['joint_sky_initial_step'] = selected_sky_step
                s['joint_beam_initial_step'] = selected_beam_step
                # Preserve legacy setting when the user supplied only joint_initial_step.
                if not isinstance(s.get('joint_initial_step'), (list, tuple)):
                    s['joint_initial_step'] = selected_sky_step
                if joint_loss_trial < loss:
                    if verbose:
                        print(
                            "      [initial line search: selected "
                            f"joint_sky_initial_step={selected_sky_step:.2f}, "
                            f"joint_beam_initial_step={selected_beam_step:.2f}]"
                        )
                eff_gain = 1.0  # Return 1.0 so report_step_gain keeps step_gain=1.0
                joint_sky_plain = joint_sky_trial
                joint_beam_plain = joint_beam_trial
                joint_loss_plain = joint_loss_trial
            else:
                # Normal retry loop: try current step_gain, then halve if unsuccessful
                gain_to_try = state.joint_acc.step_gain
                joint_resid_trial = resid
                sky_step_scalar = float(sky_initial_step)
                beam_step_scalar = float(beam_initial_step)
                while gain_to_try >= state.joint_acc._min_step_gain:
                    joint_sky_step = (sky_coeffs + gain_to_try * sky_step_scalar * delta_sky_base).astype(DTYPE_R_JAX)
                    joint_beam_step = (beam_coeffs + gain_to_try * beam_step_scalar * delta_beam_base).astype(DTYPE_R_JAX)
                    trial_resid, trial_loss_jax = self._eval_joint_candidate(
                        joint_sky_step, joint_beam_step, gain_params, weights,
                        beam_spec_h_all=beam_spec_h_all,
                        delta_beam_spec_h_all=delta_beam_spec_h_all,
                        beam_alpha=float(gain_to_try * beam_step_scalar),
                    )
                    joint_loss_step = float(trial_loss_jax)
                    if joint_loss_step < joint_loss_trial:
                        joint_sky_trial = joint_sky_step
                        joint_beam_trial = joint_beam_step
                        joint_loss_trial = joint_loss_step
                        joint_resid_trial = trial_resid
                        eff_gain = gain_to_try
                    if joint_loss_trial < loss:
                        break
                    gain_to_try *= 0.5
                joint_sky_plain = joint_sky_trial
                joint_beam_plain = joint_beam_trial
                joint_loss_plain = joint_loss_trial

            # Cache the accepted trial residual and loss for next step / chi2 checks
            self._variable_beam_eval_cache = (
                joint_sky_plain, joint_beam_plain,
                gain_params['log_amp'], gain_params['phase'], gain_params['phi'],
                joint_resid_trial, joint_loss_plain
            )

            joint_sky_next = joint_sky_plain
            joint_beam_next = joint_beam_plain
            joint_loss_next = joint_loss_plain
            used_aa = False
            aa_boosted = False
            aa_proposed = False
            aa_warming = False

            # Apply Anderson acceleration to joint (sky, beam) pair
            if state.joint_acc is not None:
                current_flat = np.concatenate([
                    np.asarray(sky_coeffs, dtype=DTYPE_R_NPY).ravel(),
                    np.asarray(beam_coeffs, dtype=DTYPE_R_NPY).ravel(),
                ])
                plain_flat = np.concatenate([
                    np.asarray(joint_sky_plain, dtype=DTYPE_R_NPY).ravel(),
                    np.asarray(joint_beam_plain, dtype=DTYPE_R_NPY).ravel(),
                ])

                aa_candidate_flat = state.joint_acc.push(current_flat, plain_flat)
                aa_boosted = state.joint_acc.last_push_boosted
                aa_proposed = aa_candidate_flat is not None
                aa_warming = (
                    not aa_proposed
                    and not aa_boosted
                    and state.joint_acc.history > 0
                    and len(state.joint_acc._hist_f) < 2
                )

                if is_check_step:
                    # Evaluate both plain and AA candidate; decide which to use
                    if aa_candidate_flat is not None:
                        sky_shape = sky_coeffs.shape
                        beam_shape = beam_coeffs.shape
                        sky_size = int(np.prod(sky_shape))
                        sky_cand_np = aa_candidate_flat[:sky_size].reshape(sky_shape)
                        beam_cand_np = aa_candidate_flat[sky_size:].reshape(beam_shape)
                        joint_sky_cand = jnp.array(sky_cand_np, dtype=DTYPE_R_JAX)
                        joint_beam_cand = jnp.array(beam_cand_np, dtype=DTYPE_R_JAX)
                        joint_resid_cand, joint_loss_cand_jax = self._eval_joint_candidate(
                            joint_sky_cand, joint_beam_cand, gain_params, weights
                        )
                        joint_loss_cand = float(joint_loss_cand_jax)
                        if joint_loss_cand < joint_loss_plain:
                            joint_sky_next = joint_sky_cand
                            joint_beam_next = joint_beam_cand
                            joint_loss_next = joint_loss_cand
                            used_aa = True
                            state.settings['_joint_use_aa'] = True
                            self._variable_beam_eval_cache = (
                                joint_sky_cand, joint_beam_cand,
                                gain_params['log_amp'], gain_params['phase'], gain_params['phi'],
                                joint_resid_cand, joint_loss_cand
                            )
                        else:
                            state.settings['_joint_use_aa'] = False
                else:
                    # Use cached decision from last check step: blindly take AA or plain
                    if state.settings.get('_joint_use_aa', False) and aa_candidate_flat is not None:
                        sky_shape = sky_coeffs.shape
                        beam_shape = beam_coeffs.shape
                        sky_size = int(np.prod(sky_shape))
                        sky_cand_np = aa_candidate_flat[:sky_size].reshape(sky_shape)
                        beam_cand_np = aa_candidate_flat[sky_size:].reshape(beam_shape)
                        joint_sky_cand = jnp.array(sky_cand_np, dtype=DTYPE_R_JAX)
                        joint_beam_cand = jnp.array(beam_cand_np, dtype=DTYPE_R_JAX)
                        joint_sky_next = joint_sky_cand
                        joint_beam_next = joint_beam_cand
                        joint_resid_cand, joint_loss_cand_jax = self._eval_joint_candidate(
                            joint_sky_next, joint_beam_next, gain_params, weights
                        )
                        joint_loss_next = float(joint_loss_cand_jax)
                        used_aa = True
                        self._variable_beam_eval_cache = (
                            joint_sky_cand, joint_beam_cand,
                            gain_params['log_amp'], gain_params['phase'], gain_params['phi'],
                            joint_resid_cand, joint_loss_next
                        )

            if not aa_boosted:
                state.joint_acc.report_step_gain(eff_gain)

            sky_coeffs = joint_sky_next
            beam_coeffs = joint_beam_next
            loss = joint_loss_next

            dt = max(_time.perf_counter() - t_step, 1e-3)
            dloss = max(0.0, loss_pre - loss)
            eff = dloss / (max(loss_pre, 1e-30) * dt)
            state.eff_joint = eff if state.eff_joint is None else s['eff_alpha'] * eff + (1.0 - s['eff_alpha']) * state.eff_joint
            state.n_joint += 1
            state.n_since_joint = 0
            state.n_since_gains += 1
            if verbose:
                tag = 'AA' if used_aa else '  '
                line = f"    [joint {tag} {state.n_joint - 1:03d}]: loss={loss:.4e}  eff={eff:.2e} frac_Δloss/s  step_gain={state.joint_acc.step_gain:.2f}"
                if used_aa and is_check_step:
                    line += f"  [AA improved: cand={joint_loss_cand:.4e} vs plain={joint_loss_plain:.4e}]"
                elif aa_proposed and is_check_step:
                    line += f"  [AA rejected: cand={joint_loss_cand:.4e} vs plain={joint_loss_plain:.4e}]"
                elif aa_proposed and not is_check_step and not state.settings.get('_joint_use_aa', False):
                    line += "  [AA candidate skipped: reuse previous plain decision]"
                elif aa_boosted:
                    line += f"  [AA skipped: collinear history, step_gain->{state.joint_acc.step_gain:.2f}]"
                elif aa_warming:
                    line += f"  [AA warming: hist={len(state.joint_acc._hist_f)}/{state.joint_acc.history}]"
                print(line)

        # Preserve log_ch_weights when updating params
        state.params = {
            'sky_coeffs': sky_coeffs,
            'beam_coeffs': beam_coeffs,
            'log_ch_weights': state.params.get('log_ch_weights', np.zeros((self.ntime, self.nfreq), dtype=DTYPE_R_NPY)),
            **gain_params
        }
        state.loss = float(loss)
        state.step += 1

        # Handle RFI weight updates with efficiency tracking (same pattern as gains/joint)
        # Note: RFI computations use NumPy (np.median, rolling statistics) which don't have
        # JAX equivalents, so device transfer via jax.device_get() is necessary. Since this
        # is a one-time computation per update (not part of the differentiable optimization),
        # the overhead is acceptable.
        rfi_max_every = s['solve_every'].get('rfi', 0)
        rfi_enabled = (rfi_max_every != 0)
        max_rfi = s.get('max_rfi_updates')
        rfi_quota_exhausted = (max_rfi is not None and state.n_rfi >= max_rfi)

        # Fixed schedule with efficiency tracking (same pattern as gains)
        overdue_rfi = False
        if rfi_enabled and rfi_max_every > 0 and state.n_since_rfi >= rfi_max_every:
            overdue_rfi = True

        do_rfi = (overdue_rfi or (state.eff_rfi is None and rfi_enabled)) and not rfi_quota_exhausted

        if do_rfi:
            t_rfi_start = _time.perf_counter()
            loss_pre_rfi = float(state.loss)

            cfg = s['rfi_config']
            resid_jax, observed_power_jax = self._jit_rfi_residual_and_observed_power_variable_beam(
                state.params
            )
            resid, observed_power = jax.device_get((resid_jax, observed_power_jax))
            resid = np.asarray(resid)
            observed_power = np.asarray(observed_power)
            inv_var = self._inv_noise_var_np

            # Use local chi-squared exponential weighting: detect channels that are
            # outliers relative to their neighbors in chi² space (log scale).
            # No spectral basis required; purely data-driven local outlier detection.
            # RFI fitter works in direct space (0 to 1); convert log → direct → log.
            old_log_weights_tf = np.asarray(state.params['log_ch_weights'])
            old_weights_f = np.exp(old_log_weights_tf[0, :] if old_log_weights_tf.ndim > 1 else old_log_weights_tf)

            # Convert log-space config to direct space for fitter
            min_weight_direct = np.exp(cfg.get('log_min_weight', np.log(0.05)))
            max_weight_direct = np.exp(cfg.get('log_max_weight', 0.0))
            log_threshold = cfg.get('log_threshold', np.log(3.0))
            threshold_ratio_direct = np.exp(log_threshold)  # convert log-ratio back to ratio
            min_retention = cfg.get('min_retention_per_update', 0.8)
            # max_drop: 1 - retention fraction
            max_drop_direct = 1.0 - min_retention

            new_weights_direct, diag = fit_channel_weights_local_chi2_exponential(
                residual=resid,
                inv_noise_var=inv_var,
                visibility_weights=self._visibility_weights_np,
                old_weights=old_weights_f,
                prior_weights=None,
                min_weight=min_weight_direct,
                max_weight=max_weight_direct,
                smooth_width_chans=cfg.get('smooth_width_chans', 17),
                threshold_ratio=threshold_ratio_direct,
                gamma=cfg.get('gamma', 0.75),
                alpha_down=cfg.get('alpha_down', 0.20),
                alpha_up=cfg.get('alpha_up', 0.75),
                max_drop_per_update=max_drop_direct,
            )

            # Convert direct space (0 to 1) weights back to log space (-inf to 0)
            new_log_weights = np.log(np.clip(new_weights_direct, 1e-30, 1.0))
            state.params['log_ch_weights'] = new_log_weights
            self.set_channel_weights(new_log_weights)

            # Compute post-RFI objective from the observed-domain residual
            # power returned with the RFI residual. This matches
            # _loss_variable_beam without a second variable-beam simulation.
            loss_post_rfi = float(np.sum(
                new_weights_direct[:, :, None]
                * inv_var[:, :, None]
                * self._visibility_weights_np
                * observed_power
            ))
            dt_rfi = max(_time.perf_counter() - t_rfi_start, 1e-3)
            dloss_rfi = max(0.0, loss_pre_rfi - loss_post_rfi)
            eff_rfi = dloss_rfi / (max(loss_pre_rfi, 1e-30) * dt_rfi)

            # Update efficiency with EMA smoothing
            if state.eff_rfi is None:
                state.eff_rfi = eff_rfi
            else:
                ema = s['eff_alpha'] * eff_rfi + (1.0 - s['eff_alpha']) * state.eff_rfi
                state.eff_rfi = min(ema, eff_rfi)  # Keep pessimistic (min) like gains/joint

            state.n_rfi += 1
            state.n_since_rfi = 0
            state.n_since_joint += 1
            state.n_since_gains += 1
            state.loss = loss_post_rfi

            if state.rfi_history is None:
                state.rfi_history = []
            state.rfi_history.append({
                'step': state.step,
                'n_rfi': state.n_rfi,
                'log_weights': new_log_weights.copy(),
                'weights_direct': new_weights_direct.copy(),
                'diagnostics': diag,
            })
            if verbose:
                flagged_frac = float(np.mean(new_weights_direct < 0.5))
                print(f"    [rfi {state.n_rfi - 1:03d}]: frac(w<0.5)={flagged_frac:.3f}  eff={eff_rfi:.2e} frac_Δloss/s")
        else:
            state.n_since_rfi += 1

        check_every = s['reduced_chi2_check_every']
        target = s['target_reduced_chi2']
        if target is not None and (state.step % check_every == 0):
            state.reduced_chi2 = self.calc_reduced_chi2(
                state.params, explicit_beam=True, subtract_params=0
            )
            if state.reduced_chi2 <= target:
                state.stop_reason = 'target_reduced_chi2'
        elif target is None:
            state.reduced_chi2 = None

        if verbose:
            elapsed = _time.perf_counter() - state.settings.setdefault('_t0', _time.perf_counter())
            eff_j = f'{state.eff_joint:.2e}' if state.eff_joint is not None else ' N/A  '
            eff_g = f'{state.eff_gains:.2e}' if state.eff_gains is not None else ' N/A  '
            eff_r = f'{state.eff_rfi:.2e}' if state.eff_rfi is not None else ' N/A  '
            step_type = 'gains' if do_gains else 'joint'
            msg = (f"  step {state.step - 1:04d} [{step_type:<11}]: chi2={state.loss:.4e}"
                   f"  eff[joint={eff_j} gains={eff_g} rfi={eff_r}]"
                   f"  t={elapsed:.1f}s")
            if state.reduced_chi2 is not None:
                msg += f"  red_chi2={state.reduced_chi2:.4f}"
            print(msg)

        return state

    def run_alternating_dirty_state(self, state: AlternatingDirtyFitState, n_iter: int = 1, verbose: bool = False, _stop_flag=None):
        """Advance a persistent alternating-dirty state by ``n_iter`` steps."""
        # Handle subtract_static_sky: temporarily adjust data if flag is set
        if state.subtract_static_sky:
            if not self._static_sky_cached:
                raise RuntimeError("Static sky not cached. Call cache_static_sky_coeffs() first.")
            orig_data = self.data
            self.data = self.data - self._cached_static_vis
        else:
            orig_data = None

        if _stop_flag is None:
            stop = _StopFitFlag()
            old_handler = _StopFitFlag.install(stop)
        else:
            stop = _stop_flag
            old_handler = None
        try:
            self._maybe_report_resolution_taper(state, verbose)
            for _ in range(n_iter):
                if stop.stop:
                    state.stop_reason = 'user_stop'
                    break
                if state.stop_reason is not None:
                    break
                self._dirty_step_from_state(state, verbose=verbose)
                if state.stop_reason is not None:
                    break
        finally:
            if orig_data is not None:
                self.data = orig_data
            if _stop_flag is None:
                _StopFitFlag.restore(old_handler)
        return state

    def iter_alternating_dirty(self, state: AlternatingDirtyFitState, n_iter: int, yield_every: int = 1, verbose: bool = False, _stop_flag=None):
        """Yield a persistent state while advancing the fit, preserving Anderson history."""
        state = self.run_alternating_dirty_state(state, 0, verbose=False, _stop_flag=_stop_flag)
        for i in range(n_iter):
            state = self.run_alternating_dirty_state(state, 1, verbose=verbose, _stop_flag=_stop_flag)
            if ((i + 1) % max(int(yield_every), 1) == 0) or state.stop_reason is not None:
                yield state
            if state.stop_reason is not None:
                break


    def run_joint_sky_beam_dirty_state(self, state: JointSkyBeamDirtyFitState, n_iter: int = 1, verbose: bool = False, _stop_flag=None):
        """Advance a persistent joint sky+beam dirty state by ``n_iter`` steps."""
        if state.subtract_static_sky:
            if not self._static_sky_cached:
                raise RuntimeError("Static sky not cached. Call cache_static_sky_coeffs() first.")
            orig_data = self.data
            orig_cache = self._variable_beam_eval_cache
            self.data = self.data - self._cached_static_vis
            self._variable_beam_eval_cache = None
        else:
            orig_data = None
            orig_cache = None

        if _stop_flag is None:
            stop = _StopFitFlag()
            old_handler = _StopFitFlag.install(stop)
        else:
            stop = _stop_flag
            old_handler = None
        try:
            self._maybe_report_resolution_taper(state, verbose)
            for _ in range(n_iter):
                if stop.stop:
                    state.stop_reason = 'user_stop'
                    break
                if state.stop_reason is not None:
                    break
                self._joint_sky_beam_dirty_step_from_state(state, verbose=verbose)
                if state.stop_reason is not None:
                    break
        finally:
            if orig_data is not None:
                self.data = orig_data
                self._variable_beam_eval_cache = None
            if _stop_flag is None:
                _StopFitFlag.restore(old_handler)
        return state

    def iter_joint_sky_beam_dirty(self, state: JointSkyBeamDirtyFitState, n_iter: int, yield_every: int = 1, verbose: bool = False, _stop_flag=None):
        """Yield a persistent state while advancing the fit."""
        state = self.run_joint_sky_beam_dirty_state(state, 0, verbose=False, _stop_flag=_stop_flag)
        for i in range(n_iter):
            state = self.run_joint_sky_beam_dirty_state(state, 1, verbose=verbose, _stop_flag=_stop_flag)
            if ((i + 1) % max(int(yield_every), 1) == 0) or state.stop_reason is not None:
                yield state
            if state.stop_reason is not None:
                break

    def fit_joint_sky_beam_dirty(
        self,
        params,
        n_iter: int = 30,
        sky_beam_reg: float = 3e-3,
        joint_anderson_history: int = 0,
        joint_aa_start: int = 2,
        joint_aa_damping: float = 0.5,
        joint_aa_ridge: float = 1e-8,
        joint_initial_step: float | list = 1.2,
        joint_sky_initial_step: float | list | None = None,
        joint_beam_initial_step: float | list | None = None,
        joint_step_gain_factor: float = 2.0,
        beam_reg: float | None = None,
        sky_reg: float | None = None,
        solve_every: dict | None = None,
        eff_alpha: float = 0.4,
        target_reduced_chi2: float | None = None,
        reduced_chi2_check_every: int = 1,
        subtract_static_sky: bool = False,
        check_every: int = 1,
        rfi_regularization: float = 1.0,
        rfi_regularization_power: float = 2.0,
        rfi_log_min_weight: float = np.log(0.05),
        rfi_log_max_weight: float = 0.0,
        rfi_log_flagged_weight: float = np.log(0.05),
        rfi_smooth_width_chans: int = 17,
        rfi_log_threshold: float = np.log(3.0),
        rfi_gamma: float = 0.75,
        rfi_alpha_down: float = 0.20,
        rfi_alpha_up: float = 0.75,
        rfi_min_retention_per_update: float = 0.8,
        max_rfi_updates: int | None = None,
        verbose: bool = False,
        _stop_flag=None,
    ):
        """Canonical joint sky+beam dirty-map fit.

        Simultaneously updates sky and beam coefficients from a shared adjoint,
        with optional periodic gain solves and RFI channel weight updates via
        the ``solve_every`` dict. This is the only public joint dirty-map fit;
        use :meth:`init_joint_sky_beam_dirty_state`,
        :meth:`run_joint_sky_beam_dirty_state`, or
        :meth:`iter_joint_sky_beam_dirty` for resumable execution.

        For independent one-block updates, use :meth:`fit_sky_dirty`,
        :meth:`fit_beam_dirty`, or :meth:`compute_adjoint_updates`.

        Parameters are always returned in full-sky format.

        RFI weighting detects local chi-squared outliers in log space and
        downweights exponentially. A median+Gaussian filter estimates the local
        chi² trend; channels with chi² > threshold_ratio * local_trend are
        downweighted exponentially as w = exp(-gamma * log_excess).

        Parameters
        ----------
        params : dict
            Parameter dict with 'sky_coeffs' and 'beam_coeffs' (full-sky or masked).
        n_iter : int
        sky_beam_reg : float, default 3e-3
            Regularisation for sky and beam divisions.
        joint_anderson_history : int, default 0
            Number of past iterates for Anderson acceleration on joint (sky, beam) vector.
            0 disables AA.
        joint_aa_start : int, default 2
            Number of plain steps before AA activation.
        joint_aa_damping : float, default 0.5
            AA mixing weight.
        joint_aa_ridge : float, default 1e-8
            AA Tikhonov regularisation.
        joint_initial_step : float or list, default 1.2
            Step size for plain joint step. If a list, performs one-time line search
            on first iteration to select the best value.
        joint_sky_initial_step, joint_beam_initial_step : float or list, optional
            Separate sky and beam step sizes. If either is a list, the first joint
            iteration tries the Cartesian product of candidate sky/beam scales and
            keeps the best accepted pair. Defaults to ``joint_initial_step``.
        joint_step_gain_factor : float, default 2.0
            Factor for adaptive step scaling; step_gain is multiplied by this when
            iterations stall or boosted when they succeed.
        beam_reg, sky_reg : float, optional
            Separate regularisation values for sky and beam divisions in the shared
            adjoint update. Defaults to ``sky_beam_reg`` for both.
        solve_every : dict, optional
            Cadence control: ``{'gains': n, 'rfi': m}`` solves gains every n steps,
            updates RFI weights every m steps. If omitted, defaults to
            ``{'gains': 4, 'rfi': 2}``. Set a cadence to 0 to disable that
            update, for example ``{'gains': 0, 'rfi': 0}``.
        eff_alpha : float, default 0.4
            EMA factor for efficiency tracking.
        target_reduced_chi2 : float, optional
            Stop when reduced chi-squared reaches this threshold.
        reduced_chi2_check_every : int, default 1
            Check reduced chi-squared every this many steps.
        subtract_static_sky : bool, default False
            Subtract cached static sky contribution from data before fitting.
        check_every : int, default 1
            Compare Anderson acceleration vs plain step every N iterations.
            Set to >1 to reuse the previous AA/plain decision without checking
            the loss on intervening steps. This saves evaluations, but those
            intervening speculative AA steps are not guaranteed to be monotonic.
        rfi_regularization : float, default 1.0
            (Deprecated; kept for backward compatibility.)
        rfi_regularization_power : float, default 2.0
            (Deprecated; kept for backward compatibility.)
        rfi_log_min_weight : float, default log(0.05)
            Minimum allowed channel weight in log space.
        rfi_log_max_weight : float, default 0.0
            Maximum allowed channel weight in log space (0 = weight 1.0).
        rfi_log_flagged_weight : float, default log(0.05)
            Weight assigned to initially flagged channels in log space.
        rfi_smooth_width_chans : int, default 17
            Width of local chi² baseline filter (median + Gaussian).
        rfi_log_threshold : float, default log(3.0)
            Threshold for RFI detection in log space: ``log(threshold_ratio)``.
            Channels with log(chi²) > local_baseline + rfi_log_threshold are downweighted.
        rfi_gamma : float, default 0.75
            Exponential decay rate: w = exp(-gamma * log_excess).
        rfi_alpha_down : float, default 0.20
            Asymmetric smoothing: slow downweighting (requires repeated evidence).
        rfi_alpha_up : float, default 0.75
            Asymmetric smoothing: fast upweighting/recovery.
        rfi_min_retention_per_update : float, default 0.8
            Minimum retention fraction per update (direct space, 0–1).
            Prevents a single RFI update from dropping a channel by more than ``1 - 0.8 = 0.2``.
        max_rfi_updates : int, optional
            Maximum number of RFI weight updates to perform. If None, updates
            continue throughout the fit. Consider ``max_rfi_updates=5`` to stop
            once the model stabilizes.
        verbose : bool
        """
        state = self.init_joint_sky_beam_dirty_state(
            params,
            sky_beam_reg=sky_beam_reg,
            joint_anderson_history=joint_anderson_history,
            joint_aa_start=joint_aa_start,
            joint_aa_damping=joint_aa_damping,
            joint_aa_ridge=joint_aa_ridge,
            joint_initial_step=joint_initial_step,
            joint_sky_initial_step=joint_sky_initial_step,
            joint_beam_initial_step=joint_beam_initial_step,
            joint_step_gain_factor=joint_step_gain_factor,
            beam_reg=beam_reg,
            sky_reg=sky_reg,
            solve_every=solve_every,
            eff_alpha=eff_alpha,
            target_reduced_chi2=target_reduced_chi2,
            reduced_chi2_check_every=reduced_chi2_check_every,
            check_every=check_every,
            rfi_regularization=rfi_regularization,
            rfi_regularization_power=rfi_regularization_power,
            rfi_log_min_weight=rfi_log_min_weight,
            rfi_log_max_weight=rfi_log_max_weight,
            rfi_log_flagged_weight=rfi_log_flagged_weight,
            rfi_smooth_width_chans=rfi_smooth_width_chans,
            rfi_log_threshold=rfi_log_threshold,
            rfi_gamma=rfi_gamma,
            rfi_alpha_down=rfi_alpha_down,
            rfi_alpha_up=rfi_alpha_up,
            rfi_min_retention_per_update=rfi_min_retention_per_update,
            max_rfi_updates=max_rfi_updates,
        )
        state.subtract_static_sky = subtract_static_sky
        state = self.run_joint_sky_beam_dirty_state(state, n_iter=n_iter, verbose=verbose, _stop_flag=_stop_flag)
        params_full = self._params_to_full_space(state.params, state.settings.get('params_input_full'))
        return params_full, float(state.loss)

    # --------------------------------------------------------------------- #
    # L-BFGS three-block alternating fit                                    #
    # --------------------------------------------------------------------- #

    def _build_lbfgs_solver(
        self, maxiter, history_size, tol, linesearch, precond_damping,
    ):
        """Build (and cache) the jaxopt.LBFGS solver, un-scaled grad, and
        diagonal-GN preconditioner.

        Built lazily on first call to fit_joint_sky_beam_lbfgs. Re-used on
        subsequent calls if the solver-shaping config is unchanged; otherwise
        rebuilt (forcing one re-JIT). _recompile_jit() also invalidates.
        """
        import jaxopt

        cfg = (int(maxiter), int(history_size), float(tol), str(linesearch),
               float(precond_damping))
        if (self._lbfgs_solver is not None
                and self._lbfgs_solver_cfg == cfg
                and self._lbfgs_grad_unscaled is not None
                and self._lbfgs_diag_gn_fn is not None):
            return (self._lbfgs_solver, self._lbfgs_grad_unscaled,
                    self._lbfgs_diag_gn_fn)

        def _loss_unscaled(p, gp, weights):
            full = {
                **gp,
                'sky_coeffs':  p['sky_coeffs'],
                'beam_coeffs': self._beam_coeffs_full(p['beam_coeffs']),
            }
            return self._jit_loss_variable_beam(full, weights)

        def _loss_scaled(p_s, gp, weights, scales):
            p = {k: v * scales[k] for k, v in p_s.items()}
            return _loss_unscaled(p, gp, weights)

        self._lbfgs_grad_unscaled = jax.jit(jax.grad(_loss_unscaled, argnums=0))
        self._lbfgs_diag_gn_fn = self._make_lbfgs_diag_gn_fn(precond_damping)
        self._lbfgs_solver = jaxopt.LBFGS(
            fun=_loss_scaled,
            maxiter=maxiter,
            tol=tol,
            history_size=history_size,
            linesearch=linesearch,
            jit=True,
        )
        self._lbfgs_solver_cfg = cfg
        return (self._lbfgs_solver, self._lbfgs_grad_unscaled,
                self._lbfgs_diag_gn_fn)

    def _make_lbfgs_diag_gn_fn(self, precond_damping=1e-2):
        """Build the jit'd Levenberg-Marquardt-damped diagonal-GN preconditioner.

        Returns ``f(sky_active, beam_full, log_amp, weights) -> {sky, beam scales}``
        where each scale is per-element ``1/sqrt(diag_eff)`` and
        ``diag_eff = max(diag(H_GN), λ · max(diag(H_GN)))``. The damping
        ``λ = precond_damping`` caps the scale dynamic range at ``1/sqrt(λ)``.

        Why damping is necessary: pure ``1/sqrt(diag)`` preconditioning amplifies
        low-curvature directions by sqrt(curvature_max / curvature_min) — for
        a sky with 10⁶ brightness dynamic range that's ~1000×, which over-runs
        weakly-constrained periphery pixels and high-order spectral modes,
        injecting oscillations into the basis coefficients. Damping at λ=1e-2
        caps amplification at 10× (sqrt(100)), giving real per-element
        preconditioning where the curvature is well-defined and graceful
        gradient-descent behavior where it isn't.

        Sky diagonal is exact in the variable-beam model:
            H_sky[p,m] = sum_{t,f} W_tf × |B_topo(t,p,f)|² × A_sky[f,m]²
        where ``W_tf = (sum_b weights) × exp(2·log_amp)``.

        Beam diagonal uses the same diagonal-only interpolation approximation
        as the dirty-map adjoint (drops cross-pixel coupling from bilinear
        interp), which matches what gets used downstream anyway:
            H_beam[bp,m] ≈ sum_{t,f, spix→bp} W_tf × w_interp² ×
                           |sky_spec(spix,f)|² × A_beam[f,m]²
        """
        # Pull in static fwd state (will be jitted in as constants).
        npix_beam_active = (
            int(self.beam_mask.sum()) if self.beam_mask is not None
            else int(self.fwd.npix_beam)
        )
        has_mask = self.beam_mask is not None
        if has_mask:
            beam_index_lookup = jnp.asarray(self.fwd._beam_index_lookup)
        interp_px_all  = jnp.asarray(self.fwd._interp_px_all)   # (T, 4, P_sky)
        interp_wgt_all = jnp.asarray(self.fwd._interp_wgt_all)  # (T, 4, P_sky)
        rot_matrices   = jnp.asarray(self.rot_matrices, dtype=DTYPE_R_JAX)
        # Geometry lives on the forward model's (node) grid.
        A_sky          = jnp.asarray(self.fwd.A_sky,     dtype=DTYPE_R_JAX)
        A_beam         = jnp.asarray(self.fwd.A_beam,    dtype=DTYPE_R_JAX)
        A_sky_pow      = A_sky  ** 2   # (F, M_sky)
        A_beam_pow     = A_beam ** 2   # (F, M_beam)
        ntime          = int(self.rot_matrices.shape[0])
        nfreq          = int(self.fwd.nfreq)
        nyq_maps = ((self._nyq_Mt ** 2, self._nyq_Mf ** 2)
                    if getattr(self, 'nyquist', None) is not None else None)
        LAMBDA_DAMP    = float(precond_damping)

        fwd = self.fwd  # capture for the closure

        def _diag_gn(sky_active, beam_full, log_amp, weights):
            # Common weight: sum baselines and absorb the |gain|² = exp(2·log_amp).
            W_tf = weights.sum(axis=2) * jnp.exp(2.0 * log_amp)   # (T, F)
            if nyq_maps is not None:
                # Native weights to node weights, through the squared maps
                # (drops cross terms between nodes: a diagonal approximation).
                W_tf = nyq_maps[0].T @ W_tf @ nyq_maps[1]

            # --- Sky diagonal (exact, fully analytical) ---
            beam_spec_h = fwd.beam_spec_horizon_from_coeffs_2d(beam_full, rot_matrices)
            P_sky = jnp.einsum('tf,tpf->pf', W_tf, jnp.abs(beam_spec_h) ** 2)
            diag_sky = P_sky @ A_sky_pow

            # --- Beam diagonal (scatter sky power through interp weights²) ---
            sky_spec = sky_active @ A_sky.T               # (P_sky, F)
            sky_pow  = jnp.abs(sky_spec) ** 2             # (P_sky, F)

            def scan_body(P_beam, t):
                px  = interp_px_all[t]                    # (4, P_sky)
                wgt = interp_wgt_all[t]                   # (4, P_sky)
                if has_mask:
                    px_active = beam_index_lookup[px]
                    valid = px_active >= 0
                    px_safe = jnp.where(valid, px_active, 0)
                    w_sq    = jnp.where(valid, wgt ** 2, 0.0)
                else:
                    px_safe = px
                    w_sq    = wgt ** 2
                # contrib[c, sp, f] = w_sq[c, sp] × sky_pow[sp, f] × W_tf[t, f]
                contrib = (
                    w_sq[:, :, None]
                    * sky_pow[None, :, :]
                    * W_tf[t, None, None, :]
                )
                return (
                    P_beam.at[px_safe.reshape(-1)].add(contrib.reshape(-1, nfreq)),
                    None,
                )

            P_beam_init = jnp.zeros((npix_beam_active, nfreq), dtype=DTYPE_R_JAX)
            P_beam, _ = jax.lax.scan(scan_body, P_beam_init, jnp.arange(ntime))
            diag_beam = P_beam @ A_beam_pow

            # Levenberg-Marquardt damping: diag_eff = max(diag, λ·max(diag)).
            # Caps the scale dynamic range at 1/sqrt(λ) to prevent oscillations
            # from over-amplifying weakly-constrained directions.
            sky_floor  = LAMBDA_DAMP * jnp.max(diag_sky)  + 1e-30
            beam_floor = LAMBDA_DAMP * jnp.max(diag_beam) + 1e-30
            sky_scale  = 1.0 / jnp.sqrt(jnp.maximum(diag_sky,  sky_floor))
            beam_scale = 1.0 / jnp.sqrt(jnp.maximum(diag_beam, beam_floor))
            return {'sky_coeffs': sky_scale, 'beam_coeffs': beam_scale}

        return jax.jit(_diag_gn)

    def _lbfgs_rfi_update(
        self, sky_coeffs, beam_coeffs, gain_params,
        smooth_width_chans, log_threshold, gamma,
        log_min_weight, log_max_weight,
        alpha_down, alpha_up, min_retention_per_update,
        n_passes=1,
    ):
        """Update self.log_ch_weights from the current model residual.

        Mirrors the RFI block inside fit_joint_sky_beam_dirty so users get the
        same local-chi² outlier detector at the same configuration.

        Parameters
        ----------
        n_passes : int, default 1
            Number of times to iterate the smoother on the *same* residual.
            The residual is computed once (one variable-beam sim) and reused;
            each pass only re-runs the cheap numpy filter. Equivalent to
            ``alpha_effective = 1 - (1 - alpha)^n_passes``. Useful when a
            persistent channel needs many α-down halvings to reach its
            ``rfi_log_min_weight`` floor — five passes at α_down=0.5 gives
            α_effective ≈ 0.97.
        """
        from newnucal.rfi import fit_channel_weights_local_chi2_exponential

        params_now = {
            'sky_coeffs':  sky_coeffs,
            'beam_coeffs': self._beam_coeffs_full(beam_coeffs),
            **gain_params,
        }
        rfi_resid_jax, _ = self._jit_rfi_residual_and_observed_power_variable_beam(params_now)
        rfi_resid = np.asarray(jax.device_get(rfi_resid_jax))

        for _ in range(max(int(n_passes), 1)):
            old_log = np.asarray(self.log_ch_weights)
            old_weights_f = np.exp(old_log[0, :] if old_log.ndim > 1 else old_log)

            new_weights_direct, _ = fit_channel_weights_local_chi2_exponential(
                residual=rfi_resid,
                inv_noise_var=self._inv_noise_var_np,
                visibility_weights=self._visibility_weights_np,
                old_weights=old_weights_f,
                prior_weights=None,
                min_weight=float(np.exp(log_min_weight)),
                max_weight=float(np.exp(log_max_weight)),
                smooth_width_chans=int(smooth_width_chans),
                threshold_ratio=float(np.exp(log_threshold)),
                gamma=float(gamma),
                alpha_down=float(alpha_down),
                alpha_up=float(alpha_up),
                max_drop_per_update=float(1.0 - min_retention_per_update),
            )
            new_log_weights = np.log(np.clip(new_weights_direct, 1e-30, 1.0))
            self.set_channel_weights(new_log_weights)

    def remove_degen(self, params, degen_params=None, which=('log_amp',),
                     gauge_modes: int = 3):
        """Move the degenerate modes of ``params`` to match ``degen_params``.

        Mirrors ``hera_cal.redcal.RedundantCalibrator.remove_degen``: applies a
        gauge transformation that replaces the values of the formally
        degenerate modes in ``params`` with those of ``degen_params``. Pass
        ``degen_params=None`` to project onto the canonical zero gauge.

        Supported degeneracies:

        ``'log_amp'`` (**visibility-preserving**)
            Per-frequency time-mean of ``log_amp`` is degenerate with beam
            normalization at that frequency. Shifts ``params['log_amp'][t,f]``
            by ``mean_t(degen.log_amp[*,f]) - mean_t(params.log_amp[*,f])``
            and scales ``beam_spec[pix,f]`` by the inverse, so the gain ×
            beam product (and therefore visibilities) is invariant. Safe in
            any context.

        ``'log_amp_sky'`` (**visibility-preserving for the smooth component**)
            Same degeneracy as ``'log_amp'`` but the compensating scale is
            applied to the *sky* spectra instead of the beam:
            ``log_amp[t,f] -> log_amp[t,f] + shift_s[f]`` and
            ``sky_spec[pix,f] -> sky_spec[pix,f] / exp(shift_s[f])``.
            Use this when the beam is frozen (cached-beam fitting): shifting
            amplitude into ``beam_coeffs`` would not reach the forward model,
            but the sky always does.  Re-pinning the gain gauge after each
            gain solve stops the sky x alpha / log_amp - ln(alpha) ratchet
            and parks the amplitude where a sky prior can judge it.

            Only the SMOOTH part of the shift is exchanged: ``shift_s`` is
            the projection of the per-channel shift onto the first
            ``gauge_modes`` sky-basis columns.  This is deliberate twice
            over: (i) only the smooth scale is a true gauge mode — ragged
            per-channel gain structure is data-constrained relative
            calibration and must stay in the gains; (ii) multiplying
            band-limited sky spectra by a ragged ``exp(-shift)`` leaves the
            basis span, so a per-channel exchange would NOT preserve
            visibilities.  Requires ``sky_coeffs`` in ``params``.

        ``'dec'`` (**visibility-preserving**, up to beam interpolation)
            Earth rotation keeps each sky pixel on a fixed declination, so
            its track crosses only topocentric beam pixels at that same
            declination. Any positive function h(δ) can therefore be moved
            between sky and beam, ``S_p -> S_p / h(δ_p)``,
            ``B_q -> B_q · h(δ_q)``, without changing a single visibility,
            for any set of times: Earth rotation breaks the sky/beam
            degeneracy only in hour angle. This projection picks h so that
            the beam matches the reference beam (``degen_params
            ['beam_coeffs']``, or the BeamModel's initial beam when
            ``degen_params`` is None) in a least-squares sense on each
            declination ring, weighted by how often sky tracks visit each
            beam pixel. h is frequency independent, so both sides stay
            exactly in their spectral bases. See :meth:`dec_gauge_scale`.
            Requires ``sky_coeffs`` and ``beam_coeffs``.

        ``'tip_tilt'`` (**gauge fix only — not visibility-preserving**)
            ``(t,f)``-mean of ``phi`` (one scalar per spatial axis) is a
            shallow direction in parameter space the optimizer drifts in when
            sky positions are held fixed. Shifts ``params['phi']`` so its
            ``(t,f)``-mean matches ``degen.phi``'s. Because the compensating
            transformation would require shifting sky pixel positions (which
            this code does not do), this is **only safe post-hoc** on a
            finalized fit, for comparison with truth. Opt in by passing
            ``which=('log_amp', 'tip_tilt')``.

        Parameters
        ----------
        params : dict
            Solution to gauge-shift. Must contain ``log_amp``, ``beam_coeffs``
            for ``'log_amp'`` projection and ``phi`` for ``'tip_tilt'``.
        degen_params : dict, optional
            Reference whose degenerate-mode values are filled into the result.
            Must contain the same keys consumed by the requested projections.
            ``None`` (default) means canonical zero gauge.
        which : tuple of str, default ``('log_amp',)``

        Returns
        -------
        dict
            New params with the degenerate modes shifted.
        """
        params = dict(params)

        if 'log_amp' in which:
            sol_log_amp = jnp.asarray(params['log_amp'], dtype=DTYPE_R_JAX)
            sol_mean = jnp.mean(sol_log_amp, axis=0)            # (nfreq,)
            if degen_params is not None:
                ref_mean = jnp.mean(
                    jnp.asarray(degen_params['log_amp'], dtype=DTYPE_R_JAX),
                    axis=0,
                )
            else:
                ref_mean = jnp.zeros_like(sol_mean)
            shift = ref_mean - sol_mean                         # (nfreq,)
            params['beam_coeffs'], params['log_amp'] = self._apply_log_amp_shift(
                params['beam_coeffs'], sol_log_amp, shift,
            )

        if 'log_amp_sky' in which:
            sol_log_amp = jnp.asarray(params['log_amp'], dtype=DTYPE_R_JAX)
            sol_mean = jnp.mean(sol_log_amp, axis=0)            # (nfreq,)
            if degen_params is not None:
                ref_mean = jnp.mean(
                    jnp.asarray(degen_params['log_amp'], dtype=DTYPE_R_JAX),
                    axis=0,
                )
            else:
                ref_mean = jnp.zeros_like(sol_mean)
            A_sky = jnp.array(self.A_sky, dtype=DTYPE_R_JAX)
            G = A_sky[:, :max(int(gauge_modes), 1)]             # (nfreq, k)
            shift = ref_mean - sol_mean                         # (nfreq,)
            shift_s = G @ (G.T @ shift)                         # smooth component
            sky = jnp.asarray(params['sky_coeffs'], dtype=DTYPE_R_JAX)
            # row-wise basis op: works for full-sky or active coefficients
            sky_spec = sky @ A_sky.T
            params['sky_coeffs'] = (sky_spec * jnp.exp(-shift_s)[None, :]) @ A_sky
            params['log_amp'] = sol_log_amp + shift_s[None, :]

        if 'dec' in which:
            if params.get('sky_coeffs') is None or params.get('beam_coeffs') is None:
                raise ValueError("'dec' gauge needs both sky_coeffs and beam_coeffs")
            ref_beam = None if degen_params is None else degen_params.get('beam_coeffs')
            h_sky, h_beam = self.dec_gauge_scale(params['beam_coeffs'], ref_beam)
            sky = jnp.asarray(params['sky_coeffs'], dtype=DTYPE_R_JAX)
            if sky.shape[0] != self._npix_full and self._pixel_indices is not None:
                h_sky = h_sky[np.asarray(self._pixel_indices)]
            params['sky_coeffs'] = sky / jnp.asarray(h_sky, dtype=DTYPE_R_JAX)[:, None]
            beam = jnp.asarray(params['beam_coeffs'], dtype=DTYPE_R_JAX)
            if self.beam_mask is not None and beam.shape[0] == int(self.beam_mask.sum()):
                h_beam = h_beam[np.asarray(self.fwd._beam_indices)]
            params['beam_coeffs'] = beam * jnp.asarray(h_beam, dtype=DTYPE_R_JAX)[:, None]

        if 'tip_tilt' in which:
            sol_phi = jnp.asarray(params['phi'], dtype=DTYPE_R_JAX)
            sol_mean_phi = jnp.mean(sol_phi, axis=(0, 2))       # (2,)
            if degen_params is not None:
                ref_mean_phi = jnp.mean(
                    jnp.asarray(degen_params['phi'], dtype=DTYPE_R_JAX),
                    axis=(0, 2),
                )
            else:
                ref_mean_phi = jnp.zeros_like(sol_mean_phi)
            shift_phi = ref_mean_phi - sol_mean_phi              # (2,)
            params['phi'] = sol_phi + shift_phi[None, :, None]

        return params

    # Backward-compatibility alias. Equivalent to ``remove_degen(params,
    # degen_params=None, which=which)``.
    def project_degeneracies(self, params, which=('log_amp',)):
        """Project onto canonical zero gauge — alias for
        ``remove_degen(params, degen_params=None, which=which)``."""
        return self.remove_degen(params, degen_params=None, which=which)

    def _apply_log_amp_shift(self, beam_coeffs, log_amp, shift):
        """Visibility-preserving gauge shift.

        ``log_amp[t,f] -> log_amp[t,f] + shift[f]``
        ``beam_spec[pix,f] -> beam_spec[pix,f] / exp(shift[f])``

        beam_coeffs may be active (masked) or full; we operate in full form
        and trim back if the input was active. Round-trips exactly through
        the orthonormal beam basis.
        """
        A_beam = jnp.array(self.beam_model.A, dtype=DTYPE_R_JAX)
        log_amp = jnp.asarray(log_amp, dtype=DTYPE_R_JAX)
        shift = jnp.asarray(shift, dtype=DTYPE_R_JAX)
        inv_scale_f = jnp.exp(-shift)                          # (nfreq,)

        was_masked = (
            self.beam_mask is not None
            and beam_coeffs.shape[0] == int(self.beam_mask.sum())
        )
        bc_full = self._beam_coeffs_full(beam_coeffs)
        beam_spec = bc_full @ A_beam.T
        beam_spec_new = beam_spec * inv_scale_f[None, :]
        bc_full_new = beam_spec_new @ A_beam

        if was_masked:
            bc_new = bc_full_new[self.fwd._beam_indices]
        else:
            bc_new = bc_full_new

        log_amp_new = log_amp + shift[None, :]
        return bc_new, log_amp_new

    # ------------------------------------------------------------------
    # Declination gauge (sky <-> beam exchange that Earth rotation can't break)
    # ------------------------------------------------------------------

    def _dec_gauge_geometry(self):
        """Declinations of sky and beam pixels, and beam-pixel visit weights.

        Cached; invalidated by :meth:`_recompile_jit` (mask/geometry changes).
        """
        if self._dec_gauge_geom is not None:
            return self._dec_gauge_geom
        eq = np.asarray(self.fwd._eq_coords_full, dtype=np.float64)   # (3, npix_full)
        dec_sky = np.arcsin(np.clip(eq[2], -1.0, 1.0))
        rings = np.unique(np.round(dec_sky, 10))
        # The celestial pole is fixed in the topocentric frame (to precession).
        pole = np.asarray(self.rot_matrices[0], dtype=np.float64) @ np.array([0.0, 0.0, 1.0])
        nside_b = int(self.beam_model.nside)
        npix_b = healpy.nside2npix(nside_b)
        vb = np.array(healpy.pix2vec(nside_b, np.arange(npix_b)))
        dec_beam = np.arcsin(np.clip(pole @ vb, -1.0, 1.0))
        # How much each beam pixel is used by the forward model: interpolation
        # weight times horizon, summed over every sky pixel and time.
        px = np.asarray(self.fwd._interp_px_all)                       # (T, 4, P)
        wgt = np.asarray(self.fwd._interp_wgt_all, dtype=np.float64)   # (T, 4, P)
        hor = np.asarray(self.fwd._horizon_all, dtype=np.float64)      # (T, P)
        visit = np.zeros(npix_b)
        np.add.at(visit, px.ravel(), (wgt * hor[:, None, :]).ravel())
        # Each beam pixel belongs to the sky ring of nearest declination.
        j = np.clip(np.searchsorted(rings, dec_beam), 1, len(rings) - 1)
        nearer_lo = (dec_beam - rings[j - 1]) < (rings[j] - dec_beam)
        ring_of_beam = np.where(nearer_lo, j - 1, j)
        self._dec_gauge_geom = dict(
            dec_sky=dec_sky, dec_beam=dec_beam, rings=rings,
            ring_of_beam=ring_of_beam, visit=visit,
        )
        return self._dec_gauge_geom

    def dec_gauge_scale(self, beam_coeffs, reference_beam=None, smooth_order=None, reg=0.0):
        """Declination profile h(δ) that brings ``beam_coeffs`` to the reference.

        The exchange ``S_p -> S_p / h(δ_p)``, ``B_q -> B_q h(δ_q)`` leaves all
        visibilities unchanged (see ``remove_degen(which=('dec',))``). On each
        sky declination ring r, h is the least-squares ratio

            h_r = (Σ_q v_q Σ_ν B_q(ν) R_q(ν) + μ)  /  (Σ_q v_q Σ_ν B_q(ν)² + μ)

        over the beam pixels q nearest that ring, with v_q the visit weight,
        B the beam and R the reference beam (default: the BeamModel's initial
        beam). h is linearly interpolated in δ between rings, so sky pixels
        (which lie on rings) and beam pixels see the same function.

        Parameters
        ----------
        beam_coeffs : array, full or active beam coefficients
        reference_beam : array, optional
            Full or active reference beam coefficients.
        smooth_order : int or None
            Degree of the Legendre polynomial in δ fitted to log h (weighted by
            each ring's beam power). The exchange preserves visibilities only
            to the extent h is smooth across a beam pixel, so ring-by-ring
            ratios (``None``) are exact only for a clean beam.
        reg : float
            Ridge toward h = 1, relative to the brightest ring's reference
            power: ``h_r = (num_r + μ) / (den_r + μ)``, ``μ = reg · max_r
            Σ v R²``. Pins h near 1 on rings the reference beam is faint on,
            where the data cannot constrain it; it also biases h there when
            the true profile differs from 1. Default 0 (exact ring ratios).

        Returns
        -------
        h_sky : ndarray, (npix_sky_full,)
        h_beam : ndarray, (npix_beam_full,)
        """
        g = self._dec_gauge_geometry()
        A_b = np.asarray(self.beam_model.A, dtype=np.float64)
        B = np.asarray(self._beam_coeffs_full(beam_coeffs), dtype=np.float64) @ A_b.T
        if reference_beam is None:
            ref = np.asarray(self.beam_model.coeffs, dtype=np.float64)
        else:
            ref = np.asarray(self._beam_coeffs_full(reference_beam), dtype=np.float64)
        R = ref @ A_b.T
        nr = len(g['rings'])
        num = np.bincount(g['ring_of_beam'], g['visit'] * np.sum(B * R, axis=1), minlength=nr)
        den = np.bincount(g['ring_of_beam'], g['visit'] * np.sum(B * B, axis=1), minlength=nr)
        ref_pow = np.bincount(g['ring_of_beam'], g['visit'] * np.sum(R * R, axis=1), minlength=nr)
        # Ridge toward h = 1: rings where the reference beam is faint barely
        # affect the visibilities and their ratio is noise; without the ridge a
        # near-zero ratio there divides those sky pixels by ~0.
        mu = reg * max(float(ref_pow.max()), 1e-300)
        ok = (den + mu) > 1e-12 * max(float((den + mu).max()), 1e-300)
        if not np.any(ok):
            return np.ones_like(g['dec_sky']), np.ones_like(g['dec_beam'])
        h_all = np.where(ok, (num + mu) / np.where(ok, den + mu, 1.0), 0.0)
        # A ring where the beam is anti-correlated with the reference (faint,
        # sidelobe or noise-dominated rings) has no positive rescaling; drop
        # it and interpolate h across it from its neighbours.
        ok &= h_all > 0
        if not np.any(ok):
            return np.ones_like(g['dec_sky']), np.ones_like(g['dec_beam'])
        d_r = g['rings'][ok]
        h_r = h_all[ok]
        if smooth_order is not None and ok.sum() > smooth_order + 1:
            # The exchange is exact only for h smooth on the scale of the beam
            # interpolation (a sky pixel's track samples beam pixels a fraction
            # of a beam pixel off its ring). Ratios on noisy rings are jagged,
            # so fit log h with a low-order polynomial in δ, weighted by den.
            c = np.polynomial.legendre.legfit(
                d_r / (np.pi / 2), np.log(h_r), smooth_order, w=np.sqrt(den[ok]))
            h_r = np.exp(np.polynomial.legendre.legval(d_r / (np.pi / 2), c))
        return np.interp(g['dec_sky'], d_r, h_r), np.interp(g['dec_beam'], d_r, h_r)

    def rotation_templates(self):
        """Phase-gradient pattern of a small rigid sky rotation, (3, ntime, 2, nfreq).

        Rotating the equatorial sky by a small vector Ω moves each topocentric
        direction ŝ by (R_t Ω) × ŝ. Near zenith that is a uniform shift
        ((R_t Ω) × ẑ)_xy, which the per-(t, ν) phase-gradient gains absorb as

            phi[t, :, f] = (2π ν_f / c) ((R_t Ω) × ẑ)_xy.

        Template k is that pattern for Ω = ê_k (radians, equatorial axes, k = 2
        the pole). The rotation is degenerate with the gains up to wide-field
        curvature and the beam's gradient: refitting gains absorbs 92-99% of
        the signal of a 0.25° rotation on hex-2/hex-3 test arrays. The pole
        template is constant in time, so an RA (clock/LST) offset of the sky
        is also indistinguishable from a constant east-west delay gradient.
        """
        R = np.asarray(self.rot_matrices_native, dtype=np.float64)       # (T, 3, 3)
        nu = np.asarray(self.freqs, dtype=np.float64)
        k = 2 * np.pi * nu / C
        out = np.zeros((3, R.shape[0], 2, nu.size))
        for a in range(3):
            w = R[:, :, a]                                               # R_t ê_a
            wz = np.stack([w[:, 1], -w[:, 0]], axis=1)                   # (w × ẑ)_xy
            out[a] = wz[:, :, None] * k[None, None, :]
        return out

    def rotation_gauge(self, phi, reference_phi=None, weights=None):
        """Fit and remove the sky-rotation component of the phase-gradient gains.

        Parameters
        ----------
        phi : array (ntime, 2, nfreq)
            Phase-gradient gains.
        reference_phi : array, optional
            Gains whose rotation component is kept (default zero), e.g. gains
            from a fit against a sky model with trusted positions.
        weights : array (ntime, nfreq), optional
            Weights per (t, ν) for the least-squares fit (default uniform).

        Returns
        -------
        omega : ndarray (3,)
            Rotation (radians, equatorial axes; [2] about the pole) that
            ``phi - reference_phi`` contains.
        phi_pinned : ndarray (ntime, 2, nfreq)
            ``phi`` with that rotation removed.

        This changes the gains only, so on its own it is not a degenerate
        move: the model visibilities change by the rotation the gains were
        absorbing. Use it as a diagnostic (``omega`` is how far the absolute
        sky position has drifted) or to project the rotation out of gain
        updates. To move along the degeneracy, preserving visibilities to the
        rotation's small non-degenerate residual, use ``apply_rotation_gauge``.
        """
        phi = np.asarray(phi, dtype=np.float64)
        d = phi if reference_phi is None else phi - np.asarray(reference_phi, dtype=np.float64)
        T = self.rotation_templates()
        if T.shape[1:] != phi.shape:
            raise ValueError(f"phi shape {phi.shape} does not match templates {T.shape[1:]}")
        w = np.ones((phi.shape[0], phi.shape[2])) if weights is None else np.asarray(weights, float)
        W = w[:, None, :]
        G = np.einsum('atxf,btxf->ab', T * W, T)
        rhs = np.einsum('atxf,txf->a', T * W, d)
        omega = np.linalg.lstsq(G, rhs, rcond=None)[0]
        return omega, phi - np.einsum('a,atxf->txf', omega, T)

    def apply_rotation_gauge(self, phi, reference_phi=None, weights=None):
        """Move the sky-rotation component of the gains into the geometry.

        Fits Ω as ``rotation_gauge`` does, removes it from ``phi`` and rotates
        the model's sky frame by the same Ω (R_t → R_t Rot(Ω), exact on the
        sky side: no HEALPix resampling). The two halves cancel in the model
        visibilities except for the rotation's non-degenerate residual
        (wide-field curvature and the beam gradient), which is the data's own
        information about absolute position.

        The cumulative rotation is kept in ``self.sky_rotation`` (rotation
        vector, radians, equatorial axes): the fitted sky coefficients are in
        a frame rotated by it relative to the input rotation matrices. The
        time geometry and jitted functions are rebuilt, and a cached static
        sky contribution is discarded (call ``cache_static_sky_coeffs``
        again).

        Returns ``(omega, phi_pinned)``; refit gains and sky as usual after.
        """
        from scipy.spatial.transform import Rotation
        omega, phi_pinned = self.rotation_gauge(phi, reference_phi, weights)
        Rot = Rotation.from_rotvec(omega).as_matrix()
        prev = Rotation.from_rotvec(getattr(self, 'sky_rotation', np.zeros(3)))
        self.sky_rotation = (prev * Rotation.from_rotvec(omega)).as_rotvec()
        Rj = jnp.array(Rot, dtype=DTYPE_R_JAX)
        self.rot_matrices_native = self.rot_matrices_native @ Rj
        # With a Nyquist node grid rot_matrices is a row subset of the native
        # matrices, so right-multiplying it directly keeps the two consistent.
        self.rot_matrices = self.rot_matrices @ Rj
        self.fwd.precompute_time_geometry(self.rot_matrices)
        self._cached_static_vis = None
        self._static_sky_cached = False
        self._recompile_jit()
        return omega, phi_pinned

    # ------------------------------------------------------------------
    # Joint sky+beam Gauss-Newton (Levenberg-Marquardt) with CG inner solves
    # ------------------------------------------------------------------

    def _build_gn_step(self):
        """Jit'd LM step: linearise the sky+beam model once, solve the damped
        normal equations by preconditioned CG, return the update."""
        from jax.scipy.sparse.linalg import cg as _cg

        gain_keys = self._GAIN_PARAM_KEYS
        bls2 = self.bls[:, :2]

        def model_w(x, gp, sqw):
            # Gains come from x when they are being fitted jointly, else gp.
            g = {k: x[k] if k in x else gp[k] for k in gain_keys}
            bfull = self._beam_coeffs_full(x['beam_coeffs'])
            vis = self._var_beam_sim_fn(x['sky_coeffs'], bfull, self.rot_matrices)
            return sqw * apply_gains(vis, g['log_amp'], g['phase'], g['phi'], self.bls)

        def step(x, gp, weights, diag, lam, tol, maxiter, gain_floor, prior_w, prior_ref,
                 smooth_w, nb, nb_ok, sky_w, sky_ref, project=False):
            # roughness Σ_edges w_s (Δ(beam - ref))²: gradient/Hessian action
            def lap(v):                                   # (npix, nmodes)
                dv = (v[:, None, :] - v[nb]) * nb_ok[:, :, None]
                return 2.0 * smooth_w * dv.sum(axis=1)
            sqw = jnp.sqrt(weights)
            f = lambda xx: model_w(xx, gp, sqw)
            m0, vjp_fn = jax.vjp(f, x)
            _, jvp_fn = jax.linearize(f, x)
            if project:
                # Variable projection (Kaufman): the gains are re-solved after
                # every step, so remove from the model derivative and the
                # residual their span at each (t, ν): ∂m/∂log_amp = m,
                # ∂m/∂phase = i m, ∂m/∂phi_x,y = i b_x,y m (real parameters,
                # real inner product Re<a, b>). J_vp = P⊥ J.
                G = jnp.stack([m0, 1j * m0, 1j * bls2[:, 0] * m0, 1j * bls2[:, 1] * m0])
                gram = jnp.einsum('ktfb,ltfb->tfkl', jnp.conj(G), G).real
                eps = 1e-12 * jnp.trace(gram, axis1=2, axis2=3)[..., None, None] + 1e-300
                gram_inv = jnp.linalg.inv(gram + eps * jnp.eye(4))
                def perp(v):
                    c = jnp.einsum('tfkl,tfl->tfk', gram_inv,
                                   jnp.einsum('ktfb,tfb->tfk', jnp.conj(G), v).real)
                    return v - jnp.einsum('tfk,ktfb->tfb', c, G)
            else:
                perp = lambda v: v
            # vjp at a real primal with complex cotangent c returns Re(J^T c);
            # the adjoint Re(J^H c) is therefore vjp(conj(c)) (as in fit_sky_cg).
            # P⊥ is a real-orthogonal projector, so (P⊥ J)^T (P⊥ J) = J^T P⊥ J.
            adj = lambda c: vjp_fn(jnp.conj(perp(c)))[0]
            b = adj(sqw * self.data - m0)
            # Tikhonov beam prior Σ w (beam - ref)²: gradient and curvature.
            b = dict(b, beam_coeffs=b['beam_coeffs'] - prior_w * (x['beam_coeffs'] - prior_ref)
                     - lap(x['beam_coeffs'] - prior_ref),
                     sky_coeffs=b['sky_coeffs'] - sky_w * (x['sky_coeffs'] - sky_ref))
            if 'log_amp' in x:
                # Exact Gauss-Newton diagonal for the gain parameters:
                # d m / d log_amp = d m / d(i phase) = m, d m / d phi_x = i b_x m.
                p = jnp.abs(m0) ** 2                                   # (T, F, B)
                d_amp = p.sum(axis=2)
                d_phi = jnp.einsum('tfb,bx->txf', p, bls2 ** 2)
                fl = lambda d: jnp.maximum(d, gain_floor * jnp.max(d) + 1e-30)
                diag = dict(diag, log_amp=fl(d_amp), phase=fl(d_amp), phi=fl(d_phi))

            def normal(d):
                out = adj(jvp_fn(d))
                out = dict(out, beam_coeffs=out['beam_coeffs'] + prior_w * d['beam_coeffs']
                           + lap(d['beam_coeffs']),
                           sky_coeffs=out['sky_coeffs'] + sky_w * d['sky_coeffs'])
                return jax.tree.map(lambda o, dd, dg: o + lam * dg * dd, out, d, diag)

            precond = lambda v: jax.tree.map(lambda vv, dg: vv / ((1.0 + lam) * dg), v, diag)
            x0 = jax.tree.map(jnp.zeros_like, x)
            delta, _ = _cg(normal, b, x0=x0, tol=tol, maxiter=maxiter, M=precond)
            return delta

        return jax.jit(step, static_argnames=('maxiter', 'project'))

    def sky_prior_weight(self, sky_ref, frac_error, floor=1e-3):
        """Wiener weights for ``fit_joint_sky_beam_gn(sky_prior_weight=...)``.

        Models the reference sky's error as independent per coefficient with
        standard deviation ``frac_error * |sky_ref|`` (floored at ``floor``
        times the largest |sky_ref|, so empty pixels still get a finite
        prior) and returns 1 / variance on the active sky coefficients.

        This is the correct weight when the loss is a χ², i.e. the noise has
        been set with :meth:`set_noise_sigma` (or ``set_inv_noise_var``). With
        the default unit noise variance, multiply by the per-visibility noise
        variance E|n|².

        Without a sky prior the weakly measured sky directions fit the noise
        (hex-3, noise power 1e-4 of the signal: sky several times wrong even
        with a smooth beam); with this prior they stay at the reference.

        Parameters
        ----------
        sky_ref : array, full or active sky coefficients
        frac_error : float or array broadcastable to sky_ref
            Fractional rms error of the reference.
        floor : float
            Minimum |sky_ref| as a fraction of its maximum.
        """
        ref = np.abs(np.asarray(self._ensure_sky_is_active(np.asarray(sky_ref)), dtype=DTYPE_R_NPY))
        sd = np.asarray(frac_error, dtype=DTYPE_R_NPY) * np.maximum(ref, floor * ref.max())
        if np.any(sd <= 0):
            raise ValueError("frac_error must be positive")
        return 1.0 / sd ** 2

    def fit_joint_sky_beam_gn(
        self,
        params,
        n_outer: int = 10,
        cg_maxiter: int = 40,
        cg_tol: float = 1e-6,
        lm_lambda: float = 1e-2,
        lm_up: float = 4.0,
        lm_down: float = 3.0,
        max_retries: int = 5,
        precond_damping: float = 1e-4,
        gains: str = 'joint',
        rtol: float = 0.0,
        beam_prior_weight=0.0,
        beam_prior_ref=None,
        beam_smooth_weight: float = 0.0,
        sky_prior_weight=0.0,
        sky_prior_ref=None,
        verbose: bool = False,
    ):
        """Joint sky+beam(+gain) Levenberg-Marquardt with CG inner solves.

        The model is bilinear in (sky, beam). Alternating sky/beam updates
        converge at a rate set by the angle between the two Jacobians, which
        is zero along the declination gauge and small along the spectral
        sky/beam exchange, so they zig-zag across these valleys. A
        Gauss-Newton step solves for the coupled update

            (Re J^H J + λ D) δ = Re J^H r,     J = ∂(√w · g · V)/∂x

        by preconditioned CG (one JVP + one VJP per CG iteration on a single
        linearisation), with D the diagonal Gauss-Newton curvature (also the
        CG preconditioner). λ adapts (Levenberg-Marquardt): divided by
        ``lm_down`` after an accepted step, multiplied by ``lm_up`` and the
        step re-solved after a rejected one. The damping also bounds motion
        along exact null directions (declination gauge, per-channel scale
        exchanges). Pin those afterwards with :meth:`remove_degen` (e.g.
        ``which=('log_amp', 'dec')``); re-pinning inside the loop does not
        work, because the declination exchange is exact only up to beam
        interpolation, which costs more than the loss at convergence.

        Gains (``gains``):

        ``'joint'`` (default)
            x = (sky, beam, log_amp, phase, phi): gains are linearised with
            the rest. Recommended: the per-(t, f) gain degeneracies trade
            against sky and beam directions (amplitude against per-channel
            scale, phase gradient against apparent position), so alternating
            gain and sky/beam blocks stalls at a loss floor (~3e-3 of the data
            power in closed-loop tests) even with exact least-squares gain
            solves (``gain_refine_iters``).
        ``'closed_form'``
            Gains held inside a step and re-solved with
            :meth:`fit_gains_linear_variable_beam` after each accepted step.
            The step ignores that the gains will move, and gains solved at a
            wrong sky absorb its error: with the beam well constrained
            (hex-3, beam pinned, sky started 30% wrong) the sky goes 8x wrong
            and the loss stalls at 8e-4 of the data power. Prefer
            ``'projected'``.
        ``'projected'``
            Variable projection (Kaufman): gains re-solved in closed form at
            every trial point, and the step uses P⊥ J, the sky/beam Jacobian
            with the span of the four per-(t, ν) gain directions (m, i m,
            i b_x m, i b_y m) projected out, against the projected residual.
            Matches ``'joint'`` in the closed-loop tests (sky error 7.6% vs
            7.5% from a 30% start) without gain parameters in the CG.
            Not faster: at hex-3, 64 freqs, 24 times (6144 gain parameters)
            a step costs ~20% less than ``'joint'`` but converges slower
            (25 steps: loss/power 1.0e-9 in 306 s vs 2.9e-10 in 368 s).
            Use it as the safe replacement for ``'closed_form'``.
        ``'fixed'``
            Gains held at their input values.

        Weights (channel/RFI/noise) are fixed for the whole call.

        Parameters
        ----------
        params : dict with sky_coeffs, beam_coeffs, log_amp, phase, phi
        n_outer : int
            Maximum number of LM steps.
        cg_maxiter, cg_tol : CG controls per step.
        lm_lambda : initial damping, relative to D.
        lm_up, lm_down : damping multipliers on rejection / acceptance.
        max_retries : rejected re-solves allowed per step before stopping.
        precond_damping : floor of D relative to its maximum (as in the
            L-BFGS preconditioner); keeps D invertible on unconstrained pixels.
        gains : {'joint', 'closed_form', 'projected', 'fixed'}
        rtol : stop when an accepted step lowers the loss by less than
            ``rtol`` of its current value.
        beam_prior_weight : float or array broadcastable to the (active)
            beam coefficients, default 0
            Adds the Tikhonov term Σ w (beam - beam_prior_ref)² to the loss
            (in the loss's units: w is an inverse variance per coefficient).
            The beam has far more pixel coefficients than small data sets
            constrain; without a prior the beam absorbs sky error along the
            null space (hex-3, nside-8 sky, nside-32 beam, 12 times: loss
            1e-8 of the data power with the sky error unchanged from a 30%
            start and the beam 50-80% wrong).
        beam_prior_ref : full beam coefficients, optional
            Prior mean; default the starting beam.
        beam_smooth_weight : float, default 0
            Adds the roughness term w_s Σ_(i,j) (Δ_i - Δ_j)², Δ = beam -
            beam_prior_ref, over ordered pairs of neighbouring active HEALPix
            beam pixels (each edge counted twice), per spectral mode.
            Penalises pixel-scale beam structure, the null space through
            which a free pixel beam absorbs sky error, while leaving smooth
            beam changes nearly free.
        sky_prior_weight : float or array broadcastable to the (active) sky
            coefficients, default 0
            Adds Σ w (sky - sky_prior_ref)². Most sky directions are barely
            measured (hex-3, 12 times: 82% of a 30% per-pixel sky error lies
            where the singular values are < 1e-3 of the largest); there
            small beam errors are amplified into large sky errors, and the
            prior holds them at the reference instead.
        sky_prior_ref : sky coefficients (full or active), optional
            Prior mean; default the starting sky.

        Returns
        -------
        params_full : dict
            Sky and beam in full (un-masked) form; gains as fitted.
        loss : float
            Final weighted loss, including the beam prior term. The per-step history (loss, λ, wall time)
            is in ``self.last_gn_history``.
        """
        import time as _time

        if gains not in ('joint', 'closed_form', 'projected', 'fixed'):
            raise ValueError(
                f"gains must be 'joint', 'closed_form', 'projected' or 'fixed', got {gains!r}")
        if getattr(self, '_gn_step_fn', None) is None:
            self._gn_step_fn = self._build_gn_step()
        if (getattr(self, '_gn_diag_fn', None) is None
                or getattr(self, '_gn_diag_damping', None) != precond_damping):
            self._gn_diag_fn = self._make_lbfgs_diag_gn_fn(precond_damping)
            self._gn_diag_damping = precond_damping

        params_in_sky_full = params.get('sky_coeffs')
        sky = jnp.asarray(self._ensure_sky_is_active(params['sky_coeffs']), dtype=DTYPE_R_JAX)
        beam_full = self._beam_coeffs_full(params['beam_coeffs'])
        beam = beam_full[self.fwd._beam_indices] if self.beam_mask is not None else beam_full
        x = {'sky_coeffs': sky, 'beam_coeffs': jnp.asarray(beam, dtype=DTYPE_R_JAX)}
        gp = {k: jnp.asarray(params[k], dtype=DTYPE_R_JAX) for k in self._GAIN_PARAM_KEYS}
        weights = self._effective_weights()
        floor = DTYPE_R_JAX(precond_damping)
        ref_full = beam_full if beam_prior_ref is None else jnp.asarray(beam_prior_ref, dtype=DTYPE_R_JAX)
        prior_ref = ref_full[self.fwd._beam_indices] if self.beam_mask is not None else ref_full
        prior_w = jnp.broadcast_to(jnp.asarray(beam_prior_weight, dtype=DTYPE_R_JAX),
                                   x['beam_coeffs'].shape)

        bidx = (np.asarray(self.fwd._beam_indices) if self.beam_mask is not None
                else np.arange(beam_full.shape[0]))
        nside_b = healpy.npix2nside(beam_full.shape[0])
        nb_full = healpy.get_all_neighbours(nside_b, bidx).T          # (n_active, 8), -1 = none
        lookup = -np.ones(beam_full.shape[0], dtype=np.int64)
        lookup[bidx] = np.arange(bidx.size)
        nb_act = np.where(nb_full >= 0, lookup[np.maximum(nb_full, 0)], -1)
        nb_ok = jnp.asarray(nb_act >= 0, dtype=DTYPE_R_JAX)
        nb = jnp.asarray(np.maximum(nb_act, 0), dtype=jnp.int32)
        smooth_w = DTYPE_R_JAX(beam_smooth_weight)
        n_nb = jnp.sum(nb_ok, axis=1)[:, None]
        sky_ref = (x['sky_coeffs'] if sky_prior_ref is None else
                   jnp.asarray(self._ensure_sky_is_active(sky_prior_ref), dtype=DTYPE_R_JAX))
        sky_w = jnp.broadcast_to(jnp.asarray(sky_prior_weight, dtype=DTYPE_R_JAX),
                                 x['sky_coeffs'].shape)

        def prior_of(xx):
            dlt = xx['beam_coeffs'] - prior_ref
            rough = jnp.sum(((dlt[:, None, :] - dlt[nb]) * nb_ok[:, :, None]) ** 2)
            return float(jnp.sum(prior_w * dlt ** 2) + smooth_w * rough
                         + jnp.sum(sky_w * (xx['sky_coeffs'] - sky_ref) ** 2))

        def loss_of(xx, g):
            g = {k: xx.get(k, g[k]) for k in self._GAIN_PARAM_KEYS}
            return float(self._jit_loss_variable_beam(
                {'sky_coeffs': xx['sky_coeffs'],
                 'beam_coeffs': self._beam_coeffs_full(xx['beam_coeffs']), **g},
                weights)) + prior_of(xx)

        if gains in ('closed_form', 'projected'):
            gp, loss_cf = self.fit_gains_linear_variable_beam(x['sky_coeffs'], x['beam_coeffs'])
        if gains == 'joint':
            x.update(gp)
        loss = loss_of(x, gp)
        if gains == 'projected':
            print_mismatch = abs(float(loss_cf) + prior_of(x) - loss) > 1e-6 * max(loss, 1e-300)
            if print_mismatch and verbose:
                print(f"  [gn] closed-form loss {float(loss_cf):.6e} != model loss {loss:.6e}")
            loss = float(loss_cf) + prior_of(x)
        lam = float(lm_lambda)
        t0 = _time.perf_counter()
        history = [dict(step=0, loss=loss, lam=lam, t=0.0, accepted=True)]
        if verbose:
            print(f"  [gn 000]: loss={loss:.6e}")

        for outer in range(1, n_outer + 1):
            la = x.get('log_amp', gp['log_amp'])
            scales = self._gn_diag_fn(x['sky_coeffs'], self._beam_coeffs_full(x['beam_coeffs']),
                                      la, weights)
            diag = {'sky_coeffs': 1.0 / scales['sky_coeffs'] ** 2 + sky_w,
                    'beam_coeffs': 1.0 / scales['beam_coeffs'] ** 2 + prior_w
                                   + 2.0 * smooth_w * n_nb}
            accepted = False
            for _ in range(max_retries + 1):
                delta = self._gn_step_fn(x, gp, weights, diag,
                                         DTYPE_R_JAX(lam), DTYPE_R_JAX(cg_tol),
                                         maxiter=int(cg_maxiter), gain_floor=floor,
                                         prior_w=prior_w, prior_ref=prior_ref,
                                         smooth_w=smooth_w, nb=nb, nb_ok=nb_ok,
                                         sky_w=sky_w, sky_ref=sky_ref,
                                         project=(gains == 'projected'))
                x_new = jax.tree.map(lambda a, d: a + d, x, delta)
                if gains == 'projected':
                    # variable-projection objective: gains re-solved at x_new
                    gp_new, loss_new = self.fit_gains_linear_variable_beam(
                        x_new['sky_coeffs'], x_new['beam_coeffs'])
                    loss_new = float(loss_new) + prior_of(x_new)
                else:
                    loss_new = loss_of(x_new, gp)
                if np.isfinite(loss_new) and loss_new < loss:
                    accepted = True
                    lam = max(lam / lm_down, 1e-12)
                    break
                lam *= lm_up
            if not accepted:
                history.append(dict(step=outer, loss=loss, lam=lam,
                                    t=_time.perf_counter() - t0, accepted=False))
                if verbose:
                    print(f"  [gn {outer:03d}]: no decrease after {max_retries} retries; stopping")
                break
            drop = loss - loss_new
            x, loss = x_new, loss_new
            if gains == 'closed_form':
                gp, loss = self.fit_gains_linear_variable_beam(x['sky_coeffs'], x['beam_coeffs'])
                loss = float(loss) + prior_of(x)
            elif gains == 'projected':
                gp = gp_new
            history.append(dict(step=outer, loss=loss, lam=lam,
                                t=_time.perf_counter() - t0, accepted=True))
            if verbose:
                print(f"  [gn {outer:03d}]: loss={loss:.6e}  lam={lam:.2e}  "
                      f"t={history[-1]['t']:.1f}s")
            if rtol > 0 and drop < rtol * loss:
                break

        self.last_gn_history = history
        gp = {k: x.get(k, gp[k]) for k in self._GAIN_PARAM_KEYS}
        beam_full_out = self._beam_coeffs_full(x['beam_coeffs'])
        final = {'sky_coeffs': x['sky_coeffs'], 'beam_coeffs': beam_full_out,
                 'log_ch_weights': self.log_ch_weights, **gp}
        params_full = self._params_to_full_space(final, {'sky_coeffs': params_in_sky_full})
        params_full['beam_coeffs'] = beam_full_out
        return params_full, float(loss)

    def fit_joint_sky_beam_gn_continuation(self, params, smooth_schedule, **kwargs):
        """Run :meth:`fit_joint_sky_beam_gn` with a decreasing beam-smoothness weight.

        A strongly smoothed beam cannot absorb sky error, so the early
        stages move the sky; later stages relax the beam towards the
        target weight without dragging the sky back. In closed-loop tests
        (hex-3, 12 times, sky started 30% wrong) 60 steps at
        ``beam_smooth_weight = power/beam.size`` left a 47% sky error,
        while the same 60 steps as 100x, 10x, 1x that weight (20 each)
        reached 3.8%, in the same wall time. With noise (noise power 1e-4
        of signal) it gives no gain: the sky error is then set by noise and
        the sky prior (30% direct vs 36% continuation with the Wiener
        prior), not by convergence.

        Parameters
        ----------
        params : dict, as for :meth:`fit_joint_sky_beam_gn`.
        smooth_schedule : sequence of (beam_smooth_weight, n_outer) pairs,
            run in order; the last weight is the one the fit targets.
        **kwargs : passed to every stage (not ``beam_smooth_weight`` or
            ``n_outer``).

        Returns
        -------
        params_full, loss : from the last stage, so the loss includes the
            smoothness term at the last weight.
        ``self.last_gn_history`` holds the concatenated stage histories,
        each entry with a ``stage`` index.
        """
        if not smooth_schedule:
            raise ValueError("smooth_schedule must be non-empty")
        for key in ('beam_smooth_weight', 'n_outer'):
            if key in kwargs:
                raise TypeError(f"{key} is set by smooth_schedule")
        history = []
        out, loss = params, None
        for stage, (w, n) in enumerate(smooth_schedule):
            out, loss = self.fit_joint_sky_beam_gn(
                out, n_outer=int(n), beam_smooth_weight=w, **kwargs)
            history += [dict(h, stage=stage) for h in self.last_gn_history]
        self.last_gn_history = history
        return out, loss

    def fit_joint_sky_beam_lbfgs(
        self,
        params,
        n_outer: int = 5,
        lbfgs_maxiter: int = 80,
        lbfgs_history_size: int = 30,
        lbfgs_tol: float = 1e-12,
        lbfgs_linesearch: str = 'backtracking',
        solve_every: dict | None = None,
        rfi_smooth_width_chans: int = 17,
        rfi_log_threshold: float = np.log(3.0),
        rfi_gamma: float = 0.75,
        rfi_log_min_weight: float = np.log(0.05),
        rfi_log_max_weight: float = 0.0,
        rfi_alpha_down: float = 0.20,
        rfi_alpha_up: float = 0.75,
        rfi_min_retention_per_update: float = 0.8,
        rfi_passes_per_outer: int = 1,
        precond_damping: float = 1e-2,
        verbose: bool = False,
        verbose_exclude_chans=None,
    ):
        """Three-block alternating fit: closed-form gains, RFI weights, L-BFGS sky+beam.

        Drops gains out of the quasi-Newton stack so the sky/beam subproblem
        is well-conditioned (gain Hessian entries are orders of magnitude
        larger than sky/beam entries and otherwise poison the L-BFGS curvature).

        The L-BFGS solver and gradient are cached on the calibrator after the
        first call; repeated calls with the same ``lbfgs_*`` config do not
        recompile. ``_recompile_jit()`` (called by mask changes etc.) invalidates
        the cache.

        Parameters
        ----------
        params : dict
            Must contain ``sky_coeffs``, ``beam_coeffs``, ``log_amp``, ``phase``,
            ``phi``; ``log_ch_weights`` optional (defaults to current cal state).
        n_outer : int, default 5
            Number of outer alternating iterations.
        lbfgs_maxiter : int, default 80
            Max inner L-BFGS iterations per outer.
        lbfgs_history_size : int, default 30
            L-BFGS history length.
        lbfgs_tol : float, default 1e-12
            L-BFGS gradient-norm tolerance.
        lbfgs_linesearch : str, default 'backtracking'
            Passed through to ``jaxopt.LBFGS``.
        solve_every : dict, optional
            ``{'gains': n, 'rfi': m}`` (default ``{'gains': 1, 'rfi': 1}``).
            ``n=0`` disables that block.
        rfi_* : RFI detector parameters; same semantics as fit_joint_sky_beam_dirty.
        rfi_passes_per_outer : int, default 1
            Number of times to iterate the RFI smoother per outer iteration,
            sharing one residual. Equivalent to using
            ``alpha_effective = 1 - (1 - alpha_down)^N`` for downweighting.
            Set to 3-5 for fast convergence on persistent RFI; the cost is
            5 numpy filter passes vs. one (no extra forward sims).
        precond_damping : float, default 1e-2
            Levenberg-Marquardt damping for the diagonal-GN preconditioner.
            Caps the per-element scale dynamic range at ``1/sqrt(damping)`` —
            with default 1e-2 the spread is ~10×. Larger values are more
            conservative (closer to gradient descent); smaller values give
            more aggressive Newton-style preconditioning but risk oscillation
            in weakly-constrained directions.
        verbose_exclude_chans : iterable of int, optional
            If provided, the verbose chi² is computed by
            :meth:`calc_reduced_chi2_excluding_chans` (radiometric σ, named
            channels dropped) rather than the soft-weighted
            :meth:`calc_reduced_chi2`. Use ``[rfi_ch]`` to match the
            ``ext_chi2`` convention so values line up across stages.
        verbose : bool, default False

        Returns
        -------
        params_full : dict
            Sky and beam in full (un-masked) form; gains and log_ch_weights as-is.
        loss : float
            Final noise-weighted chi² (``cal.calc_loss``).
        """
        solve_every = dict(solve_every or {'gains': 1, 'rfi': 1})

        solver, _grad_fn, diag_gn_fn = self._build_lbfgs_solver(
            lbfgs_maxiter, lbfgs_history_size, lbfgs_tol, lbfgs_linesearch,
            precond_damping,
        )

        # Sync RFI weights from input params (if provided) into cal state.
        params_in_sky_full = params.get('sky_coeffs')
        if params.get('log_ch_weights') is not None:
            self.set_channel_weights(np.asarray(params['log_ch_weights']))

        # Working state: sky active, beam active (masked if applicable).
        sky_coeffs = self._ensure_sky_is_active(params['sky_coeffs'])
        beam_full = self._beam_coeffs_full(params.get('beam_coeffs'))
        if self.beam_mask is not None:
            beam_coeffs = beam_full[self.fwd._beam_indices]
        else:
            beam_coeffs = beam_full
        gain_params = {k: jnp.asarray(params[k]) for k in self._GAIN_PARAM_KEYS}

        if verbose:
            params_now = {
                'sky_coeffs':  sky_coeffs,
                'beam_coeffs': self._beam_coeffs_full(beam_coeffs),
                **gain_params,
            }
            entry_loss = float(self.calc_loss(params_now, explicit_beam=True))
            if verbose_exclude_chans is not None:
                entry_chi2 = self.calc_reduced_chi2_excluding_chans(
                    params_now,
                    exclude_chans=verbose_exclude_chans,
                    explicit_beam=True,
                )
                print(f"  [lbfgs handoff]:                    "
                      f"loss={entry_loss:.4e}  ext_chi2={entry_chi2:.4e}")
            else:
                entry_chi2 = self.calc_reduced_chi2(params_now, explicit_beam=True)
                print(f"  [lbfgs handoff]:                    "
                      f"loss={entry_loss:.4e}  red_chi2={entry_chi2:.4e}")

        for outer in range(n_outer):
            # 1. Closed-form gains
            if solve_every.get('gains', 0) and outer % solve_every['gains'] == 0:
                gain_params, _ = self.fit_gains_linear_variable_beam(sky_coeffs, beam_coeffs)

            # 2. RFI weights
            if solve_every.get('rfi', 0) and outer % solve_every['rfi'] == 0:
                self._lbfgs_rfi_update(
                    sky_coeffs, beam_coeffs, gain_params,
                    smooth_width_chans=rfi_smooth_width_chans,
                    log_threshold=rfi_log_threshold,
                    gamma=rfi_gamma,
                    log_min_weight=rfi_log_min_weight,
                    log_max_weight=rfi_log_max_weight,
                    alpha_down=rfi_alpha_down,
                    alpha_up=rfi_alpha_up,
                    min_retention_per_update=rfi_min_retention_per_update,
                    n_passes=rfi_passes_per_outer,
                )

            # 3. L-BFGS on sky+beam (gains + RFI weights held fixed in closure args).
            # Preconditioner: per-element 1/sqrt(diag(H_GN)) so L-BFGS sees an
            # approximately identity Hessian. Without this, the curvature spans
            # 8+ orders of magnitude (bright/dim pixels × low/high spectral
            # modes) and L-BFGS makes only ~2 %/outer progress.
            weights = self._effective_weights()
            beam_full_for_diag = self._beam_coeffs_full(beam_coeffs)
            scales = diag_gn_fn(sky_coeffs, beam_full_for_diag,
                                gain_params['log_amp'], weights)
            params_sb = {'sky_coeffs': sky_coeffs, 'beam_coeffs': beam_coeffs}
            params_sb_scaled = {k: v / scales[k] for k, v in params_sb.items()}
            result = solver.run(params_sb_scaled, gain_params, weights, scales)
            sky_coeffs  = result.params['sky_coeffs']  * scales['sky_coeffs']
            beam_coeffs = result.params['beam_coeffs'] * scales['beam_coeffs']

            # 4. (Degeneracy projection has been removed from the in-loop step.
            #    The log_amp/beam gauge drifts freely during the fit;
            #    visibilities are gauge-invariant so this does not hurt
            #    convergence. Call ``cal.remove_degen(prms, ...)`` post-hoc to
            #    shift recovered params into the truth gauge for comparison.)

            if verbose:
                inner_loss = float(result.state.value)
                params_now = {
                    'sky_coeffs':  sky_coeffs,
                    'beam_coeffs': self._beam_coeffs_full(beam_coeffs),
                    **gain_params,
                }
                if verbose_exclude_chans is not None:
                    chi2_label = 'ext_chi2'
                    chi2_val = self.calc_reduced_chi2_excluding_chans(
                        params_now,
                        exclude_chans=verbose_exclude_chans,
                        explicit_beam=True,
                    )
                else:
                    chi2_label = 'red_chi2'
                    chi2_val = self.calc_reduced_chi2(params_now, explicit_beam=True)
                print(f"  [lbfgs outer {outer:3d}]: inner_iters={int(result.state.iter_num):3d}  "
                      f"loss={inner_loss:.4e}  {chi2_label}={chi2_val:.4e}")

        # End-cap: gains → RFI → gains so the returned params are a fully
        # self-consistent (sky, beam, gains, RFI-weights) state. Both RFI and
        # gains are cheap relative to the L-BFGS inner iterations.
        #   - first gains solve: catches the gain backlog from the last
        #     L-BFGS sky+beam moves (which held gains fixed).
        #   - RFI update: re-flags using residuals from the FRESH gains so
        #     stale gain error doesn't smear into the chi² baseline.
        #   - second gains solve: gains held all log_ch_weights changes;
        #     re-solve so they're optimal under the new weights.
        if solve_every.get('gains', 0):
            gain_params, _ = self.fit_gains_linear_variable_beam(sky_coeffs, beam_coeffs)
        if solve_every.get('rfi', 0):
            self._lbfgs_rfi_update(
                sky_coeffs, beam_coeffs, gain_params,
                smooth_width_chans=rfi_smooth_width_chans,
                log_threshold=rfi_log_threshold,
                gamma=rfi_gamma,
                log_min_weight=rfi_log_min_weight,
                log_max_weight=rfi_log_max_weight,
                alpha_down=rfi_alpha_down,
                alpha_up=rfi_alpha_up,
                min_retention_per_update=rfi_min_retention_per_update,
                n_passes=rfi_passes_per_outer,
            )
        if solve_every.get('gains', 0):
            gain_params, _ = self.fit_gains_linear_variable_beam(sky_coeffs, beam_coeffs)

        # Expand beam back to full form for the returned dict
        beam_coeffs_full = self._beam_coeffs_full(beam_coeffs)
        final = {
            'sky_coeffs': sky_coeffs,
            'beam_coeffs': beam_coeffs_full,
            'log_ch_weights': self.log_ch_weights,
            **gain_params,
        }
        params_full = self._params_to_full_space(final, {'sky_coeffs': params_in_sky_full})
        params_full['beam_coeffs'] = beam_coeffs_full   # ensure full beam, not active
        loss = float(self.calc_loss(params_full, explicit_beam=True))
        return params_full, loss

    def fit_joint_sky_beam_hybrid(
        self,
        params,
        n_cycles: int = 3,
        # ---- Dirty phase ----
        dirty_n_iter: int = 30,
        dirty_sky_beam_reg: float = 3e-3,
        dirty_joint_initial_step=(0.1, 1.0, 10.0),
        dirty_solve_every: dict | None = None,
        # ---- L-BFGS phase ----
        lbfgs_n_outer: int = 3,
        lbfgs_maxiter: int = 80,
        lbfgs_history_size: int = 30,
        lbfgs_solve_every: dict | None = None,
        precond_damping: float = 1e-2,
        # ---- Shared RFI config ----
        rfi_smooth_width_chans: int = 17,
        rfi_log_threshold: float = np.log(3.0),
        rfi_gamma: float = 0.75,
        rfi_log_min_weight: float = np.log(0.05),
        rfi_log_max_weight: float = 0.0,
        rfi_alpha_down: float = 0.20,
        rfi_alpha_up: float = 0.75,
        rfi_min_retention_per_update: float = 0.8,
        rfi_passes_per_outer: int = 1,
        verbose: bool = False,
        verbose_exclude_chans=None,
    ):
        """Alternate fit_joint_sky_beam_dirty and fit_joint_sky_beam_lbfgs.

        Each cycle runs the dirty adjoint (fast, cheap per-iter) then L-BFGS
        (slower per-iter, but reaches coefficient-domain residuals the dirty
        adjoint can't decode). Use the dirty phase to make most of the
        image-domain progress; the L-BFGS phase finishes what the diagonal
        Hessian approximation can't.

        Both phases also include RFI weight updates and closed-form gains
        solves, so the same calibrator state flows through cleanly. The L-BFGS
        cache is reused across cycles — no recompile after cycle 0.

        Parameters
        ----------
        params : dict
        n_cycles : int, default 3
        dirty_n_iter : int, default 30
            Iterations of fit_joint_sky_beam_dirty per cycle.
        dirty_sky_beam_reg : float, default 3e-3
        dirty_joint_initial_step : tuple of float, default (0.1, 1.0, 10.0)
            Triggers list-line-search on the first dirty step each cycle.
        dirty_solve_every : dict, optional
            ``{'gains': n, 'rfi': m}``. Defaults to ``{'gains': 4, 'rfi': 2}``
            (the dirty-fit default).
        lbfgs_n_outer : int, default 3
            Outer iterations of fit_joint_sky_beam_lbfgs per cycle.
        lbfgs_maxiter, lbfgs_history_size, precond_damping :
            Pass-through to fit_joint_sky_beam_lbfgs.
        lbfgs_solve_every : dict, optional
            ``{'gains': n, 'rfi': m}``. Defaults to ``{'gains': 1, 'rfi': 1}``.
        rfi_* : Shared between the two phases.
        verbose : bool

        Returns
        -------
        params_full : dict
        loss : float

        Notes
        -----
        If chi² (internal loss) drops fast but ``ext_chi2`` (with fixed
        radiometric σ, RFI channels excluded) doesn't, you're getting RFI
        weight shrinkage on a contaminated channel approaching its
        ``rfi_log_min_weight`` floor, *not* model improvement. The two
        diagnostics tell different stories — watch ``ext_chi2`` for true
        sky/beam/gain quality.
        """
        loss = None
        for cycle in range(n_cycles):
            params, loss_d = self.fit_joint_sky_beam_dirty(
                params,
                n_iter=dirty_n_iter,
                sky_beam_reg=dirty_sky_beam_reg,
                joint_initial_step=list(dirty_joint_initial_step)
                    if isinstance(dirty_joint_initial_step, (tuple, list))
                    else dirty_joint_initial_step,
                solve_every=dirty_solve_every,
                rfi_smooth_width_chans=rfi_smooth_width_chans,
                rfi_log_threshold=rfi_log_threshold,
                rfi_gamma=rfi_gamma,
                rfi_log_min_weight=rfi_log_min_weight,
                rfi_log_max_weight=rfi_log_max_weight,
                rfi_alpha_down=rfi_alpha_down,
                rfi_alpha_up=rfi_alpha_up,
                rfi_min_retention_per_update=rfi_min_retention_per_update,
                verbose=verbose,
            )
            params, loss_l = self.fit_joint_sky_beam_lbfgs(
                params,
                n_outer=lbfgs_n_outer,
                lbfgs_maxiter=lbfgs_maxiter,
                lbfgs_history_size=lbfgs_history_size,
                solve_every=lbfgs_solve_every,
                rfi_smooth_width_chans=rfi_smooth_width_chans,
                rfi_log_threshold=rfi_log_threshold,
                rfi_gamma=rfi_gamma,
                rfi_log_min_weight=rfi_log_min_weight,
                rfi_log_max_weight=rfi_log_max_weight,
                rfi_alpha_down=rfi_alpha_down,
                rfi_alpha_up=rfi_alpha_up,
                rfi_min_retention_per_update=rfi_min_retention_per_update,
                precond_damping=precond_damping,
                rfi_passes_per_outer=rfi_passes_per_outer,
                verbose=verbose,
                verbose_exclude_chans=verbose_exclude_chans,
            )
            loss = loss_l
            if verbose:
                print(f"==== hybrid cycle {cycle+1}/{n_cycles} done: "
                      f"dirty_loss={loss_d:.4e}  lbfgs_loss={loss_l:.4e}")
        return params, loss

    def fit_alternating_dirty(
        self,
        params,
        n_iter: int = 30,
        sky_beam_reg: float = 1e-3,
        sky_anderson_history: int = 0,
        sky_aa_start: int = 2,
        sky_aa_damping: float = 0.5,
        sky_aa_ridge: float = 1e-8,
        beam_sky_reg: float = 1e-3,
        beam_anderson_history: int | None = None,
        beam_aa_start: int = 1,
        beam_aa_damping: float = 0.5,
        beam_aa_ridge: float = 1e-8,
        sky_initial_step: float | list = 1.0,
        beam_initial_step: float | list = 1.0,
        sky_step_gain_factor: float = 2.0,
        beam_step_gain_factor: float = 2.0,
        solve_every: dict | None = None,
        eff_alpha: float = 0.4,
        target_reduced_chi2: float | None = None,
        reduced_chi2_check_every: int = 1,
        subtract_static_sky: bool = False,
        verbose: bool = False,
        _stop_flag=None,
    ):
        """Adaptive alternating dirty-map minimisation.

        One-shot wrapper around the resumable state-machine interface.
        Use :meth:`init_alternating_dirty_state`, :meth:`run_alternating_dirty_state`,
        and :meth:`iter_alternating_dirty` to pause and resume fits while preserving
        Anderson histories, efficiency estimates, and cadence counters.

        Parameters are always returned in full-sky format.

        Parameters
        ----------
        subtract_static_sky : bool, optional
            If True, subtract cached static sky contribution from data before fitting.
            Requires cache_static_sky_coeffs() to be called first.
        """
        state = self.init_alternating_dirty_state(
            params,
            sky_beam_reg=sky_beam_reg,
            sky_anderson_history=sky_anderson_history,
            sky_aa_start=sky_aa_start,
            sky_aa_damping=sky_aa_damping,
            sky_aa_ridge=sky_aa_ridge,
            sky_initial_step=sky_initial_step,
            beam_sky_reg=beam_sky_reg,
            beam_anderson_history=beam_anderson_history,
            beam_aa_start=beam_aa_start,
            beam_aa_damping=beam_aa_damping,
            beam_aa_ridge=beam_aa_ridge,
            beam_initial_step=beam_initial_step,
            solve_every=solve_every,
            eff_alpha=eff_alpha,
            target_reduced_chi2=target_reduced_chi2,
            reduced_chi2_check_every=reduced_chi2_check_every,
        )
        state.subtract_static_sky = subtract_static_sky
        state = self.run_alternating_dirty_state(state, n_iter=n_iter, verbose=verbose, _stop_flag=_stop_flag)
        params_full = self._params_to_full_space(state.params, state.settings.get('params_input_full'))
        return params_full, float(state.loss)

    @property
    def nfreq(self) -> int:
        return int(self.freqs.shape[0])

    @property
    def ntime(self) -> int:
        return int(self.data.shape[0])

    @property
    def nbls(self) -> int:
        return int(self.data.shape[2])

    @property
    def npix_beam(self) -> int:
        return self.fwd.npix_beam

    @property
    def nmodes_beam(self) -> int:
        return self.fwd.nmodes_beam
