from __future__ import annotations

import math
from collections import namedtuple
from typing import Callable, List, Optional, Tuple

import numpy as np
import open3d as o3

from . import transformation as tf
from .log import log


# Results compatible with the repository’s style
EstepResult = namedtuple("EstepResult", ["U", "alpha"])  # (N, M), (M,)
MstepResult = namedtuple("MstepResult", ["transformation", "q"])  # transformation, objective


def _weighted_kabsch(y: np.ndarray, x: np.ndarray, w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Weighted orthogonal Procrustes (2D/3D) using SVD.

    Args:
        y: (M, D) source points (cluster centers)
        x: (M, D) target pseudo points (weighted averages)
        w: (M,) non-negative weights

    Returns:
        (R, t) such that x ≈ R y + t
    """
    assert y.shape == x.shape
    M, D = y.shape
    if M == 0 or np.all(w == 0):
        return np.eye(D), np.zeros(D)

    w = np.asarray(w, dtype=float).reshape(-1)
    w_sum = np.sum(w)
    if w_sum <= np.finfo(float).eps:
        return np.eye(D), np.zeros(D)

    # Weighted centroids
    mu_y = (w[:, None] * y).sum(axis=0) / w_sum
    mu_x = (w[:, None] * x).sum(axis=0) / w_sum

    yc = y - mu_y
    xc = x - mu_x
    # Weighted covariance
    # S = sum_i w_i * yc_i * xc_i^T
    S = (w[:, None] * yc).T @ xc
    # SVD and proper rotation (det=+1)
    U, _, Vt = np.linalg.svd(S, full_matrices=True)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        # Fix improper rotation
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = mu_x - R @ mu_y
    return R, t


def _pairwise_mahalanobis_sq(x: np.ndarray, y_m: np.ndarray, Sigma_m: np.ndarray) -> np.ndarray:
    """Compute g_nm = (x_n - y_m)^T Sigma_m^{-1} (x_n - y_m) for all n.

    Args:
        x: (N, D)
        y_m: (D,)
        Sigma_m: (D, D), SPD

    Returns:
        g: (N,)
    """
    # Solve Sigma_m z = r to avoid explicit inverse
    r = x - y_m  # (N, D)
    # Solve Sigma z^T = r^T for all rows at once
    zT = np.linalg.solve(Sigma_m, r.T)
    z = zT.T
    g = np.einsum("ij,ij->i", r, z)
    return g


def _stable_logsumexp(a: np.ndarray, axis: int) -> Tuple[np.ndarray, np.ndarray]:
    m = np.max(a, axis=axis, keepdims=True)
    s = np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True)) + m
    return s, m


class L2PMahaRegRigid(object):
    """Rigid registration via L2P-Mahalanobis (EM + IRW, numpy-only).

    - Source points Y act as Gaussian means after transformation T(y_m).
    - Target points X are observations.
    - Per-mean covariance matrices Sigma_m are learned; robustness via L2,p (0<p<=2).

    Args:
        source: (M, D) array
        p: L2,p exponent (0<p<=2). p<2 improves robustness.
        lam: entropy temperature (lambda > 0)
        em_maxiter: max outer EM iterations
        irw_maxiter: max inner IRW iterations
        tol: EM convergence tolerance on objective J
        sigma_floor: minimal diagonal jitter added to each Sigma to keep SPD
        callbacks: list of callables taking tf.Transformation
    """

    def __init__(
        self,
        source: Optional[np.ndarray] = None,
        p: float = 1.0,
        lam: float = 1.0,
        em_maxiter: int = 50,
        irw_maxiter: int = 5,
        tol: float = 1e-3,
        sigma_floor: float = 1e-6,
        callbacks: Optional[List[Callable]] = None,
    ) -> None:
        self._source = source
        self._p = float(p)
        assert 0 < self._p <= 2.0
        self._lam = float(lam)
        assert self._lam > 0
        self._em_maxiter = int(em_maxiter)
        self._irw_maxiter = int(irw_maxiter)
        self._tol = float(tol)
        self._sigma_floor = float(sigma_floor)
        self._callbacks = callbacks or []

        self._tf_result = None  # tf.RigidTransformation
        self._Sigma = None  # list of (D,D)

    def set_source(self, source: np.ndarray) -> None:
        self._source = source

    def set_callbacks(self, callbacks: List[Callable]) -> None:
        self._callbacks = callbacks

    @staticmethod
    def _objective_J(
        U: np.ndarray,
        alpha: np.ndarray,
        X: np.ndarray,
        TY: np.ndarray,
        Sigmas: List[np.ndarray],
        p: float,
        lam: float,
    ) -> float:
        N, M = U.shape
        D = X.shape[1]
        # Data term and logdet
        data_sum = 0.0
        for m in range(M):
            Sigma_m = Sigmas[m]
            # compute g_nm
            g = _pairwise_mahalanobis_sq(X, TY[m], Sigma_m)
            # clamp to avoid 0
            g = np.maximum(g, np.finfo(float).eps)
            data_sum += np.sum(U[:, m] * (g ** (p * 0.5)))
            sign, logdet = np.linalg.slogdet(Sigma_m)
            if sign <= 0:
                # Should not happen with floor, but guard just in case
                logdet = np.log(np.finfo(float).eps)
            data_sum += np.sum(U[:, m]) * logdet

        # Entropy term
        # Avoid log(0) by clipping U and alpha
        Uc = np.clip(U, np.finfo(float).eps, 1.0)
        ac = np.clip(alpha, np.finfo(float).eps, 1.0)
        ent = lam * np.sum(Uc * (np.log(Uc) - np.log(ac[None, :])))
        return float(data_sum + ent)

    @staticmethod
    def _e_step(
        X: np.ndarray,
        TY: np.ndarray,
        Sigmas: List[np.ndarray],
        alpha_prev: np.ndarray,
        p: float,
        lam: float,
    ) -> EstepResult:
        N, D = X.shape
        M = TY.shape[0]
        # Compute d'_nm = g_nm^(p/2) + log|Sigma_m|
        dprime = np.zeros((N, M), dtype=float)
        logdets = np.zeros(M, dtype=float)
        for m in range(M):
            Sigma_m = Sigmas[m]
            g = _pairwise_mahalanobis_sq(X, TY[m], Sigma_m)
            g = np.maximum(g, np.finfo(float).eps)
            dprime[:, m] = g ** (p * 0.5)
            sign, logdet = np.linalg.slogdet(Sigma_m)
            if sign <= 0:
                logdet = np.log(np.finfo(float).eps)
            logdets[m] = logdet
        dprime += logdets[None, :]

        # u_{nm} = alpha_m * exp(-d'/lam) / sum_k alpha_k * exp(-d'_nk/lam)
        # Use log-sum-exp for stability
        lognum = np.log(np.clip(alpha_prev, np.finfo(float).eps, 1.0))[None, :] - dprime / lam
        lse, _ = _stable_logsumexp(lognum, axis=1)
        logU = lognum - lse
        U = np.exp(logU)
        # alpha update
        alpha = U.sum(axis=0) / N
        return EstepResult(U, alpha)

    def _irw_inner(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        U: np.ndarray,
        R: np.ndarray,
        t: np.ndarray,
        Sigmas: List[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
        """Inner IRW loop to update Sigmas and (R,t)."""
        p = self._p
        D = X.shape[1]
        M = Y.shape[0]
        # Prepare transformed source per m
        TY = (R @ Y.T).T + t[None, :]

        prev_q = None
        for _ in range(self._irw_maxiter):
            # Compute g_nm and W_nm
            W = np.zeros_like(U)
            g_all = np.zeros_like(U)
            for m in range(M):
                Sigma_m = Sigmas[m]
                g = _pairwise_mahalanobis_sq(X, TY[m], Sigma_m)
                g = np.maximum(g, np.finfo(float).eps)
                g_all[:, m] = g
                # W_nm = (p/2) * u_nm * g_nm^{(p-2)/2}
                W[:, m] = (p * 0.5) * U[:, m] * (g ** ((p - 2.0) * 0.5))

            # Update Sigmas (per m): Sigma_m = sum_n W_nm r_nm r_nm^T / sum_n u_nm
            new_Sigmas: List[np.ndarray] = []
            for m in range(M):
                r = X - TY[m]
                # Weighted covariance numerator
                # sum_n W_nm * r * r^T
                # Compute via einsum over N
                # (N,D) -> (D,D)
                numer = (W[:, m][:, None] * r).T @ r
                den = np.sum(U[:, m])
                if den <= np.finfo(float).eps:
                    # Fallback to small identity
                    S_m = np.eye(D) * self._sigma_floor
                else:
                    S_m = numer / den
                # Stabilize SPD
                S_m = 0.5 * (S_m + S_m.T)
                S_m += np.eye(D) * self._sigma_floor
                new_Sigmas.append(S_m)
            Sigmas = new_Sigmas

            # WOPP approximation for (R,t)
            w_m = W.sum(axis=0)  # (M,)
            # Avoid all-zero weights
            if np.all(w_m == 0):
                break
            xbar = np.zeros_like(Y)
            nz = w_m > 0
            if np.any(nz):
                xbar[nz] = (W[:, nz].T @ X) / w_m[nz][:, None]
            # Weighted Kabsch on pairs (Y, xbar) with weights w_m
            R, t = _weighted_kabsch(Y, xbar, w_m)
            TY = (R @ Y.T).T + t[None, :]

            # Monitor surrogate Q for inner loop; use sum_mn W_nm * g_nm + sum_nm U_nm log|Sigma_m|
            q_data = float(np.sum(W * g_all))
            q_reg = 0.0
            for m in range(M):
                sign, logdet = np.linalg.slogdet(Sigmas[m])
                if sign <= 0:
                    logdet = np.log(np.finfo(float).eps)
                q_reg += np.sum(U[:, m]) * logdet
            q = q_data + q_reg
            if prev_q is not None and abs(q - prev_q) < 1e-6:
                break
            prev_q = q

        return R, t, Sigmas

    def registration(
        self,
        target: np.ndarray,
        maxiter: Optional[int] = None,
        tol: Optional[float] = None,
    ) -> MstepResult:
        assert self._source is not None, "source is None"
        X = np.asarray(target)
        Y = np.asarray(self._source)
        M, D = Y.shape
        N = X.shape[0]
        # Initialization
        R = np.eye(D)
        t = np.zeros(D)
        Sigmas = [np.eye(D) for _ in range(M)]
        alpha = np.full(M, 1.0 / M)

        maxiter = int(maxiter or self._em_maxiter)
        tol = float(tol or self._tol)

        prev_J = None
        for it in range(maxiter):
            TY = (R @ Y.T).T + t[None, :]
            # E-step
            est = self._e_step(X, TY, Sigmas, alpha, self._p, self._lam)
            U, alpha = est.U, est.alpha
            # M-step via IRW
            R, t, Sigmas = self._irw_inner(X, Y, U, R, t, Sigmas)
            # Callbacks
            tf_now = tf.RigidTransformation(R, t)
            for c in self._callbacks:
                c(tf_now)
            # Objective for convergence
            J = self._objective_J(U, alpha, X, (R @ Y.T).T + t[None, :], Sigmas, self._p, self._lam)
            log.debug(f"[L2P-MahaReg] Iter {it}: J={J:.6f}")
            if prev_J is not None and abs(J - prev_J) < tol:
                break
            prev_J = J

        self._tf_result = tf.RigidTransformation(R, t)
        return MstepResult(self._tf_result, prev_J if prev_J is not None else 0.0)


def registration_l2p_mahareg(
    source,
    target,
    p: float = 1.0,
    lam: float = 1.0,
    em_maxiter: int = 50,
    irw_maxiter: int = 5,
    tol: float = 1e-3,
    sigma_floor: float = 1e-6,
    callbacks: List[Callable] = [],
):
    """Convenience function to run L2P-MahaReg rigid registration.

    Args:
        source: numpy ndarray or open3d.geometry.PointCloud
        target: numpy ndarray or open3d.geometry.PointCloud

    Returns:
        MstepResult(transformation=tf.RigidTransformation, q=float)
    """
    cv = lambda x: np.asarray(x.points if isinstance(x, o3.geometry.PointCloud) else x)
    reg = L2PMahaRegRigid(
        cv(source),
        p=p,
        lam=lam,
        em_maxiter=em_maxiter,
        irw_maxiter=irw_maxiter,
        tol=tol,
        sigma_floor=sigma_floor,
        callbacks=callbacks,
    )
    return reg.registration(cv(target))

