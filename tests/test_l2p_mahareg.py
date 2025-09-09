import unittest
import numpy as np
import transforms3d as t3d

from probreg import l2p_mahareg


def rotation_angle_error(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    R = R_est.T @ R_gt
    tr = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.arccos(tr))


class L2PMahaRegTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(123)
        self._source = rng.uniform(-1.0, 1.0, size=(200, 3))
        angles = np.deg2rad([10.0, -7.5, 12.0])
        self._R_gt = t3d.euler.euler2mat(*angles)
        self._t_gt = np.array([0.1, -0.05, 0.08])
        self._target = (self._R_gt @ self._source.T).T + self._t_gt

    def test_l2p_mahareg_registration(self):
        res = l2p_mahareg.registration_l2p_mahareg(
            self._source,
            self._target,
            p=1.0,
            lam=1.0,
            em_maxiter=40,
            irw_maxiter=5,
            tol=1e-4,
        )
        R_est = res.transformation.rot
        t_est = res.transformation.t

        ang_err = rotation_angle_error(R_est, self._R_gt)
        t_err = np.linalg.norm(t_est - self._t_gt)

        self.assertLess(ang_err, 2e-2)
        self.assertLess(t_err, 1e-2)


if __name__ == "__main__":
    unittest.main()

