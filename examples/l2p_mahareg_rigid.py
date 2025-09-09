import numpy as np
import open3d as o3
import transforms3d as t3d

from probreg import l2p_mahareg
from probreg import math_utils as mu


def make_synthetic(n=300, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    source = rng.uniform(-1.0, 1.0, size=(n, 3))
    angles = np.deg2rad([15.0, -10.0, 20.0])
    rot = t3d.euler.euler2mat(*angles)
    t = np.array([0.2, -0.1, 0.15])
    target = (rot @ source.T).T + t
    if noise > 0:
        target = target + rng.normal(scale=noise, size=target.shape)
    return source, target, rot, t


def main():
    source, target, rot_gt, t_gt = make_synthetic(n=400, noise=0.0, seed=42)
    res = l2p_mahareg.registration_l2p_mahareg(
        source,
        target,
        p=1.0,
        lam=1.0,
        em_maxiter=40,
        irw_maxiter=5,
        tol=1e-4,
    )
    rot_est = res.transformation.rot
    t_est = res.transformation.t

    print("Rotation error (deg):", np.rad2deg(np.abs(np.array(t3d.euler.mat2euler(rot_est)) - np.array(t3d.euler.mat2euler(rot_gt)))))
    print("Translation error:", np.linalg.norm(t_est - t_gt))
    print("Objective q:", res.q)

    # Visualize (optional)
    s_pcd = o3.geometry.PointCloud()
    s_pcd.points = o3.utility.Vector3dVector(source)
    t_pcd = o3.geometry.PointCloud()
    t_pcd.points = o3.utility.Vector3dVector(target)
    s_aligned = res.transformation.transform(source)
    sa_pcd = o3.geometry.PointCloud()
    sa_pcd.points = o3.utility.Vector3dVector(s_aligned)
    s_pcd.paint_uniform_color([1, 0, 0])
    t_pcd.paint_uniform_color([0, 1, 0])
    sa_pcd.paint_uniform_color([0, 0, 1])
    # RMSE (requires scipy)
    try:
        from scipy.spatial import cKDTree

        rmse = mu.compute_rmse(s_aligned, cKDTree(target))
        print("RMSE (aligned->target):", rmse)
    except Exception:
        pass
    o3.visualization.draw_geometries([s_pcd, t_pcd, sa_pcd])


if __name__ == "__main__":
    main()
