"""Runs the unchanged SFM_main.py without windows and saves its cameras and points."""
import sys, types, os
import matplotlib; matplotlib.use("Agg")
import numpy as np
try: import open3d
except ImportError: sys.modules["open3d"] = types.ModuleType("open3d")  # SFM_main only uses it in an unused helper
here = os.path.dirname(os.path.abspath(__file__))
root = os.path.dirname(here)   # the repository, with SFM_main.py and buddha_images
sys.path.insert(0, root)
import SFM_main as S
out = os.path.join(here, "output"); os.makedirs(out, exist_ok=True)
S.Visualizer.display_scene = staticmethod(lambda *a, **k: None)
S.Visualizer.display_pointcloud = staticmethod(lambda *a, **k: None)

def dump(s, name):
    n = s.N
    T = np.stack([s.camera_poses[f"T_w_{i}"] for i in range(n)])
    X = s.pointcloud.extract_coordinates()
    obs = np.array([(j, i, *p.origin[i]) for j, p in enumerate(s.pointcloud.cloud) for i in p.origin])
    np.savez(os.path.join(out, name), T_w_c=T, X=X, obs=obs, K=s.K, rgb=s.calculate_point_colors(s.pointcloud.cloud))
    j, i = obs[:, 0].astype(int), obs[:, 1].astype(int)
    Tc = np.linalg.inv(T)
    c = np.einsum("nij,nj->ni", Tc[i, :3, :3], X[j]) + Tc[i, :3, 3]
    uv = c @ s.K.T; e = np.linalg.norm(uv[:, :2] / uv[:, 2:] - obs[:, 2:], axis=1)
    print(f"{name}: points {len(X)} obs {len(obs)} median {np.median(e):.2f} mean {e.mean():.2f} rms {np.sqrt((e**2).mean()):.2f} max {e.max():.0f}")

s = S.SFM_LOOP(os.path.join(root, "buddha_images"), descriptor_name="SIFT", num_features=1000, matcher="BFMatcher", show_matches=False, use_BA=True)
ba = s.bundle_adjustment
def wrapped():
    dump(s, "sparse_before_ba.npz"); ba(); dump(s, "sparse_after_ba.npz")
s.bundle_adjustment = wrapped
s.main()
