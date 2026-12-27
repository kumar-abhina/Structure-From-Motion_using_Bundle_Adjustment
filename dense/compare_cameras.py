"""Camera poses against COLMAP after a similarity alignment.  python compare_cameras.py OUTPUT_DIR colmap.npz"""
import sys, json, numpy as np
o, c = sys.argv[1:3]; C = np.load(c)["T_w_c"]; res = {}
for n in ("sparse_before_ba", "sparse_after_ba", "sparse_multipair"):
    d = np.load(f"{o}/{n}.npz"); T = d["T_w_c"]; a, b = T[:, :3, 3], C[:, :3, 3]; A, B = a - a.mean(0), b - b.mean(0)
    U, D, V = np.linalg.svd(B.T @ A); Z = np.diag([1, 1, np.sign(np.linalg.det(U @ V))]); R = U @ Z @ V; s = (D * np.diag(Z)).sum() / (A ** 2).sum()
    e = 100 * np.linalg.norm(s * A @ R.T - B, axis=1) / np.linalg.norm(B, axis=1).mean()
    r = [np.degrees(np.arccos(np.clip((np.trace(R @ T[i, :3, :3] @ C[i, :3, :3].T) - 1) / 2, -1, 1))) for i in range(len(T))]
    ob = d["obs"]; j, i = ob[:, 0].astype(int), ob[:, 1].astype(int); W = np.linalg.inv(T); q = (np.einsum("nij,nj->ni", W[i, :3, :3], d["X"][j]) + W[i, :3, 3]) @ d["K"].T
    p = np.linalg.norm(q[:, :2] / q[:, 2:] - ob[:, 2:], axis=1)
    res[n] = dict(points=len(d["X"]), photos_per_point=len(ob) / len(d["X"]), focal_px=float(d["K"][0, 0]), reprojection_rms_px=float((p ** 2).mean() ** .5), rotation_mean_deg=float(np.mean(r)), rotation_max_deg=float(max(r)), position_mean_pct_of_camera_spread=float(e.mean()), position_max_pct=float(e.max()))
k = np.load(c); res["colmap"] = dict(points=len(k["X"]), photos_per_point=float(k["track"].mean()), focal_px=float(k["params"][0]))
print(json.dumps(res, indent=1))
