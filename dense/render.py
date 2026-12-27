"""Draws point clouds from chosen viewpoints (z-buffer) into output/*.png"""
import numpy as np, cv2, open3d as o3d, os, glob
o = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output") + "/"
def draw(X, C, T, K, W=540, H=960, r=1):
    c = (X - T[:3, 3]) @ T[:3, :3]; k = c[:, 2] > 1e-6; c, C = c[k], C[k]; u = (c[:, :2] / c[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2]) * (W / 1080)
    im = np.full((H, W, 3), 255, np.uint8); s = np.argsort(-c[:, 2]); u = u[s].astype(int); C = (C[s] * 255).astype(np.uint8)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx*dx + dy*dy > r*r + 1: continue
            p = u + [dx, dy]; m = (p[:, 0] >= 0) & (p[:, 0] < W) & (p[:, 1] >= 0) & (p[:, 1] < H)
            if r > 1 or (dx, dy) == (0, 0): im[p[m, 1], p[m, 0]] = C[m]
            else:
                e = (im[p[m, 1], p[m, 0]] == 255).all(1); im[p[m, 1][e], p[m, 0][e]] = C[m][e]
    return im[..., ::-1]
def orbit(T, piv, yaw, pitch=0):
    """turn the camera around the pivot, about its own vertical / horizontal axis"""
    R = cv2.Rodrigues(T[:3, 1] * np.radians(yaw))[0] @ cv2.Rodrigues(T[:3, 0] * np.radians(pitch))[0]; Q = T.copy(); Q[:3, :3] = R @ T[:3, :3]; Q[:3, 3] = piv + R @ (T[:3, 3] - piv); return Q
def sheet(T, K, piv, X, C, r, i=12): return np.hstack([draw(X, C, orbit(T[i], piv, y, p), K, r=r) for y, p in ((0, 0), (-40, 0), (40, 0), (0, -30))])
def colors(z):   # averaged as float; adding uint8 values overflows with NumPy 2
    im = [cv2.imread(f)[..., ::-1] for f in sorted(glob.glob(o + "../../buddha_images/*.png"))]; b = z["obs"].astype(int); c = np.zeros((len(z["X"]), 3))
    np.add.at(c, b[:, 0], [im[i][y, x] / 255. for _, i, x, y in b]); return c / np.bincount(b[:, 0])[:, None]
def ply(n): p = o3d.io.read_point_cloud(o + n); return np.asarray(p.points), np.asarray(p.colors)
if __name__ == "__main__":
    for n, d, r in (("sparse_after_ba", None, 3), ("sparse_multipair", None, 3), ("sparse_multipair", "dense", 1), ("sparse_after_ba", "dense_original_poses", 1)):
        z = np.load(o + n + ".npz"); seen = z["obs"][z["obs"][:, 1] == 12, 0].astype(int); piv = np.median(z["X"][seen], 0)
        X, C = ply(d + ".ply") if d else (z["X"], colors(z))
        cv2.imwrite(o + "view_" + (d or n) + ".png", sheet(z["T_w_c"], z["K"], piv, X, C, r)); print(d or n, len(X))
