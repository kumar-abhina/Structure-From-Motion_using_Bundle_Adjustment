"""Second version of the sparse step: same building blocks as SFM_main.py (SIFT, ratio test,
essential matrix, PnP, triangulation, GTSAM), with matches from every pair of photos instead of
only neighbors, tracks over many photos, a robust loss and an estimated focal length."""
import os, glob, itertools
from concurrent.futures import ThreadPoolExecutor
import numpy as np, cv2, gtsam
from gtsam.symbol_shorthand import X as XS, L as LS, K as KS
here = os.path.dirname(os.path.abspath(__file__))
root = os.path.dirname(here)   # the repository, with SFM_main.py and buddha_images
files = sorted(glob.glob(os.path.join(root, "buddha_images", "*.png")))
imgs = [cv2.imread(f) for f in files]; N = len(imgs); H, W = imgs[0].shape[:2]
K = np.array([[1500., 0, W / 2], [0, 1500, H / 2], [0, 0, 1]])   # same first guess as SFM_main.py
cv2.setRNGSeed(0); cv2.setNumThreads(4)

def feat(im):
    k, d = cv2.SIFT_create(8000, contrastThreshold=0.02).detectAndCompute(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None)
    p = np.array([q.pt for q in k], np.float64); _, u = np.unique(p.round(1), axis=0, return_index=True)
    d = d[u] / d[u].sum(1, keepdims=True); return p[u], np.sqrt(d).astype(np.float32)
def match(ij):
    i, j = ij; S = F[i][1] @ F[j][1].T
    def best(S):
        o = np.argpartition(-S, 1, axis=1)[:, :2]; v = np.take_along_axis(S, o, 1); s = v.argsort(1)[:, ::-1]
        o = np.take_along_axis(o, s, 1); v = np.sqrt(np.maximum(2 - 2 * np.take_along_axis(v, s, 1), 0)); return o[:, 0], v[:, 0] < .8 * v[:, 1]
    a, ok = best(S); b, _ = best(S.T); q = np.where(ok & (b[a] == np.arange(len(a))))[0]; m = np.c_[q, a[q]]
    if len(m) < 30: return ij, m[:0]
    _, mask = cv2.findFundamentalMat(F[i][0][m[:, 0]], F[j][0][m[:, 1]], cv2.USAC_MAGSAC, 2.0, 0.9999, 5000)
    m = m[mask.ravel() > 0] if mask is not None else m[:0]
    return ij, m if len(m) >= 25 else m[:0]
with ThreadPoolExecutor(6) as ex:
    F = list(ex.map(feat, imgs)); M = {k: v for k, v in ex.map(match, itertools.combinations(range(N), 2)) if len(v)}
print("features", np.mean([len(f[0]) for f in F]), "pairs with matches", len(M), "matches", sum(map(len, M.values())))

# join pairwise matches into tracks; a track that hits one photo twice is ambiguous and dropped
off = np.cumsum([0] + [len(f[0]) for f in F]); par = np.arange(off[-1])
def root(a):
    while par[a] != a: par[a] = par[par[a]]; a = par[a]
    return a
for (i, j), m in M.items():
    for a, b in m: par[root(off[i] + a)] = root(off[j] + b)
groups = {}
for g in np.unique(np.concatenate([np.r_[off[i] + m[:, 0], off[j] + m[:, 1]] for (i, j), m in M.items()])): groups.setdefault(root(g), []).append(g)
tracks = []
for g in groups.values():
    v = np.searchsorted(off, g, "right") - 1
    if len(set(v)) == len(v) and len(v) >= 3: tracks.append({int(a): F[a][0][b - off[a]] for a, b in zip(v, g)})
print("tracks", len(tracks), "mean length", np.mean([len(t) for t in tracks]))

Rt, P3 = {}, {}   # camera-from-world 3x4, track -> point
def proj(i, Q): c = Q @ Rt[i][:, :3].T + Rt[i][:, 3]; return c[:, :2] / c[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2], c[:, 2]
def triangulate(px):
    n = 0
    for t, tr in enumerate(tracks):
        v = [i for i in tr if i in Rt]
        if t in P3 or len(v) < 2: continue
        A = np.concatenate([np.stack([(tr[i][0] - K[0, 2]) / K[0, 0] * Rt[i][2] - Rt[i][0], (tr[i][1] - K[1, 2]) / K[1, 1] * Rt[i][2] - Rt[i][1]]) for i in v])
        q = np.linalg.svd(A)[2][-1]; q = q[:3] / q[3]
        rays = np.array([q + Rt[i][:, :3].T @ Rt[i][:, 3] for i in v]); rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        if (rays @ rays.T).min() > np.cos(np.radians(1.5)): continue
        r = [proj(i, q[None]) for i in v]
        if all(z[0] > 0 and np.linalg.norm(u[0] - tr[i]) < px for (u, z), i in zip(r, v)): P3[t] = q; n += 1
    return n
def ba(free_f, it):
    g, v = gtsam.NonlinearFactorGraph(), gtsam.Values(); noise = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(1.345), gtsam.noiseModel.Isotropic.Sigma(2, 1.0))
    cams = sorted(Rt); P = lambda i: gtsam.Pose3(np.linalg.inv(np.vstack([Rt[i], [0, 0, 0, 1]])))
    for i in cams: v.insert(XS(i), P(i))
    v.insert(KS(0), gtsam.Cal3_S2(K[0, 0], K[1, 1], 0, K[0, 2], K[1, 2]))
    s = 300. if free_f else 1e-3
    g.add(gtsam.PriorFactorCal3_S2(KS(0), v.atCal3_S2(KS(0)), gtsam.noiseModel.Diagonal.Sigmas(np.array([s, s, 1e-3, 1e-2, 1e-2]))))
    g.add(gtsam.PriorFactorPose3(XS(cams[0]), P(cams[0]), gtsam.noiseModel.Isotropic.Sigma(6, 1e-4)))
    t0 = min(P3); g.add(gtsam.PriorFactorPoint3(LS(t0), P3[t0], gtsam.noiseModel.Isotropic.Sigma(3, 1e-2)))
    for t, q in P3.items():
        v.insert(LS(t), q)
        for i, uv in tracks[t].items():
            if i in Rt: g.add(gtsam.GeneralSFMFactor2Cal3_S2(uv, noise, XS(i), LS(t), KS(0)))
    p = gtsam.LevenbergMarquardtParams(); p.setMaxIterations(it); r = gtsam.LevenbergMarquardtOptimizer(g, v, p).optimize()
    for i in cams: Rt[i] = np.linalg.inv(r.atPose3(XS(i)).matrix())[:3]
    for t in P3: P3[t] = r.atPoint3(LS(t))
    k = r.atCal3_S2(KS(0)); K[0, 0], K[1, 1] = k.fx(), k.fy()
def errors(): return [(t, i, np.linalg.norm(proj(i, P3[t][None])[0][0] - tracks[t][i])) for t in P3 for i in tracks[t] if i in Rt]
def clean(px):
    for t, i, e in errors():
        if e > px: tracks[t].pop(i)
    for t in [t for t in P3 if sum(i in Rt for i in tracks[t]) < 2]: del P3[t]

# start from the pair with many shared tracks AND a real change of viewpoint
best = None
for i, j in M:
    c = [t for t in tracks if i in t and j in t]
    if len(c) < 60: continue
    a, b = np.array([t[i] for t in c]), np.array([t[j] for t in c])
    E, m = cv2.findEssentialMat(a, b, K, cv2.RANSAC, .999, 1.5)
    n, R, t, m, Q = cv2.recoverPose(E, a, b, K, distanceThresh=1e4, mask=m)
    q = (Q[:3] / Q[3]).T[m.ravel() > 0]; C = -R.T @ t.ravel()
    if len(q) < 50: continue
    ang = np.median(np.degrees(np.arccos(np.clip((q * (q - C)).sum(1) / np.linalg.norm(q, axis=1) / np.linalg.norm(q - C, axis=1), -1, 1))))
    s = min(ang, 12) * np.sqrt(len(q))
    if best is None or s > best[0]: best = (s, i, j, R, t, ang, len(q))
_, i, j, R, t, ang, n = best; print(f"start pair {i},{j}: {n} points, {ang:.1f} deg")
Rt[i] = np.eye(3, 4); Rt[j] = np.c_[R, t]; triangulate(4); ba(False, 30)
while len(Rt) < N:
    c = {i: [t for t in P3 if i in tracks[t]] for i in range(N) if i not in Rt}; i = max(c, key=lambda k: len(c[k]))
    ok, rv, t, inl = cv2.solvePnPRansac(np.array([P3[q] for q in c[i]]), np.array([tracks[q][i] for q in c[i]]), K, None, reprojectionError=6, iterationsCount=2000)
    if not ok or len(inl) < 15: print("cannot place photo", i, len(c[i])); break
    Rt[i] = np.c_[cv2.Rodrigues(rv)[0], t]; triangulate(5)
    ba(len(Rt) >= 5, 12); clean(6)
    print(f"photo {i:2d}: {len(inl)}/{len(c[i])} inliers, points {len(P3)}, f {K[0,0]:.0f}", flush=True)
for px in (4, 3, 2.5): triangulate(px); ba(True, 30); clean(px)
e = np.array([x[2] for x in errors()]); L = np.array([sum(i in Rt for i in tracks[t]) for t in P3])
print(f"FINAL cameras {len(Rt)} points {len(P3)} obs {len(e)} track {L.mean():.2f} median {np.median(e):.2f} mean {e.mean():.2f} rms {np.sqrt((e**2).mean()):.2f} max {e.max():.2f} fx {K[0,0]:.1f} fy {K[1,1]:.1f}")
ks = list(P3); rgb = np.array([np.mean([imgs[i][int(u[1]), int(u[0]), ::-1] for i, u in tracks[t].items()], 0) for t in ks])
obs = np.array([(n, i, *tracks[t][i]) for n, t in enumerate(ks) for i in tracks[t] if i in Rt])
os.makedirs(os.path.join(here, "output"), exist_ok=True); np.savez(os.path.join(here, "output", "sparse_multipair.npz"), T_w_c=np.array([np.linalg.inv(np.vstack([Rt[i], [0, 0, 0, 1]])) for i in sorted(Rt)]), X=np.array([P3[t] for t in ks]), K=K, rgb=rgb, obs=obs)
