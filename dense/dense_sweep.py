"""Dense cloud by multi-view plane sweeping. Every photo is swept with planes at many depths and in
five directions, scored against up to 6 other photos (ZNCC), and a pixel is kept only if the depth maps
of several other photos agree with it.   python dense_sweep.py output/sparse_multipair.npz output/dense"""
import sys, os, glob, argparse, time
import numpy as np, cv2, torch, open3d as o3d
import torch.nn.functional as Fn
a = argparse.ArgumentParser(); a.add_argument("sparse"); a.add_argument("out"); a.add_argument("--scale", type=float, default=.5)
a.add_argument("--planes", type=int, default=160); a.add_argument("--win", type=int, default=9); a.add_argument("--views", type=int, default=3, help="other photos that must agree")
a.add_argument("--reuse", action="store_true", help="fuse the saved depth maps again, without sweeping"); a = a.parse_args(); t0 = time.time(); dev = "cuda" if torch.cuda.is_available() else "cpu"   # slow on a CPU
here = os.path.dirname(os.path.abspath(__file__))
root = os.path.dirname(here)   # the repository, with SFM_main.py and buddha_images
rgb = [cv2.imread(f) for f in sorted(glob.glob(os.path.join(root, "buddha_images", "*.png")))]
rgb = [cv2.resize(i, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_AREA) for i in rgb]
H, W = rgb[0].shape[:2]; N = len(rgb)
G = torch.stack([torch.from_numpy(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY)).float() for i in rgb]).to(dev)[:, None]
d = np.load(a.sparse); K = d["K"].astype(float).copy(); K[:2] *= a.scale; Twc = d["T_w_c"]; Tcw = np.linalg.inv(Twc); X = d["X"]; obs = d["obs"]
Ki = np.linalg.inv(K); T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)
yy, xx = torch.meshgrid(torch.arange(H, device=dev).float(), torch.arange(W, device=dev).float(), indexing="ij")
pix = torch.stack([xx, yy, torch.ones_like(xx)]).reshape(3, -1); ray = T(Ki) @ pix
def box(x, w): return Fn.avg_pool2d(Fn.avg_pool2d(x, (w, 1), 1, (w // 2, 0), count_include_pad=False), (1, w), 1, (0, w // 2), count_include_pad=False)
wins = (a.win, 2 * a.win + 3)      # small window for detail, large one for smooth wood
C3 = torch.stack([torch.from_numpy(cv2.GaussianBlur(i, (0, 0), 1)).float().permute(2, 0, 1) for i in rgb]).to(dev)
norm = lambda g: g / torch.tensor([W - 1, H - 1], device=dev) * 2 - 1

seen = [set(obs[obs[:, 1] == i, 0].astype(int)) for i in range(N)]
def neighbours(i):
    s = []
    for j in range(N):
        c = list(seen[i] & seen[j])
        q = X[c] if len(c) >= 8 else X[list(seen[i])]
        u, v = q - Twc[i][:3, 3], q - Twc[j][:3, 3]
        ang = np.median(np.degrees(np.arccos(np.clip((u * v).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1), -1, 1))))
        if j != i and 2 < ang < 25: s.append((abs(np.log(ang / 8)), j))
    return [j for _, j in sorted(s)[:6]]
tilt = np.radians(35); normals = [np.array([0, 0, 1.])] + [np.array([np.sin(tilt) * c, np.sin(tilt) * s, np.cos(tilt)]) for c, s in ((1, 0), (-1, 0), (0, 1), (0, -1))]

@torch.no_grad()
def verify(i, nb, depth, direction):
    """Score the chosen plane again, counting only window pixels of similar color, so that the window
    cannot straddle the outline of the statue and give the wall the depth of the statue."""
    n = T(np.array(normals))[direction.view(-1)].T; d0 = (n * ray).sum(0) * depth.view(-1); g = G[i, 0]; c0 = C3[i]
    S = torch.zeros(len(nb), 6, H * W, device=dev); RT = [(T(K @ (Tcw[j] @ Twc[i])[:3, :3]), T(K @ (Tcw[j] @ Twc[i])[:3, 3:])) for j in nb]
    for oy in range(-9, 10, 3):
        for ox in range(-9, 10, 3):
            qx, qy = (xx + ox).clamp(0, W - 1), (yy + oy).clamp(0, H - 1); ix = (qy * W + qx).long().view(-1)
            w = torch.exp(-(c0.reshape(3, -1)[:, ix] - c0.reshape(3, -1)).norm(dim=0) / 14); rq = ray[:, ix]; P = rq * (d0 / (n * rq).sum(0)); gq = g.reshape(-1)[ix]
            for s, j in enumerate(nb):
                p = RT[s][0] @ P + RT[s][1]; uv = (p[:2] / p[2].clamp(min=1e-6)).T
                v = Fn.grid_sample(G[j:j + 1], norm(uv)[None, None], align_corners=True)[0, 0, 0]
                S[s] += w * torch.stack([torch.ones_like(v), gq, gq * gq, v, v * v, gq * v])
    o, a1, a2, b1, b2, ab = (S / S[:, :1]).unbind(1); va, vb = (a2 - a1 ** 2).clamp(min=0), (b2 - b1 ** 2).clamp(min=0)
    z = (ab - a1 * b1) / ((va * vb).sqrt() + .3)
    return ((z.topk(min(3, len(nb)), 0)[0].mean(0) > .5) & (va[0].sqrt() > 1.)).view(H, W)

@torch.no_grad()
def sweep(i):
    nb = neighbours(i); z = (X[list(seen[i])] @ Tcw[i][:3, :3].T + Tcw[i][:3, 3])[:, 2]
    if len(nb) < 2: return None
    lo, hi = np.percentile(z, [2, 98]); inv = np.linspace(1 / (hi * 1.15), 1 / (lo * .85), a.planes)
    g = G[i:i + 1]; st = [(box(g, w), (box(g * g, w) - box(g, w) ** 2).clamp(min=0).sqrt()) for w in wins]
    best = torch.full((H, W), -1., device=dev); depth = torch.zeros(H, W, device=dev); direction = torch.zeros(H, W, dtype=torch.long, device=dev)
    c = Ki @ np.array([W / 2, H / 2, 1])
    for q, n in enumerate(normals):
        vol = torch.empty(a.planes, H, W, device=dev); nr = (T(n) @ ray).view(H, W); den = inv / (n @ c)      # 1/d of plane n.X=d
        for s in range(0, a.planes, 16):
            sc = []
            for j in nb:
                R = Tcw[j] @ Twc[i]
                Hm = T(np.stack([K @ (R[:3, :3] + np.outer(R[:3, 3], n) * w) @ Ki for w in den[s:s + 16]]))
                p = Hm @ pix; uv = (p[:, :2] / p[:, 2:].clamp(min=1e-6)).transpose(1, 2).view(-1, H, W, 2)
                w = Fn.grid_sample(G[j:j + 1].expand(len(Hm), -1, -1, -1), norm(uv), align_corners=True)
                inside = ((uv[..., 0] > 0) & (uv[..., 0] < W - 1) & (uv[..., 1] > 0) & (uv[..., 1] < H - 1))
                z = 0
                for ws, (mu, sd) in zip(wins, st):
                    m = box(w, ws); v = (box(w * w, ws) - m ** 2).clamp(min=0).sqrt(); z = z + ((box(w * g, ws) - m * mu) / (v * sd + .3))[:, 0] / len(wins)
                sc.append(torch.where(inside, z, torch.tensor(-1., device=dev)))
            k = min(3, len(nb)); vol[s:s + 16] = torch.stack(sc).topk(k, 0)[0].mean(0)             # best 3 photos: tolerates occlusion
        v, k = vol.max(0); k = k.clamp(1, a.planes - 2); l, m, r = (vol.gather(0, (k + o)[None])[0] for o in (-1, 0, 1))
        sub = (.5 * (l - r) / (l - 2 * m + r).clamp(max=-1e-6)).clamp(-.5, .5)
        dd = (den[0] + (k + sub) * (den[1] - den[0])) * nr
        up = (v > best) & (dd > 0); best[up] = v[up]; depth[up] = 1 / dd[up]; direction[up] = q
    ok = (best > .5) & verify(i, nb, depth, direction); return torch.where(ok, depth, torch.zeros_like(depth)), direction, nb
D, sel = [], []
old = T(np.load(a.out + "_depth.npz")["depth"]) if a.reuse else None
for i in range(N):
    r = (old[i], 0, neighbours(i)) if a.reuse else sweep(i); D.append(r[0] if r else torch.zeros(H, W, device=dev)); sel.append(r[2] if r else [])
print(f"sweep {time.time()-t0:.0f}s, {5*a.planes} planes per photo, scored pixels {np.mean([(x>0).float().mean().item() for x in D]):.1%}")

pts, col, cnt = [], [], []; voted = 0
for i in range(N):
    z = D[i].view(-1); Pw = T(Twc[i][:3, :3]) @ (ray * z) + T(Twc[i][:3, 3:]); tot = torch.zeros_like(z); through = torch.zeros_like(z); acc = Pw.clone()
    for j in range(N):
        if j == i or not sel[i]: continue
        c = T(Tcw[j][:3, :3]) @ Pw + T(Tcw[j][:3, 3:]); uv = (T(K) @ c); uv = uv[:2] / uv[2].clamp(min=1e-6)
        zj = Fn.grid_sample(D[j][None, None], norm(uv.T)[None, None], mode="nearest", align_corners=True)[0, 0, 0]
        rj = T(Ki) @ torch.stack([uv[0].round(), uv[1].round(), torch.ones_like(uv[0])]); Q = T(Twc[j][:3, :3]) @ (rj * zj) + T(Twc[j][:3, 3:])
        b = T(Tcw[i][:3, :3]) @ Q + T(Tcw[i][:3, 3:]); bu = T(K) @ b; bu = bu[:2] / bu[2].clamp(min=1e-6)
        ok = (z > 0) & (zj > 0) & (c[2] > 0) & ((bu - pix[:2]).norm(dim=0) < 1.5) & ((b[2] - z).abs() < .01 * z); tot += ok; through += (z > 0) & (zj > 0) & (c[2] > 0) & (uv[0] >= 0) & (uv[0] < W) & (uv[1] >= 0) & (uv[1] < H) & (c[2] < .98 * zj); acc += Q * ok
    k = (tot >= a.views) & (through < .34 * tot);      # drop points that other photos see through
    voted += (z > 0).sum().item(); pts.append((acc / (tot + 1))[:, k].T.cpu().numpy()); cnt.append(tot[k].cpu().numpy() + 1)
    col.append(rgb[i].reshape(-1, 3)[k.cpu().numpy()][:, ::-1] / 255.)
pts, col, cnt = map(np.concatenate, (pts, col, cnt))
print(f"kept {len(pts)} of {voted} pixels ({len(pts)/max(voted,1):.1%}), seen in {cnt.mean() if len(cnt) else 0:.1f} photos on average")
pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts)); pc.colors = o3d.utility.Vector3dVector(col)
if len(pts):
    vox = np.median([np.median(x[x > 0].cpu().numpy()) for x in D if (x > 0).any()]) / K[0, 0] * 1.0      # one pixel
    pc = pc.voxel_down_sample(vox); m = len(pc.points)
    if m > 100: pc, _ = pc.remove_statistical_outlier(20, 2.5)
    print("after merging duplicates", m, "after outlier removal", len(pc.points))
o3d.io.write_point_cloud(a.out + ".ply", pc); a.reuse or np.savez_compressed(a.out + "_depth.npz", depth=torch.stack(D).cpu().numpy().astype(np.float32)); print(f"total {time.time()-t0:.0f}s")
