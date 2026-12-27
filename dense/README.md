# Dense point cloud

Turns the 24 photos into 1.7 million colored points. The results are described in the [main README](../README.md#dense-point-cloud).

| File | What it does |
|---|---|
| `sfm_multipair.py` | New sparse step: matches every pair of photos, picks a better first pair, estimates the focal length and removes bad matches |
| `dense_sweep.py` | Dense step: sweeps depth planes over every photo and keeps points that other photos agree on |
| `run_sparse.py` | Runs the original `SFM_main.py` without windows and saves its cameras and points |
| `colmap_sparse.py` | Runs COLMAP's sparse step, only as a reference |
| `compare_cameras.py` | Compares the cameras with COLMAP's |
| `render.py` | Draws the clouds from four directions |
| `output/` | Cameras and sparse points of each version, the measurements, and `dense_300k.ply`, a thinned copy of the dense cloud |

```bash
pip install -r requirements.txt
python sfm_multipair.py                                             # about 1 minute
python dense_sweep.py output/sparse_multipair.npz output/dense      # about 3 minutes on a GPU
python compare_cameras.py output output/colmap.npz
```

GTSAM has no Windows build, so run `sfm_multipair.py` in Linux or WSL. `dense_sweep.py` writes the full cloud to `output/dense.ply` (46 MB, not in the repository) and also runs without a GPU, but slowly. With `--reuse` it combines the saved depth maps again without a new sweep. `render.py` needs `dense.ply` and, for the comparison, `dense_original_poses.ply`, the same sweep on `output/sparse_after_ba.npz`.

`.ply` files open in MeshLab, CloudCompare or Open3D.
