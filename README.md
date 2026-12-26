# Structure from Motion with Bundle Adjustment

By Abhinav Kumar

This project rebuilds a statue in 3D from 24 ordinary photos. It finds the position of the camera for every photo and a colored point cloud of the statue, then refines both together with bundle adjustment in [GTSAM](https://gtsam.org/).

![Point cloud and camera poses after bundle adjustment](Results/after_BA_pointcloud_and_camera.png)

## Results

The reprojection error is the distance in the photo between a detected feature and the place where its 3D point lands.

| 24 photos, 1,130 points, 2,843 observations | Before bundle adjustment | After |
|---|---|---|
| Median error | 0.79 px | 0.71 px |
| Mean error | 2.61 px | 1.37 px |
| RMS error | 15.0 px | 9.0 px |

Most points fit to less than a pixel. A few wrong matches fit very badly, by up to 467 px after the adjustment, and they dominate the RMS error.

**Before bundle adjustment**

![Point cloud and camera poses before bundle adjustment](Results/Pointcloud_and_camera_pose_together.png)

**Camera poses after bundle adjustment**

![Camera poses after bundle adjustment](Results/camera_pose_after_BA.png)

## How it works

1. **Features.** SIFT finds up to 1,000 keypoints in each photo. Non-maximum suppression keeps only the strongest one in each small area.
2. **Matching.** Each photo is matched with the next one. A match is kept if it is clearly better than the second best (ratio below 0.75).
3. **First two photos.** The essential matrix, estimated with RANSAC, gives the relative pose of the first two cameras. Their matches are triangulated into the first 3D points.
4. **Next photos.** Points that are already in the cloud and visible in the new photo give its pose through PnP with RANSAC. New matches are triangulated and added to the cloud.
5. **Bundle adjustment.** All camera poses and all points are refined together.

### Triangulation and projection

A 3D point $\mathbf{X}_j$ appears in photo $i$ at

```math
\hat{\mathbf{u}}_{ij} = \pi\left(\mathbf{K}\,(\mathbf{R}_i\mathbf{X}_j + \mathbf{t}_i)\right), \qquad \pi(x, y, z) = \left(\frac{x}{z}, \frac{y}{z}\right)
```

with the camera matrix $\mathbf{K}$ and the pose $(\mathbf{R}_i, \mathbf{t}_i)$. Triangulation solves this for $\mathbf{X}_j$ when two poses are known. PnP solves it for the pose when the points are known.

### Bundle adjustment

Errors add up from photo to photo, because each pose depends on the ones before it. Bundle adjustment corrects them by minimizing the distance between all detected features $\mathbf{u}_{ij}$ and their projections:

```math
\min_{\{\mathbf{R}_i, \mathbf{t}_i\}, \{\mathbf{X}_j\}} \; \sum_{(i,j)} \frac{1}{\sigma^2} \left\lVert \mathbf{u}_{ij} - \hat{\mathbf{u}}_{ij} \right\rVert^2
```

In the code this is a factor graph. Every camera pose and every point is a variable, and every observation is a projection factor with $\sigma$ = 10 px. A prior on the first camera and one on the first point fix the position and the scale, which photos alone can't give. GTSAM solves the problem with the Levenberg-Marquardt method.

## Run it

```bash
pip install gtsam "opencv-python<5" numpy matplotlib open3d
python SFM_main.py
```

The script opens the matches and the plots one after another. Close each window to continue. `SFM_main.ipynb` has the same code with saved output.

## Limitations

- **The camera matrix is a guess.** The focal length is set to 1,500 px and is not calibrated, so the shape can be distorted.
- **The scale is arbitrary.** The axes in the plots are not in meters.
- **Wrong matches stay in.** The projection factors have no robust loss, so a few outliers pull on the result.
- **Only neighboring photos are matched.** There is no loop closure.

## Files

- `SFM_main.py`: the whole pipeline
- `SFM_main.ipynb`: the notebook version
- `buddha_images/`: the 24 photos
- `Results/`: the plots
