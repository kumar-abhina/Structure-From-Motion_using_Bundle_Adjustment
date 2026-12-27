import pycolmap, sys, os, shutil, numpy as np
img, out = sys.argv[1:3]
shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
db=out+"/db.db"
pycolmap.extract_features(db, img, camera_mode=pycolmap.CameraMode.SINGLE)
pycolmap.match_exhaustive(db)
recs = pycolmap.incremental_mapping(db, img, out)
for k,r in recs.items(): print(k, r.summary())
r = max(recs.values(), key=lambda r:r.num_reg_images())
c = list(r.cameras.values())[0]; print(c)
ims = sorted(r.images.values(), key=lambda i:i.name)
T=[]; 
for i in ims:
    M=np.eye(4); M[:3]=i.cam_from_world().matrix(); T.append(np.linalg.inv(M))
np.savez(out+"/colmap.npz", T_w_c=np.array(T), names=[i.name for i in ims], params=c.params, X=np.array([p.xyz for p in r.points3D.values()]), rgb=np.array([p.color for p in r.points3D.values()]), track=np.array([p.track.length() for p in r.points3D.values()]))
