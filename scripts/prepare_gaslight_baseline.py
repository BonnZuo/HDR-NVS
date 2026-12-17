"""Prepare a GaSLight COLMAP scene with only the same fixed-exposure training views."""
import argparse,json,struct,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.spatial.transform import Rotation
from plyfile import PlyData,PlyElement
from hdr_nvs.data import SceneDataset


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default='/home/intern/HDR-GS/data_hdr/synthetic/dog')
    p.add_argument('--output',default='outputs/phase2/gaslight_scene')
    p.add_argument('--image-glob',default='*_3.png')
    args=p.parse_args();scene=SceneDataset(args.source,800,args.image_glob,eval_every=8)
    root=Path(args.output).resolve();imgs=root/'images';hdr=root/'hdr';sp=root/'sparse/0'
    imgs.mkdir(parents=True,exist_ok=True);hdr.mkdir(parents=True,exist_ok=True);sp.mkdir(parents=True,exist_ok=True)
    with (sp/'cameras.bin').open('wb') as fc,(sp/'images.bin').open('wb') as fi:
        fc.write(struct.pack('<Q',len(scene.train)));fi.write(struct.pack('<Q',len(scene.train)))
        for idx,obs in enumerate(scene.train,1):
            c=obs.camera;k=c.intrinsics.numpy();w,h=c.width,c.height
            fc.write(struct.pack('<iiQQ4d',idx,1,w,h,k[0,0],k[1,1],k[0,2],k[1,2]))
            pose=c.world_to_camera.numpy();q=Rotation.from_matrix(pose[:3,:3]).as_quat();q=[q[3],q[0],q[1],q[2]]
            fi.write(struct.pack('<i7di',idx,*q,*pose[:3,3],idx))
            fi.write(c.name.encode('utf8')+b'\0');fi.write(struct.pack('<Q',0))
            link=imgs/Path(c.name).name
            if not link.exists():link.symlink_to(obs.image_path)
    points=scene.points.numpy();colors=scene.colors.numpy()
    vertex=np.empty(len(points),dtype=[(k,'f4') for k in ('x','y','z','nx','ny','nz','red','green','blue')])
    for i,k in enumerate(('x','y','z')):vertex[k]=points[:,i]
    for k in ('nx','ny','nz'):vertex[k]=0
    for i,k in enumerate(('red','green','blue')):vertex[k]=colors[:,i]
    PlyData([PlyElement.describe(vertex,'vertex')]).write(str(sp/'points3D.ply'))
    manifest={'source':str(scene.root),'training_views':[v.camera.name for v in scene.train],
              'heldout_views':[v.camera.name for v in scene.test],
              'note':'Known fixed COLMAP poses and SfM initialization. No heldout LDR/HDR is passed to GaSLight training.'}
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'train':len(scene.train),'heldout':len(scene.test),'points':len(points),'path':str(root)}))

if __name__=='__main__':main()
