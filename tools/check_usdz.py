"""py tools/check_usdz.py <キャラ名> … USDZ を UsdSkel で実際にスキニングし、build_rig の計算と一致するか確かめる"""
import os, sys
import numpy as np
from pxr import Usd, UsdSkel, UsdGeom, Vt

sys.path.insert(0, os.path.dirname(__file__))
import build_rig as br


def main(name):
    br.use(name)
    st = Usd.Stage.Open(os.path.join(br.OUT, f'{name}.usdz'))
    cache = UsdSkel.Cache()
    root = UsdSkel.Root(st.GetPrimAtPath('/Root/Char'))
    cache.Populate(root, Usd.TraverseInstanceProxies())
    for t in (0.0, 7.0, 16.0, 9.6 + 1.5 / 30):
        f = round(t * br.FPS, 6)
        worst = 0
        for b in cache.ComputeSkelBindings(root, Usd.TraverseInstanceProxies()):
            skq = cache.GetSkelQuery(b.GetSkeleton())
            xf = skq.ComputeSkinningTransforms(f)
            for target in b.GetSkinningTargets():
                mesh = UsdGeom.Mesh(target.GetPrim())
                pts = mesh.GetPointsAttr().Get()
                sk = Vt.Vec3fArray(pts)
                target.ComputeSkinnedPoints(xf, sk, f)
                P = np.array(pts, float)
                S = np.array(sk, float)
                # build_rig 側の計算
                ji = np.array(target.GetJointIndicesPrimvar().Get()).reshape(len(P), -1)
                jw = np.array(target.GetJointWeightsPrimvar().Get()).reshape(len(P), -1)
                mats = br.skin_mats(t)
                ref = np.zeros((len(P), 3))
                H = np.c_[P, np.ones(len(P))]
                for k in range(ji.shape[1]):
                    M = np.stack([mats[i] for i in ji[:, k]])
                    ref += jw[:, k:k + 1] * np.einsum('nij,nj->ni', M, H)[:, :3]
                worst = max(worst, np.abs(S - ref).max())
        print(f'{name} t={t:5.2f}s  max |USD skinned - rig| = {worst:.2e} cm')


if __name__ == '__main__':
    for n in sys.argv[1:] or ['ichiko', 'wakako']:
        main(n)
