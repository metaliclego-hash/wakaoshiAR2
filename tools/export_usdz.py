"""build_rig.py と同じリグ・アニメを AR Quick Look 用の USDZ（UsdSkel）に書き出す。

使い方:  py tools/export_usdz.py wakako      → out/wakako.usdz
（先に build_rig.py で out/<name>_tex.png などを作っておくこと）
"""
import os, sys, shutil, tempfile
import numpy as np
from pxr import Usd, UsdGeom, UsdSkel, UsdShade, Sdf, Gf, Vt, UsdUtils

sys.path.insert(0, os.path.dirname(__file__))
import build_rig as br

Z_BACK = -0.2      # 裏面の奥行き(cm)
Z_FACE = 0.06      # 表情差分を手前に浮かせる量(cm)
ALPHA_CUT = 0.35   # これ未満のアルファは透明、以上は不透明


def make_material(stage, path, tex, threshold=None, constant=None):
    """板ポリ用の UsdPreviewSurface。色は発光(emissive)で出して照明の影響を受けにくくする"""
    mat = UsdShade.Material.Define(stage, path)
    st = UsdShade.Shader.Define(stage, f'{path}/UV')
    st.CreateIdAttr('UsdPrimvarReader_float2')
    st.CreateInput('varname', Sdf.ValueTypeNames.String).Set('st')
    st_out = st.CreateOutput('result', Sdf.ValueTypeNames.Float2)

    t = UsdShade.Shader.Define(stage, f'{path}/Tex')
    t.CreateIdAttr('UsdUVTexture')
    t.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(tex)
    t.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
    t.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('clamp')
    t.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('clamp')
    t.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
    rgb = t.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
    a = t.CreateOutput('a', Sdf.ValueTypeNames.Float)

    s = UsdShade.Shader.Define(stage, f'{path}/Surface')
    s.CreateIdAttr('UsdPreviewSurface')
    s.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
    if constant is None:
        s.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(rgb)
    else:
        s.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*constant))
    s.CreateInput('opacity', Sdf.ValueTypeNames.Float).ConnectToSource(a)
    if threshold is not None:
        s.CreateInput('opacityThreshold', Sdf.ValueTypeNames.Float).Set(threshold)
    s.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.0)
    s.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(1.0)
    s.CreateInput('useSpecularWorkflow', Sdf.ValueTypeNames.Int).Set(0)
    mat.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), 'surface')
    return mat


def make_mesh(stage, path, pts, faces, st, jidx, jw, elem, skel, mat):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray(faces.reshape(-1).astype(int).tolist()))
    m.CreateSubdivisionSchemeAttr('none')
    m.CreateDoubleSidedAttr(False)
    m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*pts.min(0).tolist()), Gf.Vec3f(*pts.max(0).tolist())]))
    pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(Vt.Vec2fArray.FromNumpy(st.astype(np.float32)))
    b = UsdSkel.BindingAPI.Apply(m.GetPrim())
    b.CreateSkeletonRel().SetTargets([skel.GetPath()])
    b.CreateGeomBindTransformAttr(Gf.Matrix4d(1))
    b.CreateJointIndicesPrimvar(False, elem).Set(Vt.IntArray(jidx.reshape(-1).astype(int).tolist()))
    b.CreateJointWeightsPrimvar(False, elem).Set(Vt.FloatArray(jw.reshape(-1).astype(float).tolist()))
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    return m


def export(name):
    br.use(name)
    base = br.load_base()
    H, W = base.shape[:2]
    maps = br.weight_maps(H, W)
    px, tris, _ = br.build_mesh(base)
    out = os.path.join(br.OUT, f'{name}.usdz')

    work = tempfile.mkdtemp(prefix='usdz_')
    texs = {k: f'{name}_{k}.png' for k in ('tex', 'back', 'face')}
    for f in texs.values():
        shutil.copy(os.path.join(br.OUT, f), os.path.join(work, f))
    usdc = os.path.join(work, f'{name}.usdc')

    stage = Usd.Stage.CreateNew(usdc)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)          # cm
    nf = int(round(br.LOOP * br.FPS))
    stage.SetTimeCodesPerSecond(br.FPS)
    stage.SetFramesPerSecond(br.FPS)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(nf)

    root = UsdGeom.Xform.Define(stage, '/Root')
    stage.SetDefaultPrim(root.GetPrim())
    UsdSkel.Root.Define(stage, '/Root/Char')

    # スケルトン
    skel = UsdSkel.Skeleton.Define(stage, '/Root/Char/Skel')
    paths = br.joint_paths()
    skel.CreateJointsAttr(Vt.TokenArray(paths))
    bind, rest = [], []
    rl = br.rest_local()
    for i, (n, _, pv) in enumerate(br.JOINTS):
        bind.append(Gf.Matrix4d(1).SetTranslate(Gf.Vec3d(*br.to_world(*pv).tolist())))
        rest.append(Gf.Matrix4d(1).SetTranslate(Gf.Vec3d(*rl[i].tolist())))
    skel.CreateBindTransformsAttr(Vt.Matrix4dArray(bind))
    skel.CreateRestTransformsAttr(Vt.Matrix4dArray(rest))

    # アニメーション（毎フレームのサンプル）
    anim = UsdSkel.Animation.Define(stage, '/Root/Char/Skel/Anim')
    anim.CreateJointsAttr(Vt.TokenArray(paths))
    ta, ra, sa = anim.CreateTranslationsAttr(), anim.CreateRotationsAttr(), anim.CreateScalesAttr()
    for f in range(nf + 1):
        loc = br.local_trs((f / br.FPS) % br.LOOP)
        ta.Set(Vt.Vec3fArray([Gf.Vec3f(*tr.tolist()) for tr, _, _ in loc]), f)
        ra.Set(Vt.QuatfArray([Gf.Quatf(float(q[3]), Gf.Vec3f(float(q[0]), float(q[1]), float(q[2]))) for _, q, _ in loc]), f)
        sa.Set(Vt.Vec3hArray([Gf.Vec3h(*[float(v) for v in s]) for _, _, s in loc]), f)
    UsdSkel.BindingAPI.Apply(skel.GetPrim()).CreateAnimationSourceRel().SetTargets([anim.GetPath()])

    # マテリアル
    # 半透明(ブレンド)にすると AR Quick Look では暗い色が透けるため、切り抜き(2値)にする
    m_front = make_material(stage, '/Root/Char/Materials/Front', texs['tex'], threshold=ALPHA_CUT)
    m_back = make_material(stage, '/Root/Char/Materials/Back', texs['back'], threshold=0.5, constant=(0.84, 0.84, 0.84))
    m_face = make_material(stage, '/Root/Char/Materials/Face', texs['face'], threshold=0.5)

    # 本体（表・裏）
    pos = np.stack([(px[:, 0] - br.CX) * br.K, (br.FLOOR - px[:, 1]) * br.K, np.zeros(len(px))], 1)
    st = np.stack([px[:, 0] / W, 1 - px[:, 1] / H], 1)
    j, w = br.skin_weights(px, maps)
    make_mesh(stage, '/Root/Char/Front', pos, tris, st, j, w, 4, skel, m_front)
    back = pos.copy()
    back[:, 2] = Z_BACK
    make_mesh(stage, '/Root/Char/Back', back, tris[:, ::-1], st, j, w, 4, skel, m_back)

    # 表情差分（各ジョイントに 100% 追従するクアッド）
    fx0, fy0, fx1, fy1 = br.FACE
    q = np.array([br.to_world(fx0, fy1, Z_FACE), br.to_world(fx1, fy1, Z_FACE),
                  br.to_world(fx1, fy0, Z_FACE), br.to_world(fx0, fy0, Z_FACE)])
    qf = np.array([[0, 1, 2], [0, 2, 3]])
    n = len(br.OVERLAY_JOINTS)
    for k, jn in enumerate(br.OVERLAY_JOINTS):
        u0, u1 = k / n, (k + 1) / n
        quv = np.array([[u0, 0], [u1, 0], [u1, 1], [u0, 1]])
        make_mesh(stage, f'/Root/Char/{jn}', q, qf, quv, np.full((4, 1), br.JI[jn]), np.ones((4, 1)), 1, skel, m_face)

    stage.GetRootLayer().Save()
    if os.path.exists(out):
        os.remove(out)
    ok = UsdUtils.CreateNewARKitUsdzPackage(Sdf.AssetPath(usdc), out)
    shutil.rmtree(work, ignore_errors=True)
    print(f'{out}: {"ok" if ok else "FAILED"} ({os.path.getsize(out) / 1e6:.1f} MB)')
    return out


def check(path):
    """USD 標準の全バリデータ + ARKit の USDZ 要件（無圧縮・64バイト境界・先頭が usdc・png/usdc のみ）"""
    import zipfile, struct
    from pxr import UsdValidation
    problems = []
    ctx = UsdValidation.ValidationContext(UsdValidation.ValidationRegistry().GetOrLoadAllValidators())
    for e in ctx.Validate(Usd.Stage.Open(path)):
        problems.append(f'{e.GetName()}: {e.GetMessage()[:200]}')
    raw = open(path, 'rb').read()
    with zipfile.ZipFile(path) as z:
        infos = z.infolist()
        if not infos[0].filename.endswith('.usdc'):
            problems.append('first file is not the usdc layer')
        for i in infos:
            if i.compress_type != zipfile.ZIP_STORED:
                problems.append(f'{i.filename}: compressed')
            if not i.filename.lower().endswith(('.usdc', '.png', '.jpg')):
                problems.append(f'{i.filename}: type not allowed by ARKit')
            n, e = struct.unpack('<HH', raw[i.header_offset + 26:i.header_offset + 30])
            if (i.header_offset + 30 + n + e) % 64:
                problems.append(f'{i.filename}: data not 64-byte aligned')
    for p in problems:
        print('  ', p)
    print('USDZ check:', 'PASS' if not problems else 'FAIL')
    return not problems


if __name__ == '__main__':
    names = sys.argv[1:] or ['ichiko', 'wakako']
    for nm in names:
        check(export(nm))
