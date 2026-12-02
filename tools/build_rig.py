"""キャラ画像から 2D パペット（ボーン変形 + 表情差分）を作り、GLB と確認用動画を書き出す。

使い方:
  py tools/build_rig.py ichiko             → out/ichiko.glb
  py tools/build_rig.py wakako --frames    → out/wakako.glb と確認用の out/wakako_preview.mp4
キャラごとの座標や動きは tools/characters.py にある。

座標は特記なき限り「元画像(クロップ後)のピクセル座標」(x右, y下)。
ワールド座標は cm, Y上, 足元(FLOOR)が原点。
"""
import argparse, json, math, os, struct
import numpy as np
import cv2
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'out')
FPS = 30
LOOP = 24.0                  # アニメ1周の長さ(秒)
OVERLAY_JOINTS = ['eyeHalf', 'eyeClosed', 'smile']

from characters import CHARACTERS

# use() でキャラを選ぶと、以下のグローバルが設定される
C = None
NAME = SRC = CROP = None
TOP_HEAD = FLOOR = CUT = CX = UP = GRID = 0
K = 1.0
FACE = EYES = JOINTS = JI = None


def use(name):
    """キャラクター設定を読み込む（characters.py）"""
    global C, NAME, SRC, CROP, TOP_HEAD, FLOOR, CUT, K, CX, UP, GRID, FACE, EYES, JOINTS, JI
    C = CHARACTERS[name]
    NAME = name
    SRC = os.path.join(ROOT, 'src', C['src'])
    CROP = C['crop']
    TOP_HEAD, FLOOR, CUT = C['top_head'], C['floor'], C['cut']
    K = 160.0 / (FLOOR - TOP_HEAD)       # cm / px（頭頂〜足元 = 160cm）
    CX, UP, GRID = C['cx'], C['up'], C['grid']
    FACE, EYES = C['face'], C['eyes']
    pv = C['pivots']
    # name, parent, pivot(px)
    JOINTS = [
        ('root', None, (CX, FLOOR)),
        ('body', 'root', pv['body']),
        ('chest', 'body', pv['chest']),
        ('head', 'chest', pv['head']),
        ('arms', 'body', pv['arms']),
        ('eyeHalf', 'head', pv['face']),
        ('eyeClosed', 'head', pv['face']),
        ('smile', 'head', pv['face']),
    ]
    JI = {n: i for i, (n, _, _) in enumerate(JOINTS)}


def to_world(x, y, z=0.0):
    return np.array([(x - CX) * K, (FLOOR - y) * K, z])


# ---------------------------------------------------------------- 画像
def load_base():
    im = Image.open(SRC).convert('RGBA')
    if CROP:
        im = im.crop(CROP)
    a = np.array(im)[:CUT].copy()
    return a


def upscale(rgba, f):
    x = rgba.astype(np.float32) / 255
    al = x[..., 3:4]
    pm = np.concatenate([x[..., :3] * al, al], -1)
    up = np.clip(cv2.resize(pm, None, fx=f, fy=f, interpolation=cv2.INTER_LANCZOS4), 0, 1)
    al = up[..., 3:4]
    rgb = up[..., :3] / np.maximum(al, 1e-4)
    # 透明部分にも近傍の色を流し込む（縁の黒ずみ防止）
    blur_pm = cv2.GaussianBlur(up, (0, 0), 6)
    fill = blur_pm[..., :3] / np.maximum(blur_pm[..., 3:4], 1e-4)
    rgb = np.where(al > 0.02, rgb, fill)
    out = np.concatenate([np.clip(rgb, 0, 1), al], -1)
    return (out * 255 + 0.5).astype(np.uint8)


# ---------------------------------------------------------------- 表情差分
LASH = (52, 30, 44)
SS = 6  # スーパーサンプリング倍率


def bezier(p0, c, p1, n=24):
    t = np.linspace(0, 1, n)[:, None]
    p0, c, p1 = map(np.array, (p0, c, p1))
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * c + t ** 2 * p1


class Painter:
    """FACE 範囲（UP倍）に、元画像座標で描く"""

    def __init__(self, crop):
        self.img = crop.astype(np.float32)          # h x w x 4 (UP倍)
        self.h, self.w = crop.shape[:2]

    def P(self, pts):
        s = UP * SS
        return [((x - FACE[0]) * s, (y - FACE[1]) * s) for x, y in pts]

    def _layer(self):
        return Image.new('L', (self.w * SS, self.h * SS), 0)

    def _apply(self, layer, color, opacity=1.0, keep=None):
        m = np.asarray(layer.resize((self.w, self.h), Image.LANCZOS)).astype(np.float32) / 255 * opacity
        if keep is not None:
            m = m * (1 - keep)
        m = m[..., None]
        col = color if isinstance(color, np.ndarray) else np.array(color, np.float32)   # 色 or 画像
        self.img[..., :3] = self.img[..., :3] * (1 - m) + col * m

    def fill(self, pts, color, opacity=1.0, feather=0, keep=None):
        L = self._layer()
        ImageDraw.Draw(L).polygon(self.P(pts), fill=255)
        if feather:
            from PIL import ImageFilter
            L = L.filter(ImageFilter.GaussianBlur(feather * UP * SS))
        self._apply(L, color, opacity, keep)

    def line(self, pts, color, width, opacity=1.0):
        L = self._layer()
        d = ImageDraw.Draw(L)
        P = self.P(pts)
        wpx = width * UP * SS
        d.line(P, fill=255, width=int(wpx), joint='curve')
        r = wpx / 2
        for x, y in (P[0], P[-1]):
            d.ellipse([x - r, y - r, x + r, y + r], fill=255)
        self._apply(L, color, opacity)

    def tapered(self, pts, color, w0, w1, opacity=1.0):
        """太さが w0→w1 に変わる線（まつ毛用）"""
        L = self._layer()
        d = ImageDraw.Draw(L)
        P = self.P(pts)
        n = len(P)
        for i, (x, y) in enumerate(P):
            r = (w0 + (w1 - w0) * i / (n - 1)) * UP * SS / 2
            d.ellipse([x - r, y - r, x + r, y + r], fill=255)
        self._apply(L, color, opacity)


def skin_color(crop2x, eye):
    """目の周りの肌色（中央値）"""
    h, w = crop2x.shape[:2]
    m = np.zeros((h, w), np.uint8)
    P = np.array([((x - FACE[0]) * UP, (y - FACE[1]) * UP) for x, y in eye['poly']], np.int32)
    cv2.fillPoly(m, [P], 255)
    ring = cv2.dilate(m, np.ones((9, 9), np.uint8)) & ~cv2.dilate(m, np.ones((3, 3), np.uint8))
    px = crop2x[ring > 0][:, :3].astype(int)
    lum = px.mean(1)
    px = px[(lum > 215) & (px[:, 0] > px[:, 2])]
    return tuple(np.median(px, 0).tolist())


def hair_keep(crop, poly):
    """目の範囲にかかる髪（紫系）のうち、目の外の髪とつながっている部分 = 塗らずに残す"""
    c = crop[..., :3].astype(int)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    lum = c.mean(-1)
    hair = ((b > g + 20) & (r > g + 15) & (np.abs(r - b) < 45) & (lum > 90)).astype(np.uint8)
    inside = np.zeros(hair.shape, np.uint8)
    P = np.array([((x - FACE[0]) * UP, (y - FACE[1]) * UP) for x, y in poly], np.int32)
    cv2.fillPoly(inside, [P], 1)
    n, lab = cv2.connectedComponents(hair, connectivity=8)
    outside_ids = np.unique(lab[(hair > 0) & (inside == 0)])
    keep = np.isin(lab, outside_ids[outside_ids > 0]).astype(np.float32)
    return np.clip(cv2.GaussianBlur(keep, (0, 0), 0.6) * 1.3, 0, 1)


def eyelid_fill(crop, poly, skin):
    c = crop[..., :3].copy()
    r, g, b = [c[..., i].astype(int) for i in range(3)]
    dark_or_hair = (c.mean(-1) < 200) | ((b > g + 20) & (r > g + 15))
    c[dark_or_hair] = np.array(skin, np.uint8)
    m = np.zeros(c.shape[:2], np.uint8)
    P = np.array([((x - FACE[0]) * UP, (y - FACE[1]) * UP) for x, y in poly], np.int32)
    cv2.fillPoly(m, [P], 255)
    m = cv2.dilate(m, np.ones((5, 5), np.uint8))
    out = cv2.inpaint(c, m, 6, cv2.INPAINT_TELEA)
    return cv2.GaussianBlur(out, (0, 0), 1.5).astype(np.float32)


def make_overlays(base2x):
    x0, y0, x1, y1 = [v * UP for v in FACE]
    crop = base2x[y0:y1, x0:x1].copy()
    skins = {k: skin_color(crop, e) for k, e in EYES.items()}

    st = C['eye_style']
    lw = st['lw']
    keeps = {k: (hair_keep(crop, e['poly']) if st.get('keep_hair') else None) for k, e in EYES.items()}
    if st.get('keep_hair'):
        # 目の部分を周りの肌から補間した「まぶた」の色（髪色は混ぜない）
        skins = {k: eyelid_fill(crop, e['poly'], skins[k]) for k, e in EYES.items()}

    def eye_closed(p, k, e, smile=False):
        p.fill(e['poly'], skins[k], keep=keeps[k])
        o, i = np.array(e['outer']), np.array(e['inner'])
        mid = (o + i) / 2
        sh = st['smile_shift'] * (1 if o[0] < i[0] else -1)
        if smile:   # ∩ 形の笑い目
            pts = bezier(o + (sh, 0), mid + (0, st['arch']), i + (0, st['smile_shift']))
            p.tapered(pts, LASH, 2.0 * lw, 1.4 * lw)
        else:       # 下向きに弧を描く閉じ目
            pts = bezier(o, mid + (0, st['sag']), i)
            p.tapered(pts, LASH, 2.1 * lw, 1.2 * lw)
            flick = [tuple(o), tuple(o + np.array(e['flick']))]
            p.tapered(np.array(flick), LASH, 1.6 * lw, 0.6 * lw)

    def eye_half(p, k, e):
        o, i = np.array(e['outer']), np.array(e['inner'])
        mid = (o + i) / 2
        lid = bezier(o, mid + (0, st['half']), i)
        poly = e['poly']
        # まぶたより上側の目の領域を肌で埋める
        upper = [pt for pt in poly if pt[1] < np.interp(pt[0], *zip(*sorted(map(tuple, lid))))]
        region = [tuple(o)] + sorted(upper, key=lambda q: q[0], reverse=(o[0] > i[0])) + [tuple(i)]
        region = region + [tuple(q) for q in lid[::-1]]
        p.fill(region, skins[k], keep=keeps[k])
        p.tapered(lid, LASH, 2.4 * lw, 1.5 * lw)
        flick = [tuple(o), tuple(o + 0.88 * np.array(e['flick']))]
        p.tapered(np.array(flick), LASH, 1.4 * lw, 0.6 * lw)

    tiles = []
    # 0: 半目
    p = Painter(crop)
    for k, e in EYES.items():
        eye_half(p, k, e)
    tiles.append(p.img)
    # 1: 閉じ目
    p = Painter(crop)
    for k, e in EYES.items():
        eye_closed(p, k, e)
    tiles.append(p.img)
    # 2: 笑顔（笑い目 + 開いた口 + 頬染め）
    p = Painter(crop)
    for k, e in EYES.items():
        eye_closed(p, k, e, smile=True)
    sk = skin_color(crop, EYES['L'])
    m = C['mouth']
    p.fill(m['erase'], sk, feather=m['erase_feather'])   # 元の口を消す
    top = bezier(*m['top'])
    bot = bezier(*m['bot'])
    mouth = [tuple(q) for q in top] + [tuple(q) for q in bot[1:]]
    p.fill(mouth, (128, 42, 58))
    tongue = [tuple(q) for q in bezier(*m['tongue_top'])] + [tuple(q) for q in bezier(*m['tongue_bot'])[1:]]
    p.fill(tongue, (232, 120, 132))
    p.line([tuple(q) for q in top], (95, 38, 50), 1.1 * m['lw'])
    p.line([tuple(q) for q in bot], (110, 45, 58), 0.8 * m['lw'], opacity=0.8)
    # 頬染め
    for c, r, ang in C['blush']:
        a = math.radians(ang)
        pts = [(c[0] + r[0] * math.cos(t) * math.cos(a) - r[1] * math.sin(t) * math.sin(a),
                c[1] + r[0] * math.cos(t) * math.sin(a) + r[1] * math.sin(t) * math.cos(a))
               for t in np.linspace(0, 2 * math.pi, 40)]
        p.fill(pts, (255, 140, 155), opacity=0.45, feather=C['blush_feather'])
    tiles.append(p.img)

    out = []
    for t in tiles:
        t = np.clip(t + 0.5, 0, 255).astype(np.uint8)
        diff = np.abs(t[..., :3].astype(int) - crop[..., :3].astype(int)).max(-1) > 3
        mask = cv2.dilate(diff.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        t[..., 3] = np.where(mask & (crop[..., 3] > 250), 255, 0)
        out.append(t)
    return out   # 各 (h, w, 4)


# ---------------------------------------------------------------- ボーン
def joint_paths():
    paths = []
    for n, par, _ in JOINTS:
        paths.append(n if par is None else paths[JI[par]] + '/' + n)
    return paths


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def poly_falloff(shape, poly, falloff):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.array(poly, np.int32)], 1)
    d = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    return 1 - smoothstep(0, falloff, d)


def poly_soft(shape, poly, sigma):
    """多角形の内側=1、外へ約 2σ でなめらかに 0（角でも折れが出ない）"""
    m = np.zeros(shape, np.float32)
    cv2.fillPoly(m, [np.array(poly, np.int32)], 1.0)
    return np.clip(cv2.GaussianBlur(m, (0, 0), sigma) * 2, 0, 1)


def weight_maps(H, W):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # 頭: 楕円
    cx, cy, rx, ry, d0, d1 = C['head_ellipse']
    d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    w_head = 1 - smoothstep(d0, d1, d)
    # 胸（呼吸）: 腰より上
    w_chest = 1 - smoothstep(*C['chest_y'], yy)
    # 手を振るときに動く範囲
    parts = []
    for poly, sigma, f, grad in C['arms']:
        w = poly_soft((H, W), poly, sigma) * f
        if grad:
            w *= 1 - smoothstep(grad[0], grad[1], yy) * grad[2]
        parts.append(w)
    w_arms = np.maximum.reduce(parts)
    return w_head, w_chest, w_arms


def skin_weights(px, maps):
    """px: (N,2) → joint indices (N,4), weights (N,4)"""
    w_head, w_chest, w_arms = maps
    H, W = w_head.shape
    xi = np.clip(np.round(px[:, 0]).astype(int), 0, W - 1)
    yi = np.clip(np.round(px[:, 1]).astype(int), 0, H - 1)
    s, h, c = w_arms[yi, xi], w_head[yi, xi], w_chest[yi, xi]
    rem = 1 - s
    wh = rem * h
    wc = rem * (1 - h) * c
    wb = rem * (1 - h) * (1 - c)
    w = np.stack([wb, wc, wh, s], 1).astype(np.float32)
    w /= w.sum(1, keepdims=True)
    j = np.tile(np.array([JI['body'], JI['chest'], JI['head'], JI['arms']], np.uint16), (len(px), 1))
    return j, w


# ---------------------------------------------------------------- アニメーション
def ease_window(t, a, b, r=0.35):
    return float(smoothstep(a, a + r, t) * (1 - smoothstep(b - r, b, t)))


def pose(t):
    """各ジョイントのローカル変形の「アニメ分」: dict name -> (dx,dy 世界cm, 角度deg, sx, sy)"""
    tau = 2 * math.pi
    breath = math.sin(tau * t / 4.0)
    smile = max(ease_window(t, a, b) for a, b in C['smiles'])
    p = {n: [0.0, 0.0, 0.0, 1.0, 1.0] for n, _, _ in JOINTS}
    p['body'][2] = 0.45 * math.sin(tau * t / 12.0)
    p['chest'][2] = 0.35 * math.sin(tau * t / 8.0 + 1.0)
    p['chest'][3] = 1 + 0.004 * breath
    p['chest'][4] = 1 + 0.013 * breath
    p['head'][2] = 1.1 * math.sin(tau * t / 6.0 + 0.5) + 3.0 * smile
    # 手を振る（杖・メガホンごと）
    a, b, n = C['wave_time']
    wv = C['wave']
    s = 0.0
    if a <= t <= b:
        ph = (t - a) / (b - a) * n
        s = (0.5 - 0.5 * math.cos(tau * ph)) * smoothstep(0, 0.15, ph)
        p['body'][1] += wv['bounce'] * K * (0.5 - 0.5 * math.cos(tau * ph))       # 体も少し弾む
    p['arms'][0] = wv['dir'][0] * wv['amp'] * s * K
    p['arms'][1] = -wv['dir'][1] * wv['amp'] * s * K
    p['arms'][2] = wv['rot'] * s
    # 表情差分（表示=1, 非表示=0）
    vis = {'eyeHalf': 0, 'eyeClosed': 0, 'smile': 1 if smile > 0.5 else 0}
    if not vis['smile']:
        for b0 in C['blinks']:
            dt = t - b0 + 1e-6
            if 0 <= dt < 1 / 30 or 3 / 30 <= dt < 4 / 30:
                vis['eyeHalf'] = 1
            elif 1 / 30 <= dt < 3 / 30:
                vis['eyeClosed'] = 1
    for k, v in vis.items():
        p[k][3] = p[k][4] = 1.0 if v else 1e-4
    return p


def rest_local():
    out = []
    for n, par, pv in JOINTS:
        w = to_world(*pv)
        if par is not None:
            w = w - to_world(*JOINTS[JI[par]][2])
        out.append(w)
    return out


def local_trs(t):
    """各ジョイントのローカル TRS（translation cm, quaternion xyzw, scale）"""
    p = pose(t)
    rl = rest_local()
    res = []
    for i, (n, _, _) in enumerate(JOINTS):
        dx, dy, ang, sx, sy = p[n]
        tr = rl[i] + np.array([dx, dy, 0])
        h = math.radians(ang) / 2
        q = np.array([0, 0, math.sin(h), math.cos(h)])
        res.append((tr, q, np.array([sx, sy, 1.0])))
    return res


def trs_matrix(tr, q, s):
    x, y, z, w = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    M = np.eye(4)
    M[:3, :3] = R * s[None, :]
    M[:3, 3] = tr
    return M


def skin_mats(t):
    loc = local_trs(t)
    world = []
    for i, (n, par, pv) in enumerate(JOINTS):
        M = trs_matrix(*loc[i])
        world.append(M if par is None else world[JI[par]] @ M)
    mats = []
    for i, (n, _, pv) in enumerate(JOINTS):
        ib = np.eye(4)
        ib[:3, 3] = -to_world(*pv)
        mats.append(world[i] @ ib)
    return mats


# ---------------------------------------------------------------- メッシュ
def build_mesh(base):
    H, W = base.shape[:2]
    occ = cv2.dilate((base[..., 3] > 0).astype(np.uint8), np.ones((5, 5), np.uint8))
    nx, ny = W // GRID + 1, int(math.ceil(H / GRID)) + 1
    used = np.zeros((ny, nx), bool)
    cells = []
    for cy in range(ny - 1):
        for cx in range(nx - 1):
            if occ[cy * GRID:(cy + 1) * GRID, cx * GRID:(cx + 1) * GRID].any():
                cells.append((cx, cy))
                used[cy:cy + 2, cx:cx + 2] = True
    idx = -np.ones((ny, nx), np.int64)
    idx[used] = np.arange(used.sum())
    vy, vx = np.nonzero(used)
    px = np.stack([vx * GRID, vy * GRID], 1).astype(np.float32)
    tris = []
    for cx, cy in cells:
        a, b, c, d = idx[cy, cx], idx[cy, cx + 1], idx[cy + 1, cx + 1], idx[cy + 1, cx]
        tris += [(a, d, c), (a, c, b)]   # 正面(Z+)から見て反時計回り
    return px, np.array(tris, np.uint32), (W, H)


# ---------------------------------------------------------------- 確認用レンダラ
def render(base2x, overlays, maps, t, pad=0):
    """各フレームを画像で描く（ボーン変形を逆写像で近似）"""
    H2, W2 = base2x.shape[:2]
    src = base2x.copy()
    p = pose(t)
    x0, y0, x1, y1 = [v * UP for v in FACE]
    y0, y1 = y0 + pad, y1 + pad
    for k, ov in zip(OVERLAY_JOINTS, overlays):
        if p[k][3] > 0.5:
            m = ov[..., 3:4] > 0
            src[y0:y1, x0:x1] = np.where(m, ov, src[y0:y1, x0:x1])
    # 粗い格子でボーン変形 → 画素の変位場
    gs = 4
    gy, gx = np.mgrid[0:(H2 - pad) // UP + gs:gs, 0:W2 // UP + gs:gs].astype(np.float32)
    pts = np.stack([gx.ravel(), gy.ravel()], 1)
    j, w = skin_weights(pts, maps)
    mats = skin_mats(t)
    P = np.stack([(pts[:, 0] - CX) * K, (FLOOR - pts[:, 1]) * K, np.zeros(len(pts)), np.ones(len(pts))], 1)
    out = np.zeros((len(pts), 4))
    for k in range(4):
        M = np.stack([mats[i] for i in j[:, k]])
        out += w[:, k:k + 1] * np.einsum('nij,nj->ni', M, P)
    nxp = out[:, 0] / K + CX
    nyp = FLOOR - out[:, 1] / K
    dx = (nxp - pts[:, 0]).reshape(gx.shape) * UP
    dy = (nyp - pts[:, 1]).reshape(gx.shape) * UP
    yy, xx = np.mgrid[0:H2, 0:W2].astype(np.float32)
    sx, sy = xx.copy(), yy.copy()
    for _ in range(4):   # x_src = x - d(x_src)
        u, v = (sx / UP) / gs, ((sy - pad) / UP) / gs
        ddx = cv2.remap(dx.astype(np.float32), u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ddy = cv2.remap(dy.astype(np.float32), u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        sx, sy = xx - ddx, yy - ddy
    return cv2.remap(src, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


# ---------------------------------------------------------------- GLB
def write_glb(path, px, tris, size, tex_png, back_png, atlas_png, atlas_n, maps):
    W, H = size
    bin_ = bytearray()
    views, accs = [], []

    def add_view(data, target=None):
        while len(bin_) % 4:
            bin_.append(0)
        off = len(bin_)
        bin_.extend(data)
        v = {'buffer': 0, 'byteOffset': off, 'byteLength': len(data)}
        if target:
            v['target'] = target
        views.append(v)
        return len(views) - 1

    def add_acc(arr, ctype, typ, target=None, minmax=False):
        arr = np.ascontiguousarray(arr)
        a = {'bufferView': add_view(arr.tobytes(), target), 'componentType': ctype,
             'count': int(arr.shape[0]), 'type': typ}
        if minmax:
            a['min'] = arr.min(0).tolist()
            a['max'] = arr.max(0).tolist()
        accs.append(a)
        return len(accs) - 1

    F, U16, U32 = 5126, 5123, 5125
    M2 = 0.01   # glTF は m 単位
    world = (np.stack([(px[:, 0] - CX) * K, (FLOOR - px[:, 1]) * K, np.zeros(len(px))], 1) * M2).astype(np.float32)
    uv = np.stack([px[:, 0] / W, px[:, 1] / H], 1).astype(np.float32)
    j, w = skin_weights(px, maps)
    back = world.copy()
    back[:, 2] = -0.2 * M2
    a_pos = add_acc(world, F, 'VEC3', 34962, True)
    a_bpos = add_acc(back, F, 'VEC3', 34962, True)
    a_uv = add_acc(uv, F, 'VEC2', 34962)
    a_j = add_acc(j, U16, 'VEC4', 34962)
    a_w = add_acc(w, F, 'VEC4', 34962)
    a_idx = add_acc(tris.reshape(-1), U32, 'SCALAR', 34963)
    a_bidx = add_acc(tris[:, ::-1].reshape(-1).copy(), U32, 'SCALAR', 34963)

    images = []
    for data in (tex_png, back_png, atlas_png):
        images.append({'bufferView': add_view(data), 'mimeType': 'image/png'})
    textures = [{'source': i, 'sampler': 0} for i in range(3)]
    unlit = {'KHR_materials_unlit': {}}
    materials = [
        {'name': 'Front', 'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}, 'metallicFactor': 0, 'roughnessFactor': 1},
         'alphaMode': 'MASK', 'alphaCutoff': 0.35, 'extensions': unlit},
        {'name': 'Back', 'pbrMetallicRoughness': {'baseColorTexture': {'index': 1}, 'metallicFactor': 0, 'roughnessFactor': 1},
         'alphaMode': 'MASK', 'alphaCutoff': 0.5, 'extensions': unlit},
        {'name': 'Face', 'pbrMetallicRoughness': {'baseColorTexture': {'index': 2}, 'metallicFactor': 0, 'roughnessFactor': 1},
         'alphaMode': 'MASK', 'alphaCutoff': 0.5, 'extensions': unlit},
    ]
    meshes = [{'name': 'Body', 'primitives': [
        {'attributes': {'POSITION': a_pos, 'TEXCOORD_0': a_uv, 'JOINTS_0': a_j, 'WEIGHTS_0': a_w}, 'indices': a_idx, 'material': 0},
        {'attributes': {'POSITION': a_bpos, 'TEXCOORD_0': a_uv, 'JOINTS_0': a_j, 'WEIGHTS_0': a_w}, 'indices': a_bidx, 'material': 1},
    ]}]
    # 表情差分のクアッド
    fx0, fy0, fx1, fy1 = FACE
    q = (np.array([to_world(fx0, fy1, 0.06), to_world(fx1, fy1, 0.06), to_world(fx1, fy0, 0.06), to_world(fx0, fy0, 0.06)]) * M2).astype(np.float32)
    qi = np.array([0, 1, 2, 0, 2, 3], np.uint32)
    a_q = add_acc(q, F, 'VEC3', 34962, True)
    a_qi = add_acc(qi, U32, 'SCALAR', 34963)
    a_qw = add_acc(np.tile(np.array([1, 0, 0, 0], np.float32), (4, 1)), F, 'VEC4', 34962)
    for k, name in enumerate(OVERLAY_JOINTS):
        u0, u1 = k / atlas_n, (k + 1) / atlas_n
        quv = np.array([[u0, 1], [u1, 1], [u1, 0], [u0, 0]], np.float32)
        a_quv = add_acc(quv, F, 'VEC2', 34962)
        a_qj = add_acc(np.tile(np.array([JI[name], 0, 0, 0], np.uint16), (4, 1)), U16, 'VEC4', 34962)
        meshes.append({'name': name, 'primitives': [
            {'attributes': {'POSITION': a_q, 'TEXCOORD_0': a_quv, 'JOINTS_0': a_qj, 'WEIGHTS_0': a_qw}, 'indices': a_qi, 'material': 2}]})

    # ノード: ジョイント → メッシュ
    rl = rest_local()
    nodes = []
    for i, (n, par, pv) in enumerate(JOINTS):
        node = {'name': n, 'translation': (rl[i] * M2).tolist()}
        kids = [c for c, (_, p2, _) in enumerate(JOINTS) if p2 == n]
        if kids:
            node['children'] = kids
        nodes.append(node)
    ibm = []
    for n, _, pv in JOINTS:
        m = np.eye(4)
        m[:3, 3] = -to_world(*pv) * M2
        ibm.append(m.T.reshape(-1))   # 列優先
    a_ibm = add_acc(np.array(ibm, np.float32), F, 'MAT4')
    skins = [{'joints': list(range(len(JOINTS))), 'inverseBindMatrices': a_ibm, 'skeleton': 0}]
    mesh_nodes = []
    for mi, m in enumerate(meshes):
        nodes.append({'name': m['name'], 'mesh': mi, 'skin': 0})
        mesh_nodes.append(len(nodes) - 1)

    # アニメーション
    N = int(round(LOOP * FPS))
    times = np.arange(N + 1, dtype=np.float32) / FPS
    frames = [local_trs(float(t) % LOOP) for t in times]
    a_t = add_acc(times[:, None], F, 'SCALAR', None, True)
    samplers, channels = [], []
    for i in range(len(JOINTS)):
        for chan, k, typ in (('translation', 0, 'VEC3'), ('rotation', 1, 'VEC4'), ('scale', 2, 'VEC3')):
            data = np.array([f[i][k] * (M2 if k == 0 else 1) for f in frames], np.float32)
            if np.allclose(data, data[0]) and chan != "scale":
                continue
            interp = 'STEP' if JOINTS[i][0] in OVERLAY_JOINTS else 'LINEAR'
            samplers.append({'input': a_t, 'output': add_acc(data, F, typ), 'interpolation': interp})
            channels.append({'sampler': len(samplers) - 1, 'target': {'node': i, 'path': chan}})
    animations = [{'name': 'idle', 'samplers': samplers, 'channels': channels}]

    gltf = {
        'asset': {'version': '2.0', 'generator': 'wakaoshiAR2 build_rig.py'},
        'extensionsUsed': ['KHR_materials_unlit'],
        'scene': 0, 'scenes': [{'nodes': [0] + mesh_nodes}],
        'nodes': nodes, 'meshes': meshes, 'skins': skins, 'animations': animations,
        'materials': materials, 'textures': textures, 'images': images,
        'samplers': [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 33071, 'wrapT': 33071}],
        'accessors': accs, 'bufferViews': views, 'buffers': [{'byteLength': 0}],
    }
    while len(bin_) % 4:
        bin_.append(0)
    gltf['buffers'][0]['byteLength'] = len(bin_)
    js = json.dumps(gltf, separators=(',', ':')).encode()
    js += b' ' * ((4 - len(js) % 4) % 4)
    total = 12 + 8 + len(js) + 8 + len(bin_)
    with open(path, 'wb') as f:
        f.write(struct.pack('<III', 0x46546C67, 2, total))
        f.write(struct.pack('<II', len(js), 0x4E4F534A) + js)
        f.write(struct.pack('<II', len(bin_), 0x004E4942) + bytes(bin_))


def png_bytes(arr):
    import io
    b = io.BytesIO()
    Image.fromarray(arr).save(b, 'PNG', optimize=True)
    return b.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('char', nargs='?', default='ichiko', choices=sorted(CHARACTERS))
    ap.add_argument('--frames', action='store_true', help='確認用のフレーム画像と動画を出力')
    a = ap.parse_args()
    use(a.char)
    os.makedirs(OUT, exist_ok=True)

    base = load_base()
    H, W = base.shape[:2]
    base2x = upscale(base, UP)
    overlays = make_overlays(base2x)
    atlas = np.concatenate(overlays, 1)
    back = base2x.copy()
    back[..., :3] = 215
    back[..., 3] = np.where(back[..., 3] > 127, 255, 0)
    maps = weight_maps(H, W)
    px, tris, size = build_mesh(base)

    Image.fromarray(base2x).save(os.path.join(OUT, f'{NAME}_tex.png'))
    Image.fromarray(atlas).save(os.path.join(OUT, f'{NAME}_face.png'))
    Image.fromarray(back).save(os.path.join(OUT, f'{NAME}_back.png'))
    write_glb(os.path.join(OUT, f'{NAME}.glb'), px, tris, size,
              png_bytes(base2x), png_bytes(back), png_bytes(atlas), len(overlays), maps)
    print(f'mesh: {len(px)} verts, {len(tris)} tris; size {W * K:.1f} x {H * K:.1f} cm')

    if a.frames:
        fd = os.path.join(OUT, 'frames', NAME)
        os.makedirs(fd, exist_ok=True)
        step = 2
        pad = 30 * UP   # 手を上げたときに上が切れないよう余白を足す
        vw, vh = base2x.shape[1] // 2, (base2x.shape[0] + pad) // 2
        vw, vh = vw - vw % 2, vh - vh % 2
        vid = cv2.VideoWriter(os.path.join(OUT, f'{NAME}_preview.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                              FPS / step, (vw, vh))
        for f in range(0, int(LOOP * FPS), step):
            img = render(np.pad(base2x, ((pad, 0), (0, 0), (0, 0))), overlays, maps, f / FPS, pad)
            bg = Image.new('RGBA', (img.shape[1], img.shape[0]), (255, 255, 255, 255))
            bg.alpha_composite(Image.fromarray(img))
            im = bg.convert('RGB')
            if f % 30 == 0:
                im.save(os.path.join(fd, f'f{f:04d}.png'))
            im = im.resize((vw, vh), Image.LANCZOS)
            vid.write(cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR))
        vid.release()
        print(f'frames + {NAME}_preview.mp4 written')


if __name__ == '__main__':
    main()
