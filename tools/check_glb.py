"""py tools/check_glb.py <キャラ名>  … GLB の整合性チェック: アクセサ範囲・ジョイント番号・ウェイト合計、
そして GLB のアニメを読み戻してスキニングし、build_rig の計算と一致するか確かめる。"""
import json, struct, sys, os
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import build_rig as br

CT = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


def load(path):
    d = open(path, 'rb').read()
    magic, ver, total = struct.unpack('<III', d[:12])
    assert magic == 0x46546C67 and ver == 2 and total == len(d), 'header'
    jl, jt = struct.unpack('<II', d[12:20])
    g = json.loads(d[20:20 + jl])
    bl, bt = struct.unpack('<II', d[20 + jl:28 + jl])
    b = d[28 + jl:28 + jl + bl]
    assert len(b) == g['buffers'][0]['byteLength']
    return g, b


def acc(g, b, i):
    a = g['accessors'][i]
    v = g['bufferViews'][a['bufferView']]
    n = NC[a['type']]
    dt = CT[a['componentType']]
    assert v['byteOffset'] + v['byteLength'] <= len(b)
    assert a['count'] * n * np.dtype(dt).itemsize <= v['byteLength']
    arr = np.frombuffer(b, dt, a['count'] * n, v['byteOffset'] + a.get('byteOffset', 0))
    return arr.reshape(a['count'], n) if n > 1 else arr


def quat_mat(tr, q, s):
    return br.trs_matrix(np.array(tr, float), np.array(q, float), np.array(s, float))


def main(path):
    g, b = load(path)
    nj = len(g['skins'][0]['joints'])
    for m in g['meshes']:
        for p in m['primitives']:
            pos = acc(g, b, p['attributes']['POSITION'])
            j = acc(g, b, p['attributes']['JOINTS_0'])
            w = acc(g, b, p['attributes']['WEIGHTS_0'])
            idx = acc(g, b, p['indices'])
            assert j.max() < nj, 'joint index'
            assert np.allclose(w.sum(1), 1, atol=1e-4), 'weights'
            assert idx.max() < len(pos), 'indices'
            a = g['accessors'][p['attributes']['POSITION']]
            assert np.allclose(a['min'], pos.min(0)) and np.allclose(a['max'], pos.max(0))
    print('structure OK:', len(g['meshes']), 'meshes,', nj, 'joints,',
          len(g['animations'][0]['channels']), 'channels')

    # アニメを読み戻して t 秒の姿勢でスキニング → build_rig の行列と比較
    anim = g['animations'][0]
    for t in (0.0, 7.0, 16.0, 9.6 + 1.5 / 30):
        loc = {i: dict(translation=g['nodes'][i].get('translation', [0, 0, 0]),
                       rotation=g['nodes'][i].get('rotation', [0, 0, 0, 1]),
                       scale=g['nodes'][i].get('scale', [1, 1, 1])) for i in range(nj)}
        for ch in anim['channels']:
            s = anim['samplers'][ch['sampler']]
            times = acc(g, b, s['input'])
            vals = acc(g, b, s['output'])
            k = int(np.searchsorted(times, t, side='right') - 1)
            if s['interpolation'] == 'STEP' or k >= len(times) - 1:
                v = vals[k]
            else:
                f = (t - times[k]) / (times[k + 1] - times[k])
                v = vals[k] * (1 - f) + vals[k + 1] * f
            loc[ch['target']['node']][ch['target']['path']] = v.tolist()
        world = {}
        for i in range(nj):
            M = quat_mat(loc[i]['translation'], loc[i]['rotation'], loc[i]['scale'])
            par = [p for p in range(nj) if i in g['nodes'][p].get('children', [])]
            world[i] = world[par[0]] @ M if par else M
        ibm = acc(g, b, g['skins'][0]['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1)
        mats = [world[i] @ ibm[i] for i in range(nj)]
        ref = br.skin_mats(t)
        err = 0
        for i in range(nj):
            R = ref[i].copy()
            R[:3, 3] *= 0.01
            err = max(err, np.abs(mats[i] - R).max())
        print(f't={t:5.2f}s  max |GLB - rig| = {err:.2e}')


if __name__ == '__main__':
    name = sys.argv[1] if len(sys.argv) > 1 else 'ichiko'
    br.use(name)
    main(os.path.join(br.OUT, f'{name}.glb'))
