# wakaoshiAR2

和歌山市子・和歌浦和歌子が動く等身大AR（キャラ身長 160cm）。
まばたき・呼吸・揺れを常時、ときどき笑顔と「手を振る」動きをします（24秒ループ）。

- `index.html` … ARページ。iPhone/iPad は AR Quick Look（USDZ）、Android は Scene Viewer / WebXR（GLB）
- `preview.html` … PC でアニメーションを確認するページ
- `out/<name>.glb` / `out/<name>.usdz` … 3Dモデル（1枚絵＋ボーン変形＋表情差分）

## 作り方

```
py tools/build_rig.py ichiko --frames   # GLB と確認用動画 out/ichiko_preview.mp4
py tools/build_rig.py wakako --frames
py tools/export_usdz.py                 # USDZ（UsdSkel）を書き出して検証
py tools/check_glb.py ichiko            # GLB のアニメを読み戻して検証
py tools/check_usdz.py                  # USDZ を UsdSkel でスキニングして検証
```

キャラごとの座標（目・口・ボーンの支点・動かす範囲）と動きのタイミングは `tools/characters.py`。
必要なもの: Python 3, numpy, opencv-python, pillow, usd-core
