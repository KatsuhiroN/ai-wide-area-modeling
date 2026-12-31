# Spirula Studio: 何が取れて何が取れないか

[Spirula Studio](https://github.com/harry7557558/spirula-studio) **v2026.12.15 以降**が必要です（`spirula render` と `spirula export` がこの版で入りました）。このスキルは MCP を使わず、**学習の結果フォルダのファイル**と**コマンド**で参照します。Spirula の画面を開いておく必要はなく、開いていても触りません。

- 実行ファイルの場所は、環境変数 `SPIRULA_EXE` か `setup_project.py --exe` で渡します。最初に `python spirula.py check <学習の結果フォルダ>` で、見つかった物を確認します。
- Spirula のソースには MCP サーバー（`tools/gui_mcp.py`）が付いていますが、**画面のボタンを押す・スクリーンショットを撮るための物**です。カメラの一覧や、カメラを指定したレンダリングはありません。モデリングには使いません。

## データの取り方
| 欲しいもの | 取り方 |
|---|---|
| 学習カメラの姿勢・写真・初期点群 | データセットの COLMAP（`config.json` の `data` が場所）を直接読む（`colmap_io.py`） |
| 3DGS 本体 | 結果フォルダの `.ply`（`<名前>.ply` か `<名前>_step-NNN.ply`）。`export_points.py P.json 3dgs` が読む。`.spz` / `.sog` / 圧縮 `.ply` / Y-up の `.ply` は `spirula export` で普通の `.ply` に直してから読む（自動） |
| 密な点群 | データセットの `dense` フォルダの `.ply`。`export_points.py P.json dense` がいちばん新しい物を読み、モデル座標に直す（下の「密な点群」） |
| 写真と同じ視点の 3DGS 画像 | `views.py P.json splat <set>`（中身は `spirula render`）。差分確認の要 |
| 任意の視点の 3DGS 画像 | `views.py P.json look ex,ey,ez tx,ty,tz [<set>]` |
| ユーザーが見ている視点 | ユーザーに 3D ビューで **Ctrl+1**（〜5）を押してもらい、`views.py P.json saved`。今の画面を直接読む方法は無い |
| ユーザーに場所を見せる | `views.py P.json show <set>` が書くカメラプロジェクトを、Spirula の画面にドロップしてもらう |
| 3DGS の動画 | `splat_path.py`（下） |

## 写真の場所
写真のフォルダは次の順に探します（`photos.py`）。COLMAP の画像名（`cam0/0001.jpg` など）は、このフォルダからの相対パスです。
1. `--images` で渡したフォルダ（渡したときはここだけ）
2. 学習の結果フォルダの `config.json` の `image_dir`（データセットの中の名前か、別の場所の絶対パス・相対パス）
3. データセットの `.spirula-dataset.json` の `folders.image_dir`（Spirula でデータセットを作ったとき）
4. 同じデータセットのほかの学習の `config.json`
5. データセットの `images`、データセットのフォルダそのもの

名前どおりの場所に無い写真は、これらのフォルダの下を探し、末尾から見てパスがいちばん合う物に対応付けます（後からサブフォルダに分けた、拡張子や大文字小文字が違う、など）。候補が並んだときと、フォルダ名が食い違うときは対応付けず、警告します。結果は `project.json` の `images_dir` と `photo_files` に入ります。比較画像の名前は、フォルダの区切りを `__` にします（`gs_cam0__0001.png`）。

## EXR の写真
写真を開く道具は、どれも EXR を直接読みます（`exr.py`、OpenImageIO を使用）。**JPEG や PNG の写しを作る必要はありません。**
- 初めて使うときだけ `python -m pip install OpenImageIO` が要ります（道具が案内を出して止まる）。すでにある `project.json` もそのまま使えます。ただし、歪みのあるレンズで設定が途中で止まっていた案件は、`setup_project.py` をもう一度実行します。
- 色は Spirula と同じ計算です。EXR は明るさに比例した値（リニア）として読み、ヘッダーの色域を sRGB に直します。学習の `config.json` に `image_color_is_linear`・`image_color_gamut`・`image_color_transfer` があれば、それに従います。
- 写真が暗いと、設定のときに目安の段数が出ます。`python photos.py P.json --exposure 3` で、道具が作る画像だけを明るくします。3DGS の画像の明るさは変わりません。`cmp_set.py` や `views.py select` で作ったセットには前の明るさが残るので、作り直します。
- EXR のファイルは、そのままでは画像として見られません。中を見るときは `gridcrop.py`（`--exposure` も使える）や `views.py find --out` の PNG で見ます。
- 自分でスクリプトを書くときは、`Image.open` の代わりに `exr.open_image(path)`、`cv2.imread` の代わりに `exr.imread(path)` を使います。`recipes/` の実例のスクリプトは EXR に対応していません。
- 歪みを直した写真（`pinhole/`）も EXR で、明るい所の値も残ります。圧縮は DWAB で、わずかに値が変わります（見た目では分からない程度）。
- EXR は読むのに時間がかかります（2,400 万画素で 1 枚 1 秒ほど）。

## 座標系
- **`.ply` の座標は、COLMAP の座標（raw）と同じとは限りません。** 原点から遠いシーンは学習の前に中心へずらされ（`scene_center`）、`relative_scale` を付けた学習では大きさも変わります。結果フォルダの `scene_transform.json` に `ply = scale · R @ raw + t` があり、`setup_project.py` が `project.json` の `splat.ply_from_raw` に写します。`.ply` だけを別の場所へ移すと、この情報が失われます。**`.ply` ではなく結果フォルダを渡します。**
- `--export-y-up true` で保存した `.ply` は軸が回っています（ヘッダーに `supersplat_y_up`）。Spirula は自分で戻して読みますが、ほかのソフトは戻しません。
- 保存した視点（データセットのフォルダの `.spirula-views.json`）は raw 座標です。データセットが見つからないときだけ `.ply` の座標になります。
- `setup_project.py` は、3DGS の点と COLMAP の点の位置と大きさが合うかを検査します。警告が出たら、別のデータセットの結果か、編集画面で動かしたモデルです。原因が分かるまで先に進みません。

## 密な点群（`spirula dense`）
Spirula Studio が、写真と求め済みのカメラ姿勢から作ります。Spirula の中で完結し、**PyTorch は要りません**。魚眼と 360° の写真もそのまま使えます。
```
spirula dense <データセット> --preset fast|balanced|high --checkpoint <romav2.0.1.pt>
python export_points.py P.json dense
```
- **RoMa v2 の重みファイル（`romav2.0.1.pt`）は付属せず、自動でダウンロードもされません。** ユーザーに入手してもらい、使用条件も確かめてもらいます。`spirula weights set romav2.0.1 <ファイル>` で登録すると `--checkpoint` を省けます。
- 結果は `<データセット>/dense/<日時>_<preset>.ply` です。何度か作った場合は、Spirula の学習と同じく、いちばん新しい物を使います。別の物は `--ply` で渡します。
- 座標は COLMAP（raw）です。3DGS の `.ply` のようなずれはありません。**そのまま `cloud_slice.py --from` に渡すと、向きも縮尺も合いません。** 必ず `export_points.py` を通します。
- 点群に法線はありません。`cloud_model.py plane --normal` は、面の向きを仮定する役目だけになり、向きの違う点を除けません。箱を、測りたい面だけが入る大きさにします。`cloud_slice.py --mode ground` は、木の葉の下面なども拾うことがあります。
- 座標は、姿勢を求めたときの物です。姿勢を求め直したら、点群も作り直します。`WARNING` が出たら使いません。ずれが小さいと警告は出ないので、断面を写真とも見比べます。
- `up_drift.py write` で直したプロジェクトでも、同じコマンドで直した座標になります（`up_drift.py cloud` は要らない）。
- 数億点になることがあります。範囲が決まっていれば `--box=x0,y0,z0,x1,y1,z1`（モデル座標）で切り出します。
- ガラス、水面、白い無地の壁、葉の間の空は、点が無いか、信用できないことがあります。

## `spirula render` の要点
`spirula render <cam.json> --model <.ply> -o <出力> --kind frames|video|photo --overwrite`
- `cam.json` は `"format": "spirula-render"`。キーごとに `time`、`position`、`rotation`（w, x, y, z。カメラ → 世界、列は右・上・後ろ）、`lens.focal`（**fx ÷ 画像の幅**）。座標は `.ply` の座標です。
- 1 コマ 1 キーで描くときは `motion` を `curve: "linear"`、`ease: false` にします。既定のままだと、キーの間がなめらかに補間され、出だしと終わりが遅くなります。
- 光軸は必ず画像の中央で、画素は正方形です。`spirula.py` は、中心のずれた写真を大きめに描いて切り出します。
- 何枚でも 1 回の起動で描けるので、視点はまとめて渡します（読み込みが 1 回で済む）。
- 画面の無い Linux では `xvfb-run` を付けます。使う GPU は環境変数 `SPIRULA_GPU`（番号）で選びます。Vulkan の番号は `nvidia-smi` と違うことがあります。

## 動画
```
python splat_path.py P.json make paths.json cam.json --size 1280x720 --fps 24
python splat_path.py P.json render cam.json <フォルダ>        # 0001.jpg … の連番。.mp4 を渡すと動画
```

## 注意点
- **Spirula は魚眼・360° の写真をそのまま学習できますが、このスキルの道具と Blender のカメラは歪みの無い写真を前提にします。** `setup_project.py` が、歪みのある写真を自動で直します（`lens.py`）。3DGS と COLMAP の座標は変わらないので、学習し直す必要はありません。広角の写真は面に分かれ、枚数と容量が増えます（360° は 1 枚が 6 枚になる）。`spirula.py photos` は直す前の COLMAP を読むので、歪みのある写真では使えません。`views.py select` → `splat` を使います。
- マスク画像は直しません。`pano_mvs.py` にマスクを渡すときは、面に分けた後の写真に合わせて作ります。
- Spirula の画面で学習中・表示中のときは、同じ GPU のメモリーを取り合います。
- 地上撮影の 3DGS は、上空や撮影経路から離れた視点では崩れて見えます。撮影位置に近い地上視点を使います。
