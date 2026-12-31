# AI Wide Area Modeling

[English](README.md) | 日本語

撮影データ（写真とカメラ姿勢・点群・3D Gaussian Splatting）を AI エージェントが測りながら、街路・インフラ・寺社・ダムのような**広い範囲の実在シーン**を Blender で軽量な形状モデルに起こすための、[Claude Code](https://claude.com/claude-code) 用のスキルです。

写真をテクスチャとして貼るのではなく、点群の断面で寸法を読み、数値（JSON）と生成スクリプトで形を作り、撮影写真と同じ視点のレンダリングで差分を直していきます。

このリポジトリは、Kotohibi 氏の [AI Wide Area Modeling](https://github.com/Kotohibi/ai-wide-area-modeling) を [Spirula Studio](https://github.com/harry7557558/spirula-studio) 用に変えた版です。元の版は 3D Gaussian Splatting（3DGS）の参照に LichtFeld Studio を使います。この版は LichtFeld Studio には対応していません。

## できること

- COLMAP 形式のカメラ姿勢・写真・点群から、メートル単位・Z 上のモデル座標系と縮尺を決める
- Spirula Studio の学習結果のフォルダを渡すと、COLMAP・写真・3DGS の場所と座標のずれを自動で読む。写真が別の場所やサブフォルダにあっても、COLMAP の画像名と対応付ける
- 歪みのあるレンズ・魚眼・360° の写真を、歪みの無い写真に自動で直す（COLMAP の全レンズ形式に対応）
- 点群の平面・断面の画像（1 m 格子付き）で寸法を読む。細い物は写真 2 枚以上から三角測量する
- パラメーター（JSON）と生成スクリプトを分けて、Blender MCP 経由で何度でも作り直す
- 写真｜3DGS｜Blender を同じ視点で並べた比較（3DGS は、学習写真の視点のほか、Spirula Studio で保存した視点や任意の視点からも描ける）、点群とモデルの 3D 距離、縮尺の照合
- 仕上げの往復: 撮影写真と同じ姿勢・画角で最終レンダーを描き、差分を原因まで掘って直す
- できたモデルを Unreal Engine に移す（任意）
- できたモデルを Three.js のページにしてブラウザで見せる（任意）
- 長く歩いた撮影の、SfM の傾きと反りを測って直す。Spirula Studio で作った密な点群を読み込み、断面で寸法を測り、モデルと比べる（任意）
- 比較動画とメイキング動画を作る: 写真（3DGS）｜レンダー｜無地のモデルを同じカメラの動きで並べる、日本語と英語の字幕、numpy で合成した音楽（任意）
- 復元した場所に、当時の服を着た人を入れる（任意。顔は実在の人にしない）

## 必要な物

| 物 | 必須 | 用途 |
|---|---|---|
| Claude Code（または Agent Skills に対応したエージェント） | 必須 | スキルの実行 |
| Blender と Blender MCP | 必須 | モデリング・レンダリング |
| Python 3 と `numpy`・`Pillow` | 必須 | 解析スクリプト |
| COLMAP 形式の SfM 結果（`cameras` / `images` / `points3D`、写真） | 必須 | カメラ姿勢・写真・点群。他の SfM ソフトの結果も、COLMAP 形式に書き出せば使えます |
| Python の `scipy`・`opencv-python` | 一部の道具で必要 | 歪みのあるレンズ・魚眼・360° の写真を使うとき（`opencv-python`）、密な点群の断面、傾きの検査、動画、スプラットの掃除。必要な物は、たいてい各スクリプトの先頭に書いてあります。像の例には `scikit-image` も要ります |
| [Spirula Studio](https://github.com/harry7557558/spirula-studio) v2026.12.15 以降 | 任意 | 3DGS を参照するとき、密な点群を作るとき。無くても、COLMAP と写真だけで使えます |
| Python の `OpenImageIO` | EXR の写真を使うとき | EXR（OpenEXR）の写真を、変換せずに直接読むため。`python -m pip install OpenImageIO` で入ります |
| RoMa v2 の学習済みファイル（`romav2.0.1.pt`） | 任意 | Spirula Studio で密な点群を作るとき。Spirula には付いていないので自分で入手し、使用条件も確かめてください |
| Unreal Engine と、その MCP | 任意 | ゲームエンジンへ移すとき |

## 入力データの作り方

必要なのは、COLMAP 形式の SfM 結果と写真です。3DGS は任意です。

### Spirula Studio を使う場合

1. 写真か動画（360°カメラの物も可）を Spirula Studio に読み込み、カメラ姿勢を求める（結果は COLMAP 形式の `sparse/0` に入る）。すでにある COLMAP 形式の結果を開いてもよい
2. 3DGS を学習する。結果は、既定ではデータセットの `outputs/<名前>` に入る
3. 3D ビューで、いちばん見てほしい場所を開いて **Ctrl+1** を押す（視点の保存。モデル座標系の基準になる）
4. 学習結果のフォルダ（`outputs/<名前>`）の場所を Claude Code に伝える。`.ply` だけを取り出さず、フォルダごと渡す

最初の設定（`setup_project.py`）が、次のことを自動で行います。

- **写真を探す**: 結果フォルダの `config.json` と、データセットの `.spirula-dataset.json` から写真フォルダを読み、サブフォルダも含めて COLMAP の画像名と対応付けます。候補が複数あって決められない写真は、推測せずに警告します。学習の後で写真を移したときは、`--images <写真のフォルダ>` で場所を渡します。
- **レンズを補正する**: 歪みのある写真は、作業フォルダの `pinhole/` に歪みの無い写真として書き出します。画角 120° までは 1 枚のまま、それより広い魚眼と 360° は最大 6 面に分けます。元の写真は変わらず、3DGS の学習し直しも要りません。写真を複製する分の空き容量が要ります。

#### 密な点群（任意・おすすめ）

寸法を数 cm で読みたいときは、Spirula Studio で密な点群も作っておきます。**PyTorch は要りません。** Spirula の画面の密な点群の設定から作るか、次のコマンドを使います。

```bash
spirula dense "<データセットのフォルダ>" --preset balanced --checkpoint "<romav2.0.1.pt の場所>"
```

結果はデータセットの `dense` フォルダに入り、スキルがいちばん新しい物を自動で見つけて、モデルの座標（メートル）に直します。カメラ姿勢を求め直したときは、点群も作り直してください。

#### EXR の写真

EXR（OpenEXR）の写真も、JPEG などに変換せずそのまま使えます。Python に OpenImageIO を入れておいてください。

```bash
python -m pip install OpenImageIO
```

- 色は Spirula Studio と同じ計算で表示用に直します。学習の設定で色空間を指定していれば、それに従います。
- 暗く現像した写真は、`--exposure <段数>` を付けると明るく表示できます。暗いときは、設定のときに目安の数字が出ます。元のファイルは変わりません。
- 歪みのあるレンズ・魚眼・360° の写真は、歪みを直した写真を `pinhole/` に書き出します。元が EXR なら、これも EXR のままです。

### COLMAP 形式の結果だけを使う場合

3DGS を学習していなくても使えます。`sparse/0`（`cameras` / `images` / `points3D`）と写真のあるフォルダの場所を Claude Code に伝えます。写真の対応付けとレンズの補正は、上と同じように自動で行います。

## 入れ方

このフォルダを、スキルのフォルダに `ai-wide-area-modeling` という名前で置きます。

```bash
git clone https://github.com/KatsuhiroN/ai-wide-area-modeling.git ~/.claude/skills/ai-wide-area-modeling
```

3DGS を使う場合は、Spirula Studio の実行ファイルの場所を環境変数 `SPIRULA_EXE` に入れます。Windows の例（場所は自分の環境に合わせ、設定した後に Claude Code を開き直します）:

```powershell
setx SPIRULA_EXE "C:\path\to\spirula.exe"
```

Claude Code で、たとえば次のように頼むと使われます。

- 「この Spirula の学習結果から、Blender でモデルを起こして」
- 「この COLMAP の結果と点群から、Blender でモデルを起こして」
- 「Spirula で保存した視点から、Blender で作って」
- 「写真と同じ視点でレンダリングして、ずれを直して」
- 「点群とモデルの縮尺を、上面と側面で比べて」

## 構成

| 場所 | 内容 |
|---|---|
| `SKILL.md` | 手順の本体（エージェントが最初に読む） |
| `references/` | データごとの信頼度、失敗の典型、縮尺の手掛かり、確認のやり方、動画と人物の作り方、Spirula Studio / Unreal / Three.js の注意 |
| `scripts/` | 汎用の道具（座標系の設定、写真と COLMAP の対応付け、レンズの補正、Spirula Studio での 3DGS の描画、点群の書き出しと作図、写真の選択、三角測量、比較シート、Blender / Unreal 用スクリプト、密な点群とその断面、動画の描画と点検、Three.js のシェーダー確認ページと夜空（星・月・惑星）のモジュール） |
| `tests/` | 合成データによる自動テスト |
| `recipes/` | シーンの種類ごとのレシピと実例の設定値（高架と街路、寺社の門と境内、ダムと洪水吐、木造校舎: 廃墟と復元・Three.js のページ付き、日本の伝統的な木造住宅）と、部材・植物・像・動画のコードの例 |

## テスト

`tests/` は、小さな合成データを作り、座標系、COLMAP と写真の対応付け、レンズの補正、密な点群と EXR の読み込みを検査します（`opencv-python` が必要。EXR の検査には `OpenImageIO` も使用。1 分以内）。

```bash
python tests/test_skill.py
```

環境変数 `SPIRULA_EXE` に実行ファイルを指定すると、本物の Spirula Studio で 3DGS を描き、写真と位置が合うかも検査します。

## 環境変数

案件ごとの場所と、使うプログラムの場所を環境変数で受け取ります。

| 変数 | 意味 |
|---|---|
| `BLENDER_SHARED` | Blender とエージェントの双方から見える共有フォルダ |
| `SFM_DIR` | COLMAP 形式の SfM フォルダ（写真は `images/`）。レンズを補正した案件では、作業フォルダの中の `pinhole` を指定 |
| `PROJECT_DIR` | 案件の作業フォルダ |
| `SPIRULA_EXE` | Spirula Studio の実行ファイル（`spirula.exe`）の場所（3DGS を使う場合のみ） |
| `SPIRULA_GPU` | Spirula Studio で描くときに使う GPU の番号（GPU が複数ある場合のみ） |
| `AWAM_SCRIPTS` | このスキルの `scripts/` の場所（スクリプトを `exec` で実行する場合のみ必要） |

## 記事と作例

| 記事 | 作例動画 |
|---|---|
| [![Claude+Blender+360カメラでAI広域モデリング（日本語版）](docs/images/article_ja.jpg)](https://x.com/kotohibi_3d/status/2119237951897178563) | [![AI 広域モデリングの制作過程（動画）](docs/images/video_ja.jpg)](https://x.com/kotohibi_3d/status/2120888301955719348) |
| **[Claude+Blender+360カメラでAI広域モデリング（日本語版）](https://x.com/kotohibi_3d/status/2119237951897178563)**<br>360°カメラの点群から、現実に合わせた広域モデルを作る手順の解説です（X の記事）。 | **[制作過程の動画（日本語版）](https://x.com/kotohibi_3d/status/2120888301955719348)**<br>点群から Blender でモデルを作り、アニメーションにするまでの過程です（X の投稿）。 |

英語版は [README.md](README.md#article-and-example) にあります。

## 注意

- **縮尺は推定です。** SfM・3DGS の縮尺は不定なので、既知の寸法（階段の蹴上げ、カメラ高、車線幅など）から決めます。結果には根拠と誤差を必ず添えてください。
- `recipes/` は実例の記録で、作れる対象を限定する物ではありません。レシピが無い種類のシーンも、`SKILL.md` の手順だけで作れます。
- `recipes/` のスクリプトは実例の案件で使った物で、案件固有の定数を含みます。流用するときは値を書き換えてください。
- 縮尺の手掛かりの表（`references/knowledge.md`）は日本での目安です。海外の現場では現地の規格で確かめてください。
- このリポジトリに、撮影データ・3D モデル・素材は含まれていません。
- 3DGS の参照は、Spirula Studio をコマンド（`spirula render`、`spirula export`）で呼んで行います。Spirula の画面は開いていなくてもかまいません。今開いている画面の視点は直接読めないので、使いたい視点は Ctrl+1〜5 で保存してください。
- レンズの補正では、写真だけを直し、マスク画像は直しません。
- 自動テストは Linux で合格を確認しています。Windows と、実際の撮影データ（`spirula dense` で作った点群を含む）での確認はこれからです。
- 密な点群を Spirula Studio で作れないときの予備として、360° の写真から作る `pano_mvs.py` も残しています。これを使うときだけ、PyTorch と NVIDIA の GPU が要ります。
- 文書は主に日本語、スクリプト内の説明は主に英語です。

## 他の道具・素材について

このスキルは、次の物の使い方に触れていますが、いずれも同梱していません。別途入手し、それぞれの利用規約に従ってください。

- [Blender](https://www.blender.org/)、[Spirula Studio](https://github.com/harry7557558/spirula-studio)、[COLMAP](https://colmap.github.io/)、Unreal Engine
- [Poly Haven](https://polyhaven.com/) のテクスチャ、Unreal Engine 用の植物アセット
- [MPFB](https://static.makehumancommunity.org/mpfb.html)（Blender のアドオン。人物の実例が、その素体と変形のデータ（CC0）を読み込みます）
- [国土地理院の標高タイル](https://maps.gsi.go.jp/development/ichiran.html)（利用するときは出典の明記が必要です）

## ライセンス

[MIT License](LICENSE)
