# AI Wide Area Modeling

[English](README.md) | 日本語

撮影データ（写真とカメラ姿勢・点群・3D Gaussian Splatting）を AI エージェントが測りながら、街路・インフラ・寺社・ダムのような**広い範囲の実在シーン**を Blender で軽量な形状モデルに起こすための、[Claude Code](https://claude.com/claude-code) 用のスキルです。

写真をテクスチャとして貼るのではなく、点群の断面で寸法を読み、数値（JSON）と生成スクリプトで形を作り、撮影写真と同じ視点のレンダリングで差分を直していきます。

## できること

- COLMAP 形式のカメラ姿勢・写真・点群から、メートル単位・Z 上のモデル座標系と縮尺を決める
- 点群の平面・断面の画像（1 m 格子付き）で寸法を読む。細い物は写真 2 枚以上から三角測量する
- パラメーター（JSON）と生成スクリプトを分けて、Blender MCP 経由で何度でも作り直す
- 写真｜3DGS｜Blender を同じ視点で並べた比較、点群とモデルの 3D 距離、縮尺の照合
- 仕上げの往復: 撮影写真と同じ姿勢・画角で最終レンダーを描き、差分を原因まで掘って直す
- できたモデルを Unreal Engine に移す（任意）
- できたモデルを Three.js のページにしてブラウザで見せる（任意）
- 長く歩いた撮影の、SfM の傾きと反りを測って直す。疎な点しか無いときは、360° の写真から密な点群を自分で作る（任意）
- 比較動画とメイキング動画を作る: 写真（3DGS）｜レンダー｜無地のモデルを同じカメラの動きで並べる、日本語と英語の字幕、numpy で合成した音楽（任意）
- 復元した場所に、当時の服を着た人を入れる（任意。顔は実在の人にしない）

## 必要な物

| 物 | 必須 | 用途 |
|---|---|---|
| Claude Code（または Agent Skills に対応したエージェント） | 必須 | スキルの実行 |
| Blender と Blender MCP | 必須 | モデリング・レンダリング |
| Python 3 と `numpy`・`Pillow` | 必須 | 解析スクリプト |
| COLMAP 形式の SfM 結果（`cameras` / `images` / `points3D`、写真） | 必須 | カメラ姿勢・写真・点群。他の SfM ソフトの結果も、COLMAP 形式に書き出せば使えます |
| [360 MCConverter](https://kotohibi.f5.si/360/mcconverter.html) | Metashape の全天球の結果を使うとき | Metashape の全天球 SfM 結果を、このスキルが読む COLMAP 形式の cubemap データセット（`cameras.txt` / `images.txt` / `points3D.txt`、6 面の写真）と `dense.ply` に変換 |
| Python の `scipy`・`opencv-python` | 一部の道具で必要 | 歪み・魚眼・360° の写真の補正、密な点群の断面、傾きの検査、動画、スプラットの掃除。必要な物は、たいてい各スクリプトの先頭に書いてあります。像の例には `scikit-image` も要ります |
| PyTorch と NVIDIA の GPU | 任意 | 360° の写真から密な点群を作るとき（`pano_mvs.py`） |
| [Spirula Studio](https://github.com/harry7557558/spirula-studio) v2026.12.15 以降 | 任意 | 3D Gaussian Splatting を参照するとき |
| Unreal Engine と、その MCP | 任意 | ゲームエンジンへ移すとき |

## 入力データの作り方（360°カメラの場合）

参考事例は、次の流れで入力データを作っています。

1. 360°カメラ（例: DJI OSMO360）で、対象の中を歩いて撮る
2. Metashape で、全天球画像のままアラインメントし、高密度点群を作る
3. **[360 MCConverter](https://kotohibi.f5.si/360/mcconverter.html)** で、全天球の結果を cubemap 6 面の写真と COLMAP 形式のカメラ姿勢に展開し、高密度点群を `dense.ply` として書き出す
4. できたフォルダを、このスキルの入力（`SFM_DIR`）にする

360 MCConverter は、このスキルの作者が作っているツールです（BOOTH で配布）。Metashape の全天球の結果を使うときに必要です。360°（`EQUIRECTANGULAR`）・魚眼・歪みのあるレンズの COLMAP 形式の結果（Spirula Studio がそのまま学習できる物）があるなら、変換は要りません。`setup_project.py` が写真を自動で直します（`opencv-python` が必要）。

## 入れ方

このフォルダを、スキルのフォルダに `ai-wide-area-modeling` という名前で置きます。

```bash
git clone https://github.com/KatsuhiroN/ai-wide-area-modeling.git ~/.claude/skills/ai-wide-area-modeling
```

Claude Code で、たとえば次のように頼むと使われます。

- 「この COLMAP の結果と点群から、Blender でモデルを起こして」
- 「写真と同じ視点でレンダリングして、ずれを直して」
- 「点群とモデルの縮尺を、上面と側面で比べて」

## 構成

| 場所 | 内容 |
|---|---|
| `SKILL.md` | 手順の本体（エージェントが最初に読む） |
| `references/` | データごとの信頼度、失敗の典型、縮尺の手掛かり、確認のやり方、動画と人物の作り方、Spirula Studio / Unreal / Three.js の注意 |
| `scripts/` | 汎用の道具（座標系の設定、点群の書き出しと作図、写真の選択、三角測量、比較シート、Blender / Unreal 用スクリプト、密な点群とその断面、動画の描画と点検、Three.js のシェーダー確認ページと夜空（星・月・惑星）のモジュール） |
| `recipes/` | シーンの種類ごとのレシピと実例の設定値（高架と街路、寺社の門と境内、ダムと洪水吐、木造校舎: 廃墟と復元・Three.js のページ付き、日本の伝統的な木造住宅）と、部材・植物・像・動画のコードの例 |

## テスト

`tests/` は、小さな合成データを作り、座標系、COLMAP と写真の対応付け、レンズの補正を検査します（`opencv-python` が必要。1 分以内）。

```bash
python tests/test_skill.py
```

環境変数 `SPIRULA_EXE` に実行ファイルを指定すると、本物の Spirula Studio で 3DGS を描き、写真と位置が合うかも検査します。

## 環境変数

レシピのスクリプトは、案件ごとの場所を環境変数で受け取ります。

| 変数 | 意味 |
|---|---|
| `BLENDER_SHARED` | Blender とエージェントの双方から見える共有フォルダ |
| `SFM_DIR` | COLMAP 形式の SfM フォルダ |
| `PROJECT_DIR` | 案件の作業フォルダ |
| `SPIRULA_EXE` | Spirula Studio の実行ファイル（`spirula.exe`）の場所（3DGS を使う場合のみ） |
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
- 文書とスクリプト内の説明は、主に日本語です。

## 他の道具・素材について

このスキルは、次の物の使い方に触れていますが、いずれも同梱していません。別途入手し、それぞれの利用規約に従ってください。

- [Blender](https://www.blender.org/)、Metashape、[360 MCConverter](https://kotohibi.f5.si/360/mcconverter.html)、[Spirula Studio](https://github.com/harry7557558/spirula-studio)、[COLMAP](https://colmap.github.io/)、Unreal Engine
- [Poly Haven](https://polyhaven.com/) のテクスチャ、Unreal Engine 用の植物アセット
- [MPFB](https://static.makehumancommunity.org/mpfb.html)（Blender のアドオン。人物の実例が、その素体と変形のデータ（CC0）を読み込みます）
- [国土地理院の標高タイル](https://maps.gsi.go.jp/development/ichiran.html)（利用するときは出典の明記が必要です）

## ライセンス

[MIT License](LICENSE)
