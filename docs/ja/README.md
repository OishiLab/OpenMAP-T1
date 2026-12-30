![Cover](../../media/readme/Cover.png)

![Explain](../../media/readme/Explain.png)

# OpenMAP-T1
![Figure3](../../media/readme/Representative.png)

**言語**: [English](../../README.md) | [日本語 (Japanese)](../ja/README.md) | [中文 (Chinese)](../zh/README.md)

[![PubMed](https://img.shields.io/badge/PubMed-39523990-326599.svg)](https://pubmed.ncbi.nlm.nih.gov/39523990/)
[![Human Brain Mapping](https://img.shields.io/badge/Published-Human%20Brain%20Mapping-%2300629B)](https://onlinelibrary.wiley.com/doi/full/10.1002/hbm.70063)
![Python 3.12 / 3.13](https://img.shields.io/badge/Python-3.12%20%7C%203.13-brightgreen.svg)
[![HuggingFace Application](https://img.shields.io/badge/HuggingFace-Application-orange.svg)](https://huggingface.co/spaces/OishiLab/OpenMAP-T1)
![OpenMAP series: T1](https://img.shields.io/badge/OpenMAP%20series-T1-blue.svg)
[![RTX 3090: about 32 s per scan](https://img.shields.io/badge/RTX%203090-32%20s%20per%20scan-brightgreen.svg?logo=nvidia&logoColor=white)](#%EF%B8%8F-処理時間)
[![Apple M3 (MPS): about 50.5 s per scan](https://img.shields.io/badge/Apple%20M3%20%28MPS%29-50.5%20s%20per%20scan-blue.svg?logo=apple&logoColor=white)](#%EF%B8%8F-処理時間)
[![Output examples](https://img.shields.io/badge/Output-examples-8A2BE2.svg)](outputs.md)

[![GitHub — 50 stars — 感謝](https://img.shields.io/badge/GitHub-50%E2%98%85%20%E6%84%9F%E8%AC%9D!-D5312A?style=for-the-badge&logo=github&logoColor=white)](https://github.com/OishiLab/OpenMAP-T1)

## OpenMAP-T1 V4 の主な改善点

- **皮質厚の計測に対応** — `--thickness` を指定すると、皮質厚マップと、皮質領域ごとの平均皮質厚をまとめた CSV を出力できます。単位はどちらも mm です。
- **脳脊髄液（CSF）領域の分割** — 脳溝、シルビウス裂、くも膜下槽の CSF 領域を分割できます。
- **多様なデータセットに対する頑健性が向上** — より幅広い T1 強調 MRI 画像を安定して処理できるようになりました。別のモデルで頭蓋骨などの脳以外の組織を除去した画像にも対応しています。
- **皮質と白質の境界がより明瞭に** — 大脳皮質の灰白質とその直下の白質を、より明確に分けられるようになりました。
- **全脳の領域分割を高速化** — 標準設定での1症例の総処理時間は、起動とモデルの読み込みを含めて RTX 3090 で約32秒、Apple M3（MPS）で約50.5秒です。皮質厚の計測には別途時間がかかります。
- **Web アトラスビューアを公開** — [JHU-MNI Eve Atlas Viewer](https://oishilab.github.io/JHU-MNI-Eve-Atlas-Viewer/) で、JHU-MNI Eve の T1 テンプレート上の 280 領域を Web ブラウザから閲覧できます（[詳細](#%EF%B8%8F-jhu-mni-eve-atlas-viewer)）。

## 原著論文

**OpenMAP-T1: 全脳をカバーする280の解剖学的領域を分割するための高速深層学習アプローチ**<br>
**著者**: [Kei Nishimaki](https://scholar.google.com/citations?user=iJPjUEkAAAAJ&hl=ja), [Kengo Onda](https://scholar.google.com/citations?user=GEXxaywAAAAJ&hl=en), [Kumpei Ikuta](https://scholar.google.com/citations?user=Q9h-OP8AAAAJ&hl=ja), [Jill Chotiyanonta](https://www.researchgate.net/profile/Jill-Chotiyanonta), [Yuto Uchida](https://scholar.google.com/citations?user=rKPaAF4AAAAJ&hl=ja), [Susumu Mori](https://scholar.google.com/citations?user=eiGSZdMAAAAJ&hl=en), [Hitoshi Iyatomi](https://scholar.google.com/citations?user=ghyQxvIAAAAJ&hl=ja), [Kenichi Oishi](https://www.hopkinsmedicine.org/profiles/details/kenichi-oishi)<br>

The Russell H. Morgan Department of Radiology and Radiological Science, The Johns Hopkins University School of Medicine, Baltimore, MD, USA <br>
Department of Applied Informatics, Graduate School of Science and Engineering, Hosei University, Tokyo, Japan <br>
The Richman Family Precision Medicine Center of Excellence in Alzheimer's Disease, Johns Hopkins University School of Medicine, Baltimore, MD, USA<br>

<details>
<summary>概要</summary>

*本研究では、従来の正規化によるアトラスベースのアプローチやマルチアトラスラベル融合（MALF）技術の限界を克服することを目的とした、T1強調脳MRIにおける迅速かつ正確な全脳パーセレーションのための深層学習ベースの手法であるOpenMAP-T1を紹介します。脳画像のパーセレーションは、特定の脳領域の詳細な分析を可能にするため、神経科学および臨床研究における基本的なプロセスです。このタスクには正規化によるアトラスベースの方法が採用されてきましたが、特に病的な状態における脳の形態の変化により限界に直面しています。MALF技術は画像のパーセレーション精度と脳形態の変化に対するロバスト性を向上させましたが、長い処理時間を要するという高い計算コストが犠牲となりました。OpenMAP-T1は、前処理、クロッピング、頭蓋除去（スカルストリッピング）、パーセレーション、半球セグメンテーション、そして最終的な統合という6つのフェーズにわたって複数の畳み込みニューラルネットワークモデルを統合しています。このプロセスには、MRI画像の標準化、脳組織の分離、そして詳細な灰白質および白質構造を含む全脳をカバーする280の解剖学的構造への分割が含まれます。同時に、パーセレーションプロセスを簡素化し、様々なスキャンタイプや条件に対応するための堅牢なトレーニングを取り入れています。OpenMAP-T1は、実世界の臨床画像を含む8つの利用可能なオープンリソースでテストされ、スキャナーの種類、磁場強度、および顔の匿名化（defacing）などの画像処理技術の違いがある様々なデータセットに対して堅牢性を示しました。既存の方法と比較して、OpenMAP-T1は精度を損なうことなく、画像あたりの処理時間を数時間から90秒未満へと大幅に短縮しました。特に、臨床現場で一般的に見られる強度の不均一性や頭部位置の変化がある画像の処理において効果的でした。OpenMAP-T1の幅広いMRIデータセットへの適応性と様々なスキャン条件への堅牢性は、ニューロイメージングにおける汎用的なツールとしての可能性を強調しています。*

</details>

論文: https://onlinelibrary.wiley.com/doi/full/10.1002/hbm.70063<br>
クラウドアプリケーション: https://huggingface.co/spaces/OishiLab/OpenMAP-T1<br>
出力例: **[OpenMAP-T1 の出力と図による説明](outputs.md)**(全レベルのパーセレーション、skull stripping、皮質厚、確認用画像)<br>
**Human Brain Mapping** に掲載済み<br>

![矢状断・冠状断・水平断で見る OpenMAP-T1 の処理結果](../../media/outputs/pipeline.png)

*左から順に、N4 補正後の MRI、切り出し範囲（黄）、頭蓋内マスク（青）、280 領域の分割結果、オプションの皮質厚（`--thickness`）を示します。*

## 🧠 OpenMAPシリーズ
OpenMAPは、全脳を280の解剖学的領域に分割する深層学習モデルのシリーズです。

- **OpenMAP-T1**(このリポジトリ)はT1強調MRIを入力とします。このバージョンは、OpenMAP-T1cで導入された領域定義(前頭・中心・頭頂の脳溝CSFの外側/内側への分割、シルビウス裂、くも膜下槽)を使います。OpenMAP-T1とOpenMAP-T1cは1つのモデルに統合され、OpenMAP-T1c用のモードはありません。
- CSFをより詳細にセグメンテーションする場合は、T2強調MRIを入力とする **[OpenMAP-T2](https://github.com/OishiLab/OpenMAP-T2)** を利用してください。

## 📋 動作要件
- **Python 3.12 または 3.13**（scipy 1.15 と、皮質厚に使う ANTsPy の wheel が Python 3.13 までのため）。Docker イメージは Python 3.13.18 を使います。
- **PyTorch 2.14.1 以上**。`uv sync` では `uv.lock` に従って 2.15.0 が入ります。pip の場合は別途インストールしてください。
- その他の固定バージョン: nibabel 5.4.2, numpy 2.3.5, pandas 3.0.6, scipy 1.15.3, SimpleITK 2.5.6, tqdm 4.70.1。`--thickness` 用に antspyx 0.6.3(scipy と numpy は ANTsPy が対応する最新版に合わせています)

# 📦 インストール
**OpenMAP-T1は、JHUアトラスに基づいて全脳を280の解剖学的領域に分割します。**

## uvを使用したインストール（推奨）

[uv](https://github.com/astral-sh/uv)は、Rustで書かれた非常に高速なPythonパッケージインストーラーおよびリゾルバーです。依存関係の管理において、pipの高速な代替手段を提供します。

0. uvのインストール<br>
   以下のいずれかの方法でuvをインストールします：

   **macOSとLinux:**
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   **Windows:**
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

   またはpipを使用：
   ```bash
   pip install uv
   ```

1. [develop ブランチ](https://github.com/OishiLab/OpenMAP-T1/tree/develop)をクローンし、プロジェクトのディレクトリに移動します。
```
git clone --branch develop https://github.com/OishiLab/OpenMAP-T1.git
cd OpenMAP-T1
```

2. uvで依存関係をインストールします（PyTorch を含む）：
```
uv sync
```

3. 以下のリンクから **OpenMAP-T1** の事前学習済みモデルを申請・ダウンロードし、サーバー上の `MODEL_FOLDER` に配置してください。

4. OpenMAP-T1を実行できます！！

## pipを使用したインストール（代替方法）

0. **Python 3.12 または 3.13** をインストールし、仮想環境を作成します。

1. [develop ブランチ](https://github.com/OishiLab/OpenMAP-T1/tree/develop)をクローンし、プロジェクトのディレクトリに移動します。
```
git clone --branch develop https://github.com/OishiLab/OpenMAP-T1.git
cd OpenMAP-T1
```
2. 環境に合わせてPyTorchをインストールしてください。<br>
https://pytorch.org/

PyTorch 2.14.1 以上を使用してください。`uv.lock` に合わせる場合は 2.15.0 を選びます。

環境を選択すると、必要なコマンドが表示されます。

![image](../../media/readme/PyTorch.png)

古いPyTorch環境をインストールしたい場合は、以下のリンクからダウンロードできます。<br>
https://pytorch.org/get-started/previous-versions/

3. PyTorch以外のライブラリをインストールします：
```
pip install -r requirements.txt
```
4. 以下のリンクから **OpenMAP-T1** の事前学習済みモデルを申請・ダウンロードし、サーバー上の `MODEL_FOLDER` に配置してください。

5. OpenMAP-T1を実行できます！！

# 🐳 Docker
Docker コンテナでの構築・実行方法(Docker での GPU の使用を含む)は **[docs/ja/docker.md](docker.md)** を参照してください。

# ⬇️ 事前学習済みモデルのダウンロード方法
事前学習済みモデルはこのリンクから入手できます。
[事前学習済みモデルのリンク](https://forms.office.com/Pages/ResponsePage.aspx?id=OPSkn-axO0eAP4b4rt8N7Iz6VabmlEBIhG4j3FiMk75UQUxBMkVPTzlIQTQ1UEZJSFY1NURDNzRERC4u)

![image](../../media/readme/Download_pretrained.png)

# 💻 すべてのコマンド
OpenMAP-T1の使用は簡単です。Linux、macOS、または Windows のターミナルから使用できます。CPUおよびGPUのサポートを提供しています。GPUでの実行ははるかに高速であり、常に推奨されます。以下はOpenMAP-T1の使用方法の最小限の例です。

## 基本的な使用法
ターミナルから以下のコマンドを実行します：

```bash
# uv（uv syncでインストールした場合）
uv run python src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER
```

```bash
# pip（事前に仮想環境を有効化: source .venv/bin/activate）
python3 src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER
```

```bash
# 出力を .nii で保存する場合（任意。デフォルトは .nii.gz）
python3 src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER --output-ext .nii
```

* **-i INPUT_FOLDER**: 入力脳MRI画像が含まれるフォルダ（または単一の `.nii` / `.nii.gz` ファイル）を指定します。
* **-o OUTPUT_FOLDER**: 結果が保存されるフォルダを定義します。このフォルダが存在しない場合は自動的に作成されます。
* **-m MODEL_FOLDER**: 事前学習済みモデル(`cropping.pth`、`stripping.pth`、`parcellation.pth`)が含まれるフォルダを指定します。
* **--output-ext {.nii.gz, .nii}**: 生成されるNIfTI画像の拡張子を指定します。デフォルトは `.nii.gz` です。
* **--output-space {native, conform, both}**: `cropped/`・`stripped/`・`parcellated/`・`thickness/` に保存するNIfTIのボクセルグリッドを指定します。デフォルトは `native` です。
   * `native`: N4補正後の canonical 入力グリッドにリサンプルして保存（従来どおりのファイル名）。
   * `conform`: 1 mm 等方・256³ の処理グリッドのまま保存。ファイル名に `_1mm` サフィックスを付与。
   * `both`: 両方を保存。1 mm 版は `conform/` 配下に `_1mm` 付きで出力。
* **--thickness**: [ANTsPy](https://github.com/ANTsX/ANTsPy) の DiReCT(KellyKapowski)で皮質厚も計測します。`antspyx` が必要で(`uv sync --extra thickness`。`requirements.txt` と Docker イメージには含まれています)、CPU で 1 症例あたり約 15 分かかります。[皮質厚](#-皮質厚)を参照してください。
* **--no-n4**: N4 バイアス補正を行いません(すでに補正済みの画像向け)。
* **--batch-size**: 1回のフォワードパスで推論する2.5Dスライス枚数を指定します。デフォルトは `16` です。
* **--no-amp**: CUDA の自動混合精度（AMP）を無効化し、フル精度で推論します。

## 📏 皮質厚
`--thickness` を指定すると、OpenMAP-T1 自身のパーセレーションから、ANTs の DiReCT(`ants.kelly_kapowski`。`antsCorticalThickness.sh` と同じ手法・同じパラメータ)で皮質厚を計測します。280 領域を、灰白質(大脳皮質。海馬・海馬采を除く)、白質(それ以外の脳領域。深部灰白質・脳幹・小脳を含む)、CSF(脳溝・裂・脳槽・脳室)にまとめて使います。皮質厚は 1 mm の処理グリッドで計算します。

* `thickness/A_thickness.nii.gz`: 皮質厚マップ(mm。皮質以外は 0)。
* `csv/A_Thickness_Type1_Level5.csv` … `csv/A_Thickness_Type1_Level2.csv`: 皮質の各領域の平均皮質厚(mm。領域内のボクセルの平均)。皮質の領域があるレベル、つまり Type1 Level2(大脳皮質)〜Level5 だけを出力します。Type1 Level1 と Type2 は皮質をほかの組織とまとめた領域なので、皮質厚の表はありません。海馬と海馬采は皮質厚の対象外なので、`CerebralCortex`(Level2)と `Limbic`(Level3)はそれ以外の皮質の平均です。

## 出力空間（Output Space）
推論は内部で 1 mm 等方グリッド上で行われます。デフォルトでは、パーセレーション画像と中間マスクは N4 補正後の canonical 入力ジオメトリ（`native`）に戻して保存されます。1 mm グリッドのまま保存する、または両方保存する場合は `--output-space` を指定します：

```bash
# uv
uv run python src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER --output-space conform
uv run python src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER --output-space both
```

```bash
# pip
python3 src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER --output-space conform
python3 src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER --output-space both
```

1 mm 出力のファイル名には `_1mm` が付きます（例: `A_Type1_Level5_1mm.nii.gz`、`A_cropped_mask_1mm.nii.gz`）。`original/` フォルダは常に入力由来のジオメトリで保存されます。CSV の領域体積は、このオプションに関係なく常に 1 mm グリッド上で計算されます。

## オプションの高速処理ステップ
OpenMAP-T1では、以下の排他的なフラグを使用して特定の処理ステップのみを実行できるようになりました。これらのオプションを指定することで、OpenMAP-T1は不要な処理ステップをスキップし、全体の処理時間を大幅に短縮できます。

* **顔のクロッピングのみ (Only Face Cropping)**: 顔のクロッピングのみを行い、残りの処理ステップをスキップしたい場合に使用します：

```bash
# uv
uv run python src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER --only-face-cropping
```

```bash
# pip
python3 src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER --only-face-cropping
```

* **頭蓋除去のみ (Only Skull Stripping)**: 頭蓋除去（スカルストリッピング）のみを行い、他のすべての処理ステップをスキップしたい場合は、スカルストリッピングフラグを使用します。スカルストリッピングには前提条件として顔のクロッピングが必要であるため、顔のクロッピングはスキップされる「他の処理」ステップには含まれないことに注意してください：

```bash
# uv
uv run python src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER --only-skull-stripping
```

```bash
# pip
python3 src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER --only-skull-stripping
```

## ⚡ GPU の使用
OpenMAP-T1 は GPU が利用可能な場合、起動時に自動的に CUDA を選択します（`Using device: cuda` と表示）。可能な限り GPU での実行を推奨します。1 回の実行で使う GPU は 1 枚です。

**特定の GPU** をローカル実行で使う場合（例: GPU 1）は、コマンドの前に `CUDA_VISIBLE_DEVICES=N` を付けます:

```bash
# uv
CUDA_VISIBLE_DEVICES=1 uv run python src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER
```

```bash
# pip
CUDA_VISIBLE_DEVICES=1 python3 src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER
```

Windowsユーザーでエラーが発生する場合は、`python3` を `python` に変更してください。

## ⏱️ 処理時間
**RTX 3090 では1症例あたり約32秒です**（起動とモデル読み込みを含む。1症例の処理は約17〜20秒）。入力フォルダに複数の画像を入れると、モデルの読み込みは1回だけなので、2症例目以降は、下表の「1症例の処理」とほぼ同じ時間で進みます。`--thickness` を付けると、1症例あたり約15分(CPU)が加わります。

デフォルト設定(`--output-space native`)での実測値です。処理時間は、画像サイズ、ハードウェア、マシンの負荷によって変わります。

| 環境 | デバイス | 1症例の処理 | 1症例の合計（起動とモデル読み込みを含む） |
|---|---|---|---|
| NVIDIA GeForce RTX 3090（1枚）、AMP有効 | CUDA | 約17〜20秒 | 約32秒 |
| Apple M3（ユニファイドメモリ 16 GB） | MPS | 約47秒 | 約50.5秒 |
| CPUのみ（24コア） | CPU | 約196秒（3分16秒） | 約210秒（3分30秒） |

MPS の数値は V4 で1症例を1回処理した実測値です。N4 補正を含む処理に46.8秒、起動からモデルの読み込みと全ファイルの保存完了までに計50.5秒かかりました。

1回の実行の最初の症例は、ウォームアップのため遅くなることがあります。Apple Siliconでは、メモリを多く使う他のアプリを同時に動かすと、処理時間が大きく伸びることがあります。

# フォルダ構成
各出力マップ・表の内容は、図とともに **[docs/ja/outputs.md](outputs.md)** で説明しています。

入力画像はNIfTI形式（`.nii` または `.nii.gz`）である必要があります。生成されるNIfTI出力はデフォルトで `.nii.gz` です（`.nii` で保存したい場合は `--output-ext .nii` を指定）。

以下のツリーは `--output-space native`（N4 補正後の canonical 入力グリッドに戻して保存）のデフォルト構成です。`--output-space conform` では同じサブフォルダ名を使いますが、1 mm グリッドのまま保存され、ファイル名に `_1mm` が付きます（例: `A_Type1_Level5_1mm.nii.gz`）。`--output-space both` では、下記の native 構成に加えて、1 mm 版が `conform/` 配下に保存されます（例: `conform/parcellated/A_Type1_Level5_1mm.nii.gz`）。
```
INPUT_FOLDER/
   ├ A.nii or .nii.gz
   ├ B.nii or .nii.gz
   ├ *.nii or .nii.gz

OUTPUT_FOLDER/
   ├── processing_log.txt
   ├── failed_cases.csv             # 失敗・スキップ・極端な小体積の症例があるときのみ
   ├── A
   │   ├── cropped
   │   │   ├── A_cropped_mask.nii.gz
   │   │   └── A_cropped.nii.gz
   │   ├── csv
   │   │   ├── A_Type1_Level1.csv
   │   │   ├── A_Type1_Level2.csv
   │   │   ├── A_Type1_Level3.csv
   │   │   ├── A_Type1_Level4.csv
   │   │   ├── A_Type1_Level5.csv
   │   │   ├── A_Type2_Level1.csv
   │   │   ├── A_Type2_Level2.csv
   │   │   ├── A_Type2_Level3.csv
   │   │   ├── A_Type2_Level4.csv
   │   │   ├── A_Type2_Level5.csv
   │   │   ├── A_Summary.csv
   │   │   ├── A_SylvianRatio.csv
   │   │   └── A_Thickness_*.csv     # --thickness のときのみ(Type1 Level2〜5)
   │   ├── original
   │   │   ├── A_N4.nii.gz
   │   │   └── A.nii.gz
   │   ├── parcellated
   │   │   ├── A_Type1_Level1.nii.gz
   │   │   ├── A_Type1_Level2.nii.gz
   │   │   ├── A_Type1_Level3.nii.gz
   │   │   ├── A_Type1_Level4.nii.gz
   │   │   ├── A_Type1_Level5.nii.gz
   │   │   ├── A_Type2_Level1.nii.gz
   │   │   ├── A_Type2_Level2.nii.gz
   │   │   ├── A_Type2_Level3.nii.gz
   │   │   ├── A_Type2_Level4.nii.gz
   │   │   └── A_Type2_Level5.nii.gz
   │   ├── qc                       # 目視確認用(PNG、水平断1枚)
   │   │   ├── A_qc.png             # cropping | skull stripping | parcellation
   │   │   └── A_thickness.png      # --thickness のときのみ
   │   ├── stripped
   │   │   ├── A_stripped_mask.nii.gz
   │   │   └── A_stripped.nii.gz
   │   ├── thickness                # --thickness のときのみ
   │   │   └── A_thickness.nii.gz
   │   └── conform/                 # --output-space both のときのみ
   │       ├── cropped/
   │       │   ├── A_cropped_mask_1mm.nii.gz
   │       │   └── A_cropped_1mm.nii.gz
   │       ├── parcellated/
   │       │   └── A_Type1_Level5_1mm.nii.gz
   │       └── stripped/
   │           ├── A_stripped_mask_1mm.nii.gz
   │           └── A_stripped_1mm.nii.gz
   ├── ...

MODEL_FOLDER/
   ├ cropping.pth
   ├ stripping.pth
   └ parcellation.pth
```

OpenMAP-T1 は 3 つの 2.5D U-Net を使い、それぞれ矢状断・冠状断・水平断のスライスに適用して確率を平均します。`cropping` は 2 mm で頭部の位置を求め、`stripping` は頭蓋内容積を抽出し、`parcellation` は左右をまとめた 139 クラスと左右半球を予測して 280 領域に組み合わせます。そのあと前頭・中心・頭頂の脳溝を、幾何学的な規則で外側と内側に分けます。以前のバージョンの重み(`CNet`、`SSNet`、`PNet`、`HNet`)は、このバージョンでは使えません。

実行時のコンソール出力（標準出力・標準エラー出力・進捗ログ）は、自動的に `OUTPUT_FOLDER` 直下の `processing_log.txt` に保存されます。

処理に失敗した症例、短絡フラグでスキップした症例、または全脳体積が明らかに異常に小さい症例（デフォルト: 1 mm 等方グリッド上で 10,000 mm³ 未満）は、`OUTPUT_FOLDER` 直下の `failed_cases.csv` に記録されます。列は `case_id`, `input_path`, `status`（`failed`, `skipped`, `low_volume`）, `reason`, `total_brain_volume_mm3` です。

## 🗺️ Levelメタデータ（JHU-Atlas）
[`level/`](../../level/) フォルダには、JHU-atlas ベースのパーセレーションに対応する階層定義・対応表があります(OpenMAP-T1c で導入された、脳溝 CSF の内外分割・くも膜下槽を含む領域定義)。

- `level/OpenMAP-T1_multilevel_lookup_table_dictionary.csv` には、**Type1 Level5** の正式ROI名称と、各階層レベルへの対応情報が記載されています。
- Type1 のテキスト辞書は `Type1Level1.txt` から `Type1Level5.txt` です。
- Type2 のテキスト辞書は `Type2Level1.txt` から `Type2Level5.txt` です。各行は `番号<TAB>名前` で、パーセレーション画像のラベル値と、CSV ファイルの列の並びに対応します。
- Type2 Level5 は、前頭溝・中心溝・頭頂溝それぞれの外側と内側の脳溝 CSF を 1 つのラベルにまとめます。また、Level3 の対応では、左右のくも膜下槽をまとめます。

# 📎 補足情報
![supplementary_level](../../media/readme/Multilevel.png)
OpenMAP-T1は、脳全体を5つの階層的な構造レベルに分割します。最も粗いレベルは8つの構造からなり、最も細かいレベルは280の構造からなります。

* 追加の可視化と詳細な分析のために、[3D Slicer](https://www.slicer.org/) も利用できます。3D Slicerは、セグメンテーション、レジストレーション、3D可視化のための堅牢なツールを提供する、医療画像コンピューティングのための無料のオープンソースプラットフォームであり、OpenMAP-T1によって生成されたパーセレーションマップを探索するのに最適な選択肢です。

* 追加の可視化と詳細な分析のために、[ROIEditor](https://www.mristudio.org/installation.html) も優れたツールです。ROIEditorは、医療画像における関心領域（ROI）の作成と編集のために特別に設計された無料のオープンソースアプリケーションです。そのユーザーフレンドリーなインターフェースは正確なセグメンテーションと微調整を容易にし、OpenMAP-T1によって生成されたパーセレーションマップ上の特定の領域を分離して分析するのに理想的です。

## 🗺️ JHU-MNI Eve Atlas Viewer

JHU-MNI Eve の T1 テンプレート上で、OpenMAP-T1 の領域を Web ブラウザから閲覧できます。インストールは不要です。

**👉 [https://oishilab.github.io/JHU-MNI-Eve-Atlas-Viewer/](https://oishilab.github.io/JHU-MNI-Eve-Atlas-Viewer/)**

[![水平断・冠状断・矢状断、3D 表面、領域一覧を表示した JHU-MNI Eve Atlas Viewer](../../media/readme/atlas_viewer.png)](https://oishilab.github.io/JHU-MNI-Eve-Atlas-Viewer/)

- **表示**: 水平断・冠状断・矢状断と 3D 表面。MNI 座標も表示します。
- **階層**: Type 1 / Type 2 と Level 1〜5 を切り替えられます。
- **検索**: 領域名、コード、ラベル番号で探せます。
- **選択**: 左右の統合、複数領域の選択、3D での抽出表示ができます。
- **言語**: 英語(正式版)、日本語・中国語(GPT による翻訳)。

表示しているラベルは、JHU-MNI single-subject(JHU-MNI-ss、通称 Eve)アトラスの T1 テンプレートを OpenMAP-T1(V4)で分割した結果です。研究・教育目的のビューアです。ソースコードは [OishiLab/JHU-MNI-Eve-Atlas-Viewer](https://github.com/OishiLab/JHU-MNI-Eve-Atlas-Viewer) にあります。

# ❓ FAQ

* **異なるバージョンや更新前後のモデルで得た結果を同じ研究で使えますか？**<br>
同一研究では、全症例・全時点で同じコードと学習済みモデルを使用してください。V4 では SynthSeg を用いて、灰白質と白質の境界付近の教師ラベルを改良しました。組織境界や頭蓋内領域の分割方法が変わると、同じ画像でも領域別体積、頭蓋内容積（ICV）、皮質厚に差が生じることがあります。途中でモデルを更新する場合は、全画像を同じ条件で再解析することを推奨します。

* **FreeSurfer と皮質厚の測り方はどう違いますか？**<br>
[FreeSurfer](https://doi.org/10.1073/pnas.200033797) は白質表面と軟膜面を再構築し、各頂点で両方向の最短距離を平均します。OpenMAP-T1 は ANTs の DiReCT を使い、1 mm 等方性のボクセル上で皮質の内側と外側の境界を対応付け、その変位量から厚さを推定します。どちらも単位は mm ですが、計測値は異なることがあるため、同じ研究では計測方法を統一してください。

* **皮質厚の CSV にはどの値が出力されますか？ 計測にはどれくらい時間がかかりますか？**<br>
`--thickness` を指定すると、Type1 の Level 2〜5 について、各領域の皮質灰白質のうち厚さが正の値をとるボクセルの平均皮質厚を出力します。海馬と海馬采は対象外です。計測には CPU で1症例あたり約15分が追加でかかります。

* **OpenMAP-T1の貢献は何ですか？**<br>
RTX 3090 を使用する場合、OpenMAP-T1はT1強調画像を約32秒、CPUのみでも約3分半で処理します（[処理時間](#%EF%B8%8F-処理時間)を参照）。さらに、OpenMAP-T1は撮影環境の違いや脳萎縮に対して非常に高い堅牢性を持っています。

* **OpenMAP-T1ではどのアトラスが使用されていますか？**<br>
OpenMAP-T1はJHUアトラスを採用しています。

* **OpenMAP-T1は2D画像データで使用できますか？**<br>
論文には含まれていませんが、私たちの内部テストではOpenMAP-T1が2D画像でも機能することを示しています。ただし、2Dデータを使用すると一部の領域が失われる可能性があります。

* **OpenMAP-T1を実行するにはどれくらいのGPUメモリが必要ですか？**<br>
私たちはすべての実験を24 GBメモリを搭載したNVIDIA RTX3090 GPUで行いました。推論にはそれほど必要ありませんが、推論はCNNの完全畳み込みの性質を利用して実装されているため、必要なメモリ量は画像に依存します。典型的な画像であれば、4 GB未満のGPUメモリ消費で実行できるはずです。メモリ不足の問題が発生した場合は、以下を確認してください：1）データのボクセル間隔が正しいこと、2）MRI画像に頭部領域のみが含まれていること。

* **MacBookのApple Silicon（MPS）で利用できますか？**<br>
はい。OpenMAP-T1はApple Silicon Mac（Mシリーズ）搭載のMacBookでMPS（Metal Performance Shaders）をサポートしています。Apple Silicon搭載のMacBookで実行すると、利用可能な場合は自動的にMPSによるGPUアクセラレーションが使用され、CPUのみの実行より高速に処理されます。

* **OpenMAP-T1c はどうなりましたか？**<br>
以前のリリースには、脳実質を中心とする OpenMAP-T1 と、T2強調画像からレジストレーションしたラベルで学習し、脳溝・シルビウス裂・くも膜下槽などの CSF により注目する OpenMAP-T1c の 2 種類がありました。このバージョンは両方を合わせたラベルで学習した 1 つのモデルで、OpenMAP-T1c の領域定義を使います。JHU アトラスは [MRICloud](https://mricloud.org/) の頃から拡張が続けられており、以前の OpenMAP-T1 は従来(V10B)の定義に従っていたため、その出力の一部の CSF ラベルはこのバージョンと一対一には対応しません。さらに詳細かつ高精度に CSF をセグメンテーションしたい場合(T2強調画像が利用可能な場合)は、[OpenMAP-T2](https://github.com/OishiLab/OpenMAP-T2) のご使用をお勧めします。

* **Type 1とType 2の違いは何ですか？**<br>
Type 1は脳の表面構造を皮質と皮質下白質に分離して出力します。通常、ほとんどの場合でType 1が使用されます。対照的に、Type 2は皮質と皮質下白質を単一のROIとして出力します。Type 2は、データ分析においてROIの数を最小限に抑えたい場合や、低解像度のPET画像を使用して局所脳血流量などのパラメータを定量化する場合に採用されることがあります。

* **CSVに出力される各領域の体積の単位は何ですか。また、なぜ小数点以下がありませんか。**<br>
単位は立方ミリメートル（mm³）です。値が小数のない整数になるのは、前処理で画像を 1×1×1 mm の等方向ボクセルに合わせた（conform した）座標系で、各ROIのボクセル数を数えて体積を求めているためです。このタイミングでは各ボクセルの物理体積が 1 mm³ に対応するため、体積は整数で表されます。デフォルトでは NIfTI パーセレーション画像は N4 補正後の canonical 入力グリッドに戻して保存されます（`--output-space native`）。CSV と同じ 1 mm グリッドの NIfTI も欲しい場合は `--output-space conform` または `both` を指定してください（1 mm 版のファイル名には `_1mm` が付きます）。

* **`{basename}_Summary.csv` には何が出力されますか？**<br>
症例ごとに `csv/A_Summary.csv` に4つの体積を出力します（1 mm 等方性グリッド上で集計、単位は mm³）。`ICV_mm3` は全280領域の合計です。`Sulci_mm3` はシルビウス裂を含む左右の脳溝の合計、`Ventricles_mm3` は脈絡叢のラベルを含む脳室群の合計で、どちらも Type1 Level 2 の分類に従います。`BrainParenchyma_mm3` は ICV から脳溝・脳室・くも膜下槽の体積を引いた脳実質の体積です。

* **`{basename}_SylvianRatio.csv`（例: `A_SylvianRatio.csv`）とは何ですか。**<br>
前頭葉・中心溝・頭頂葉の脳溝 CSF 合計体積に対する左右シルビウス裂の体積比 `(Sylvian Fissure L+R) / (Frontal Sulcus LR + Central Sulcus LR + Parietal Sulcus LR)` を記録したものです。特発性正常圧水頭症（iNPH）における DESH（くも膜下腔の不均衡な拡大）などの評価指標として利用できます。

* **`failed_cases.csv` には何が記録されますか。**<br>
バッチ処理の終了時に、失敗した症例、`--only-face-cropping` / `--only-skull-stripping` でスキップした症例、または全脳ラベル体積が異常に小さい症例（デフォルト 10,000 mm³ 未満）が1件以上ある場合、`OUTPUT_FOLDER` 直下に `failed_cases.csv` が出力されます。

* **トレーニングコードも提供されますか？**<br>
いいえ。トレーニングコードは公開できないデータと密接に関連しているためです。

# 📝 引用
OpenMAP-T1 を利用する際は、medRxiv のプレプリントではなく、ジャーナルに掲載された論文（Human Brain Mapping, 2024）を引用してください。ジャーナル版と一致するよう、引用情報は **[PubMed](https://pubmed.ncbi.nlm.nih.gov/39523990/)** から取得してください。PubMed の **Cite** ボタンでは APA、MLA、AMA、NLM などの標準的な形式で引用文を取得できますので、投稿先のジャーナルや所属機関が求める形式を選んでください。BibTeX 形式のエントリも以下に掲載しています。

**BibTeX 形式:**
```bibtex
@article{nishimaki2024openmap,
  author={Nishimaki, Kei and Onda, Kengo and Ikuta, Kumpei and Chotiyanonta, Jill and Uchida, Yuto and Mori, Susumu and Iyatomi, Hitoshi and Oishi, Kenichi and Alzheimer's Disease Neuroimaging Initiative and {Australian Imaging Biomarkers and Lifestyle Flagship Study of Ageing}},
  title={OpenMAP-T1: A Rapid Deep-Learning Approach to Parcellate 280 Anatomical Regions to Cover the Whole Brain},
  journal={Human Brain Mapping},
  volume={45},
  number={16},
  pages={e70063},
  keywords={brain, deep-learning, MRI, parcellation, segmentation, T1},
  doi={10.1002/hbm.70063},
  url={https://onlinelibrary.wiley.com/doi/abs/10.1002/hbm.70063},
  eprint={https://onlinelibrary.wiley.com/doi/pdf/10.1002/hbm.70063},
  note={e70063 HBM-24-0380.R2},
  abstract={ABSTRACT This study introduces OpenMAP-T1, a deep-learning-based method for rapid and accurate whole-brain parcellation in T1-weighted brain MRI, which aims to overcome the limitations of conventional normalization-to-atlas-based approaches and multi-atlas label-fusion (MALF) techniques. Brain image parcellation is a fundamental process in neuroscientific and clinical research, enabling a detailed analysis of specific cerebral regions. Normalization-to-atlas-based methods have been employed for this task, but they face limitations due to variations in brain morphology, especially in pathological conditions. The MALF techniques improved the accuracy of the image parcellation and robustness to variations in brain morphology, but at the cost of high computational demand that requires a lengthy processing time. OpenMAP-T1 integrates several convolutional neural network models across six phases: preprocessing; cropping; skull-stripping; parcellation; hemisphere segmentation; and final merging. This process involves standardizing MRI images, isolating the brain tissue, and parcellating it into 280 anatomical structures that cover the whole brain, including detailed gray and white matter structures, while simplifying the parcellation processes and incorporating robust training to handle various scan types and conditions. The OpenMAP-T1 was validated on the Johns Hopkins University atlas library and eight available open resources, including real-world clinical images, and the demonstration of robustness across different datasets with variations in scanner types, magnetic field strengths, and image processing techniques, such as defacing. Compared with existing methods, OpenMAP-T1 significantly reduced the processing time per image from several hours to less than 90 s without compromising accuracy. It was particularly effective in handling images with intensity inhomogeneity and varying head positions, conditions commonly seen in clinical settings. The adaptability of OpenMAP-T1 to a wide range of MRI datasets and its robustness to various scan conditions highlight its potential as a versatile tool in neuroimaging.},
  year={2024}
}
```

## 皮質厚を計測した場合

`--thickness` を使用した場合は、OpenMAP-T1 の論文に加えて、以下の DiReCT の原著も引用してください。

Das SR, Avants BB, Grossman M, Gee JC. [Registration based cortical thickness measurement](https://doi.org/10.1016/j.neuroimage.2008.12.016). *NeuroImage*. 2009;45(3):867–879. [PubMed](https://pubmed.ncbi.nlm.nih.gov/19150502/)

```bibtex
@article{das2009direct,
  author = {Das, Sandhitsu R. and Avants, Brian B. and Grossman, Murray and Gee, James C.},
  title = {Registration based cortical thickness measurement},
  journal = {NeuroImage},
  year = {2009},
  volume = {45},
  number = {3},
  pages = {867--879},
  doi = {10.1016/j.neuroimage.2008.12.016}
}
```

# 📚 関連研究
以下の研究では、T1強調MRIにおける高度なセグメンテーションと分析にOpenMAP-T1が利用されています。
* **[Data-driven schizophrenia subtyping via brain atrophy trajectories and functional connectivity](https://www.nature.com/articles/s41398-026-03968-w)**  
   *著者:* Daisuke Yoshimaru, Kazuya Ouchi, Shuhei Shibukawa, Masakazu Ozawa, Motoki Hirabayashi, Ami Yuzawa, Tomokazu Tsurugizawa, Kenichi Oishi, Hirotaka James Okano;  
   *ジャーナル:* Translational Psychiatry
* **[Change points for dynamic biomarkers in the Alzheimer's disease pathological cascade: A 30-year cohort study](https://alz-journals.onlinelibrary.wiley.com/doi/full/10.1002/alz.70544)**  
   *著者:* Yuto Uchida, Kei Nishimaki, Anja Soldan, Corinne Pettigrew, Sara Grace Ho, Abhay Moghekar, Mei-Cheng Wang, Michael I. Miller, Marilyn Albert, Kenichi Oishi;
   *ジャーナル:* Alzheimer's & dementia
* **[Acceleration of Brain Atrophy and Progression From Normal Cognition to Mild Cognitive Impairment](https://jamanetwork.com/journals/jamanetworkopen/fullarticle/2825474)**  
   *著者:* Yuto Uchida, MD, PhD; Kei Nishimaki; Anja Soldan, PhD; Abhay Moghekar, MBBS; Marilyn Albert, PhD; Kenichi Oishi, MD, PhD;  
   *ジャーナル:* JAMA Network Open
* **[A Neural Network Approach to Identify Left–Right Orientation of Anatomical Brain MRI](https://pmc.ncbi.nlm.nih.gov/articles/PMC11808181/)**  
   *著者:* Kei Nishimaki; Hitoshi Iyatomi, PhD; Kenichi Oishi, MD, PhD;  
   *ジャーナル:* Brain and Behavior
* **[Preserved Limbic White Matter Predicts Favorable 2-Year Outcomes in Neonatal Hypoxic-Ischemic Encephalopathy](https://doi.org/10.1002/cns3.70047)**  
   *著者:* Xingyu Chen, Shuhei Tomoshige, Ria Wright, Vera J Burton, Gwendolyn Gerner, Nathanael Kuo, Jill S Chotiyanonta, Raul Chavez-Valdez, Ernest M Graham, Frances J Northington, Kenichi Oishi;  
   *ジャーナル:* Annals of the Child Neurology Society
* **[Utilizing routinely acquired clinical neuroimaging and electronic health record data to advance precision medicine in dementia care](https://doi.org/10.1080/09540261.2026.2714142)**  
   *著者:* Kenichi Oishi, Roy Adams, Milap A Nowrangi, Peter P Zandi, Constantine G Lyketsos;  
   *ジャーナル:* International Review of Psychiatry
