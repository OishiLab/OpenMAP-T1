# OpenMAP-T1 の出力

**Languages**: [English](../en/outputs.md) | 日本語 | [中文](../zh/outputs.md)

このページでは、OpenMAP-T1 が入力画像ごとに出力するファイルと、それぞれのマップの見え方を説明します。フォルダ構成は [README](README.md#フォルダ構成) を参照してください。

![Pipeline](../../media/outputs/pipeline.png)

*左から、N4 補正後の入力(1 mm の処理グリッド)、cropping の箱(黄)、頭蓋内容積 ICV(青)、280 領域のパーセレーション(Type1 Level5)、皮質厚(`--thickness`)。行は矢状断・冠状断・水平断です。*

## マップの作り方

OpenMAP-T1 は 3 つの 2.5D U-Net を使います。どのモデルも、矢状断・冠状断・水平断のすべてのスライスを隣接 5 スライスから予測し、3 方向の確率を平均します。

| 段階 | モデル | 出力 |
|---|---|---|
| 前処理 | — | RAS 向きにそろえ、N4 で信号ムラを補正し、1 mm ボクセルの 256³ グリッドに変換します。すべてのマップはこのグリッドで計算します。 |
| 1. Cropping | `cropping.pth`(2 mm) | 頭が視野のどこにあっても、脳を囲む箱を求めます。その中心を次の段階の中心に使います。 |
| 2. Skull stripping | `stripping.pth` | 頭蓋内容積(ICV:頭蓋内の脳・脳脊髄液・脳室)。入力は頭部全体、顔を削った画像、すでに skull stripping 済みの画像のどれでも構いません。 |
| 3. Parcellation | `parcellation.pth` | 左右をまとめた 139 領域と、左右半球を予測し、ICV の中で 280 領域に組み合わせます。そのあと前頭・中心・頭頂の脳溝を、幾何学的な規則で外側(Exter)と内側(Inter)に分けます(正中矢状面の座標系で、脳の中心を通る鉛直線から ±30° の扇形)。 |
| 皮質厚(任意) | ANTsPy | パーセレーションの皮質に DiReCT(`ants.kelly_kapowski`)を適用します。 |

## マスク:`cropped/` と `stripped/`

| ファイル | 内容 |
|---|---|
| `cropped/A_cropped_mask.nii.gz` | cropping の箱(内側が 1)。2 mm の粗いもので、脳を確実に含むようにわざと大きめです。 |
| `cropped/A_cropped.nii.gz` | 箱の中の N4 補正画像。 |
| `stripped/A_stripped_mask.nii.gz` | 頭蓋内容積(内側が 1)。 |
| `stripped/A_stripped.nii.gz` | ICV の中の N4 補正画像(skull stripping 後の画像)。 |

ICV は 280 領域すべてを合わせたものです。マスクのすべてのボクセルに `parcellated/` のラベルがあり、`csv/A_Type1_Level1.csv` の合計が ICV の体積になります。

症例ごとに `csv/A_Summary.csv` に4つの体積を出力します（1 mm 等方性グリッド上で集計、単位は mm³）。`ICV_mm3` は全280領域の合計です。`Sulci_mm3` はシルビウス裂を含む左右の脳溝の合計、`Ventricles_mm3` は脈絡叢のラベルを含む脳室群の合計で、どちらも Type1 Level 2 の分類に従います。`BrainParenchyma_mm3` は ICV から脳溝・脳室・くも膜下槽の体積を引いた脳実質の体積です。

## パーセレーションマップ:`parcellated/`

各ファイルはラベル画像で、ボクセル値が領域番号です。番号ごとの名前は `level/Type1LevelN.txt` / `level/Type2LevelN.txt` にあり、CSV の列の順番とも一致します。最も細かい `Type1_Level5` が 280 領域で、ほかのレベルはそれをまとめたものです。

![Levels](../../media/outputs/levels.png)

*上 2 行が Type1、下 2 行が Type2 の Level1〜Level5(冠状断と水平断)。色は領域ごと(左右は同じ色)です。*

* **Type1** は皮質と皮質下白質を分けます(例:`SFG_L` の皮質と `SFG_L` の白質は別の領域)。
* **Type2** は皮質とその下の白質を 1 つの領域にまとめます(例:`SF_L`)。ROI の数を減らしたいときや、PET のような解像度の低い画像に使えます。
* **Level1** は 8 領域(左右の終脳・間脳、中脳、後脳、髄脳、CSF)、**Level5** が最も詳細です。
* CSF にも領域があります。側脳室・第三脳室・第四脳室、脳溝(前頭・中心・頭頂の脳溝は外側と内側に分割、シルビウス裂、帯状溝・後頭溝・側頭溝)、くも膜下槽です。`csv/A_SylvianRatio.csv` には (シルビウス裂 L+R) / (前頭溝 + 中心溝 + 頭頂溝 L+R) を出力します。

## 体積:`csv/`

`csv/A_<レベル>.csv` は領域ごとに 1 列で、体積は mm³ です。1 mm の処理グリッドで数えた値(1 ボクセル = 1 mm³)なので、入力画像のボクセルサイズに左右されません。

## 皮質厚:`thickness/`(`--thickness` のとき)

![Thickness](../../media/outputs/thickness.png)

*左:脳室の高さから頭頂までの水平断の皮質厚マップ。右:脳葉ごとの平均皮質厚(`csv/A_Thickness_Type1_Level3.csv`)。*

パーセレーションを、DiReCT が使う 3 つの組織クラスに変換します。

| クラス | 領域 |
|---|---|
| 灰白質 | 大脳皮質(Type1_Level2 の `CerebralCortex`)。海馬と海馬采は除く |
| 白質(内側) | それ以外の脳の領域:大脳白質、深部灰白質、海馬、海馬采、脳幹、小脳 |
| CSF(外側) | 脳溝、シルビウス裂、くも膜下槽、脳室 |

DiReCT は 1 mm グリッドで、`antsCorticalThickness.sh` と同じパラメータ(反復 45 回、勾配ステップ 0.025、平滑化 1.5、皮質厚の事前値 10 mm)で実行します。CPU で 1 例あたり約 15 分かかります(約 10 コアで計測)。

| ファイル | 内容 |
|---|---|
| `thickness/A_thickness.nii.gz` | 皮質の各ボクセルの皮質厚(mm)。皮質以外は 0。 |
| `csv/A_Thickness_Type1_Level5.csv` … `csv/A_Thickness_Type1_Level2.csv` | 皮質の各領域の平均皮質厚(mm)。領域内のボクセルの平均です(例:Type1 Level2 の `CerebralCortex_L` は左大脳皮質の平均)。 |

皮質厚の表は、皮質の領域があるレベル、つまり Type1 Level2(大脳皮質)〜Level5 だけです。Type1 Level1(終脳)と Type2 の各レベルは、皮質を白質などほかの組織とまとめた領域なので、皮質厚はありません。海馬と海馬采は皮質厚の対象外です。これらを含む `CerebralCortex`(Level2)と `Limbic`(Level3)は、それ以外の皮質の平均です。

## 確認用画像:`qc/`

多数の症例をすばやく目視確認するための PNG です。1 mm の処理グリッドの同じ水平断(cropping の中心を通る断面)を、N4 補正画像に重ねて表示します。向きは神経学的表示(前が上、右半球が右)です。

| ファイル | 内容 |
|---|---|
| `qc/A_qc.png` | 3 枚を横に並べた画像:cropping の箱(黄色の輪郭)、頭蓋内容積(青)、280 領域(Type1 Level5)。パーセレーションが終わった時点で書き出します(`--only-face-cropping` / `--only-skull-stripping` のときは、その段階までの画像)。 |
| `qc/A_thickness.png` | 皮質厚、0〜5 mm(`--thickness` のとき) |

書き出しはバックグラウンドで行うので、1 症例あたりの追加時間は 1 秒未満です。

## さまざまなスキャナ・データセット

![Datasets](../../media/outputs/datasets.png)

*公開データセットの異なるスキャナの画像に、同じパイプラインを適用した例。*
