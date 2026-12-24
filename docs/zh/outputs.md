# OpenMAP-T1 的输出

**Languages**: [English](../en/outputs.md) | [日本語](../ja/outputs.md) | 中文

本页说明 OpenMAP-T1 为每张输入图像输出的文件，以及各图像的样子。文件夹结构请参见 [README](README.md#文件夹结构)。

![Pipeline](../../media/outputs/pipeline.png)

*从左到右：N4 校正后的输入（1 mm 处理网格）、cropping 的方框（黄色）、颅内容积 ICV（蓝色）、280 区域分区（Type1 Level5）、皮质厚度（`--thickness`）。各行为矢状面、冠状面和轴状面。*

## 各图像的生成方式

OpenMAP-T1 使用 3 个 2.5D U-Net。每个模型都由相邻 5 张切片预测矢状面、冠状面和轴状面的所有切片，并对三个方向的类别概率取平均。

| 步骤 | 模型 | 输出 |
|---|---|---|
| 预处理 | — | 统一为 RAS 方向，用 N4 校正信号不均匀，并重采样到 1 mm 体素的 256³ 网格。所有图像都在此网格上计算。 |
| 1. Cropping | `cropping.pth`（2 mm） | 无论头部位于视野何处，都求出包围大脑的方框，其中心用作下一步的中心。 |
| 2. Skull stripping | `stripping.pth` | 颅内容积（ICV：颅内的脑、脑脊液和脑室）。输入可以是整个头部、去脸图像或已去颅骨的图像。 |
| 3. Parcellation | `parcellation.pth` | 预测左右合并的 139 个区域和左右半球，并在 ICV 内组合为 280 个区域。随后按几何规则将额沟、中央沟和顶沟分为外侧与内侧（在正中矢状面坐标系中，以通过脑中心的铅垂线为轴 ±30° 的扇形）。 |
| 皮质厚度（可选） | ANTsPy | 对分区结果中的皮质应用 DiReCT（`ants.kelly_kapowski`）。 |

## 掩膜：`cropped/` 与 `stripped/`

| 文件 | 内容 |
|---|---|
| `cropped/A_cropped_mask.nii.gz` | cropping 的方框（内部为 1）。精度为 2 mm，刻意偏大，只需确保包含大脑。 |
| `cropped/A_cropped.nii.gz` | 方框内的 N4 校正图像。 |
| `stripped/A_stripped_mask.nii.gz` | 颅内容积（内部为 1）。 |
| `stripped/A_stripped.nii.gz` | ICV 内的 N4 校正图像（去颅骨图像）。 |

ICV 是全部 280 个区域的并集：掩膜内的每个体素在 `parcellated/` 中都有标签，`csv/A_Type1_Level1.csv` 的合计即为 ICV 体积。

每例的 `csv/A_Summary.csv` 包含在 1 mm 各向同性网格上统计的四项体积，单位为 mm³。`ICV_mm3` 是全部 280 个区域的总体积。按 Type1 Level 2 分类，`Sulci_mm3` 为双侧脑沟的总体积（含外侧裂），`Ventricles_mm3` 为脑室组的总体积（含脉络丛标签）。`BrainParenchyma_mm3` 为颅内容积减去脑沟、脑室和蛛网膜下池体积后的脑实质体积。

## 分区图像：`parcellated/`

每个文件都是标签图像，体素值为区域编号。各编号的名称见 `level/Type1LevelN.txt` / `level/Type2LevelN.txt`（也与 CSV 的列顺序一致）。最精细的 `Type1_Level5` 有 280 个区域，其他层级由其合并而成。

![Levels](../../media/outputs/levels.png)

*上两行为 Type1，下两行为 Type2 的 Level1～Level5（冠状面与轴状面）。颜色按区域区分（左右同色）。*

* **Type1** 将皮质与皮质下白质分开（例如 `SFG_L` 的皮质与 `SFG_L` 的白质是不同区域）。
* **Type2** 将皮质与其下方的白质合并为一个区域（例如 `SF_L`），适用于希望减少 ROI 数量或使用 PET 等低分辨率图像的情况。
* **Level1** 有 8 个区域（左右端脑、间脑、中脑、后脑、末脑、CSF），**Level5** 最为精细。
* CSF 也有对应区域：侧脑室、第三脑室、第四脑室，脑沟（额沟、中央沟、顶沟分为外侧与内侧，外侧裂，扣带沟、枕沟、颞沟），以及蛛网膜下腔脑池。`csv/A_SylvianRatio.csv` 输出 (外侧裂 L+R) / (额沟 + 中央沟 + 顶沟 L+R)。

## 体积：`csv/`

`csv/A_<层级>.csv` 每个区域一列，单位为 mm³。体积在 1 mm 处理网格上计数（1 体素 = 1 mm³），因此不受输入图像体素大小的影响。

## 皮质厚度：`thickness/`（使用 `--thickness` 时）

![Thickness](../../media/outputs/thickness.png)

*左：从脑室高度到头顶的轴状面皮质厚度图。右：各脑叶的平均皮质厚度（`csv/A_Thickness_Type1_Level3.csv`）。*

分区结果被转换为 DiReCT 所需的三种组织类别：

| 类别 | 区域 |
|---|---|
| 灰质 | 大脑皮质（Type1_Level2 的 `CerebralCortex`），不含海马和海马伞 |
| 白质（内侧） | 其他所有脑区：大脑白质、深部灰质、海马、海马伞、脑干、小脑 |
| CSF（外侧） | 脑沟、外侧裂、蛛网膜下腔脑池、脑室 |

DiReCT 在 1 mm 网格上运行，参数与 `antsCorticalThickness.sh` 相同（迭代 45 次，梯度步长 0.025，平滑 1.5，皮质厚度先验 10 mm）。在 CPU 上每例约需 15 分钟（约 10 核下测得）。

| 文件 | 内容 |
|---|---|
| `thickness/A_thickness.nii.gz` | 每个皮质体素的厚度（mm），其他位置为 0。 |
| `csv/A_Thickness_Type1_Level5.csv` … `csv/A_Thickness_Type1_Level2.csv` | 每个皮质区域的平均皮质厚度（mm），即区域内体素的平均值（例如 Type1 Level2 的 `CerebralCortex_L` 为左侧大脑皮质的平均值）。 |

皮质厚度表仅针对含有皮质区域的层级，即 Type1 Level2（大脑皮质）至 Level5。Type1 Level1（端脑）和 Type2 的各层级将皮质与白质等其他组织合并，因此没有皮质厚度。海马和海马伞不计算皮质厚度；包含它们的 `CerebralCortex`（Level2）与 `Limbic`（Level3）为其余皮质的平均值。

## 质控图像：`qc/`

用于快速目视检查大量病例的 PNG 图像。显示 1 mm 处理网格上的同一轴状面切片（通过 cropping 步骤求得的中心），叠加在 N4 校正图像上，采用神经学显示方式（前方朝上，右半球在右）。

| 文件 | 内容 |
|---|---|
| `qc/A_qc.png` | 三张图横向并排：cropping 方框（黄色轮廓）、颅内容积（蓝色）、280 个区域（Type1 Level5）。在分区完成时写出（使用 `--only-face-cropping` / `--only-skull-stripping` 时为到该步骤为止的图像）。 |
| `qc/A_thickness.png` | 皮质厚度，0～5 mm（使用 `--thickness` 时） |

图像在后台写出，每例仅增加不到 1 秒。

## 不同扫描仪与数据集

![Datasets](../../media/outputs/datasets.png)

*对来自不同公开数据集和扫描仪的图像应用同一流程的示例。*
