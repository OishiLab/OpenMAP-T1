![Cover](../../media/readme/Cover.png)

![Explain](../../media/readme/Explain.png)

# OpenMAP-T1
![Figure3](../../media/readme/Representative.png)

**语言**: [English](../../README.md) | [日本語 (Japanese)](../ja/README.md) | [中文 (Chinese)](../zh/README.md)

[![PubMed](https://img.shields.io/badge/PubMed-39523990-326599.svg)](https://pubmed.ncbi.nlm.nih.gov/39523990/)
[![Human Brain Mapping](https://img.shields.io/badge/Published-Human%20Brain%20Mapping-%2300629B)](https://onlinelibrary.wiley.com/doi/full/10.1002/hbm.70063)
![Python 3.12 / 3.13](https://img.shields.io/badge/Python-3.12%20%7C%203.13-brightgreen.svg)
[![HuggingFace Application](https://img.shields.io/badge/HuggingFace-Application-orange.svg)](https://huggingface.co/spaces/OishiLab/OpenMAP-T1)
![OpenMAP series: T1](https://img.shields.io/badge/OpenMAP%20series-T1-blue.svg)
[![RTX 3090: about 32 s per scan](https://img.shields.io/badge/RTX%203090-32%20s%20per%20scan-brightgreen.svg?logo=nvidia&logoColor=white)](#%EF%B8%8F-处理时间)
[![Apple M3 (MPS): about 50.5 s per scan](https://img.shields.io/badge/Apple%20M3%20%28MPS%29-50.5%20s%20per%20scan-blue.svg?logo=apple&logoColor=white)](#%EF%B8%8F-处理时间)
[![Output examples](https://img.shields.io/badge/Output-examples-8A2BE2.svg)](outputs.md)

[![GitHub — 50 stars — 感谢](https://img.shields.io/badge/GitHub-50%20Stars%20%E2%80%94%20%E6%84%9F%E8%B0%A2!-D5312A?style=for-the-badge&logo=github&logoColor=white)](https://github.com/OishiLab/OpenMAP-T1)

## OpenMAP-T1 V4 的主要改进

- **新增皮质厚度测量** — 使用 `--thickness` 可生成皮质厚度图，并以 CSV 格式导出各皮质区域的平均厚度，单位均为毫米。
- **脑脊液（CSF）分割** — V4 可分割脑沟、外侧裂和蛛网膜下池中的脑脊液区域。
- **跨数据集的鲁棒性更强** — V4 可处理更多类型的 T1 加权 MRI 数据，包括已用其他模型去除颅骨等非脑组织的图像。
- **皮质边界更清晰** — V4 能更清晰地勾勒出皮质灰质与其下方白质之间的分界线。
- **全脑分区速度更快** — 在默认设置下，单例总耗时（含启动和模型加载）在 RTX 3090 上约为 32 秒，在 Apple M3（MPS）上约为 50.5 秒。皮质厚度测量需额外时间。
- **新增网页图谱查看器** — 通过 [JHU-MNI Eve Atlas Viewer](https://oishilab.github.io/JHU-MNI-Eve-Atlas-Viewer/)，可在网页浏览器中浏览 JHU-MNI Eve T1 模板上的 280 个脑区（[详情](#%EF%B8%8F-jhu-mni-eve-atlas-viewer)）。

## 原始论文

**OpenMAP-T1：一种快速深度学习全脑分区方法，可覆盖 280 个解剖区域**<br>
**作者**: [Kei Nishimaki](https://scholar.google.com/citations?user=iJPjUEkAAAAJ&hl=ja), [Kengo Onda](https://scholar.google.com/citations?user=GEXxaywAAAAJ&hl=en), [Kumpei Ikuta](https://scholar.google.com/citations?user=Q9h-OP8AAAAJ&hl=ja), [Jill Chotiyanonta](https://www.researchgate.net/profile/Jill-Chotiyanonta), [Yuto Uchida](https://scholar.google.com/citations?user=rKPaAF4AAAAJ&hl=ja), [Susumu Mori](https://scholar.google.com/citations?user=eiGSZdMAAAAJ&hl=en), [Hitoshi Iyatomi](https://scholar.google.com/citations?user=ghyQxvIAAAAJ&hl=ja), [Kenichi Oishi](https://www.hopkinsmedicine.org/profiles/details/kenichi-oishi)<br>

The Russell H. Morgan Department of Radiology and Radiological Science, The Johns Hopkins University School of Medicine, Baltimore, MD, USA <br>
Department of Applied Informatics, Graduate School of Science and Engineering, Hosei University, Tokyo, Japan <br>
The Richman Family Precision Medicine Center of Excellence in Alzheimer's Disease, Johns Hopkins University School of Medicine, Baltimore, MD, USA<br>

<details>
<summary>摘要</summary>

*本研究介绍了 OpenMAP-T1，这是一种基于深度学习的 T1 加权脑 MRI 快速、准确全脑分区方法，旨在克服传统基于图谱归一化方法和多图谱标签融合（MALF）技术的局限性。脑图像分区是神经科学和临床研究中的基础步骤，可对特定脑区进行详细分析。基于图谱归一化的方法已被用于该任务，但在脑形态存在差异时（尤其是病理状态下）存在局限。MALF 技术提高了分区精度和对形态变化的鲁棒性，但需要大量计算时间。OpenMAP-T1 在六个阶段整合多个卷积神经网络模型：预处理、裁剪、去颅骨、分区、半球分割和最终合并。该流程包括 MRI 标准化、脑组织提取，以及将全脑划分为覆盖灰质和白质细节的 280 个解剖结构，同时简化分区流程并通过鲁棒训练适应多种扫描条件。OpenMAP-T1 在 8 个公开数据集（包括真实临床图像）上进行了验证，在不同扫描仪、磁场强度及去标识化等处理条件下表现出良好鲁棒性。与现有方法相比，OpenMAP-T1 将每张图像的处理时间从数小时缩短到 90 秒以内，且未牺牲精度。该方法对强度不均匀和头部位置变化等临床常见情况尤其有效，显示出作为神经影像通用工具的潜力。*

</details>

论文: https://onlinelibrary.wiley.com/doi/full/10.1002/hbm.70063<br>
在线应用: https://huggingface.co/spaces/OishiLab/OpenMAP-T1<br>
输出示例: **[OpenMAP-T1 的输出及图示说明](outputs.md)**（各层级分区、去颅骨、皮质厚度、质控图像）<br>
已发表于 **Human Brain Mapping**<br>

![OpenMAP-T1 在矢状面、冠状面和轴状面上的处理结果](../../media/outputs/pipeline.png)

*从左到右依次为 N4 校正后的 MRI、裁剪框（黄色）、颅内掩膜（蓝色）、280 个脑区的分区结果和可选的皮质厚度图（`--thickness`）。*

## 🧠 OpenMAP 系列
OpenMAP 是将全脑划分为 280 个解剖区域的深度学习模型系列。

- **OpenMAP-T1**（本仓库）以 T1 加权 MRI 为输入。本版本采用 OpenMAP-T1c 引入的区域定义（额沟、中央沟、顶沟的 CSF 分为外侧与内侧，外侧裂，蛛网膜下腔脑池）。OpenMAP-T1 与 OpenMAP-T1c 已合并为一个模型，不再有单独的 OpenMAP-T1c 模式。
- 若需根据 T2 加权 MRI 对 CSF 进行更精细的分割，请使用 **[OpenMAP-T2](https://github.com/OishiLab/OpenMAP-T2)**。

## 📋 运行环境
- **Python 3.12 或 3.13**（scipy 1.15 以及用于皮质厚度的 ANTsPy 仅提供到 Python 3.13 的 wheel）。Docker 镜像使用 Python 3.13.18。
- **PyTorch 2.14.1 及以上**。`uv sync` 按照 `uv.lock` 安装 2.15.0。使用 pip 时请单独安装 PyTorch。
- 其他固定版本：nibabel 5.4.2、numpy 2.3.5、pandas 3.0.6、scipy 1.15.3、SimpleITK 2.5.6、tqdm 4.70.1；`--thickness` 使用 antspyx 0.6.3（scipy 与 numpy 固定为 ANTsPy 支持的最新版本）

# 📦 安装
**OpenMAP-T1 基于 JHU-atlas，可输出全脑 280 区分区结果。**

## 使用 uv 安装（推荐）

[uv](https://github.com/astral-sh/uv) 是用 Rust 编写的高速 Python 依赖管理工具，可作为 pip 的更快替代方案。

0. 安装 uv<br>
   可通过以下方式安装：

   **macOS / Linux:**
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   **Windows:**
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

   或使用 pip:
   ```bash
   pip install uv
   ```

1. 克隆 [develop 分支](https://github.com/OishiLab/OpenMAP-T1/tree/develop) 并进入项目目录。
```
git clone --branch develop https://github.com/OishiLab/OpenMAP-T1.git
cd OpenMAP-T1
```

2. 安装依赖（包含 PyTorch）:
```
uv sync
```

3. 通过下方链接申请并下载 **OpenMAP-T1** 预训练模型，放置到服务器上的 `MODEL_FOLDER`。

4. 即可运行 OpenMAP-T1！

## 使用 pip 安装（可选）

0. 安装 **Python 3.12 或 3.13** 并创建虚拟环境。

1. 克隆 [develop 分支](https://github.com/OishiLab/OpenMAP-T1/tree/develop) 并进入项目目录。
```
git clone --branch develop https://github.com/OishiLab/OpenMAP-T1.git
cd OpenMAP-T1
```
2. 安装与你环境匹配的 PyTorch: https://pytorch.org/

请使用 PyTorch 2.14.1 或更高版本。如需与 `uv.lock` 一致，请选择 2.15.0。

选择环境后，页面会显示相应的安装命令。

![image](../../media/readme/PyTorch.png)

如需安装旧版 PyTorch，请访问：<br>
https://pytorch.org/get-started/previous-versions/

3. 安装 PyTorch 以外的依赖:
```
pip install -r requirements.txt
```
4. 通过下方链接申请并下载 **OpenMAP-T1** 预训练模型，放置到 `MODEL_FOLDER`。

5. 即可运行 OpenMAP-T1！

# 🐳 Docker
在 Docker 容器中构建和运行 OpenMAP-T1（包括在 Docker 中使用 GPU）的方法，请参见 **[docs/zh/docker.md](docker.md)**。

# ⬇️ 预训练模型下载
可通过以下链接申请下载：
[预训练模型下载链接](https://forms.office.com/Pages/ResponsePage.aspx?id=OPSkn-axO0eAP4b4rt8N7Iz6VabmlEBIhG4j3FiMk75UQUxBMkVPTzlIQTQ1UEZJSFY1NURDNzRERC4u)

![image](../../media/readme/Download_pretrained.png)

# 💻 所有命令
OpenMAP-T1 使用简单。可在 Linux、macOS 或 Windows 的终端中运行，支持 CPU 和 GPU；GPU 速度更快，建议优先使用。以下是最小示例。

## 基本用法
在终端中运行：

```bash
# uv（通过 uv sync 安装时）
uv run python src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER
```

```bash
# pip（先激活虚拟环境：source .venv/bin/activate）
python3 src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER
```

```bash
# 可选：将输出保存为 .nii（默认输出为 .nii.gz）
python3 src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER --output-ext .nii
```

* **-i INPUT_FOLDER**：输入脑 MRI 图像所在目录（或单个 `.nii` / `.nii.gz` 文件）。
* **-o OUTPUT_FOLDER**：结果输出目录，不存在时会自动创建。
* **-m MODEL_FOLDER**：包含预训练模型（`cropping.pth`、`stripping.pth`、`parcellation.pth`）的目录。
* **--output-ext {.nii.gz, .nii}**：输出 NIfTI 扩展名，默认为 `.nii.gz`。
* **--output-space {native, conform, both}**：`cropped/`、`stripped/`、`parcellated/`、`thickness/` 中 NIfTI 的体素网格。默认为 `native`。
   * `native`：重采样回 N4 校正后的 canonical 输入网格（默认；文件名与旧版相同）。
   * `conform`：保持 1 mm 等方 256³ 处理网格；文件名带 `_1mm` 后缀。
   * `both`：同时保存两种版本；1 mm 文件保存在 `conform/` 下，文件名带 `_1mm`。
* **--thickness**：同时使用 [ANTsPy](https://github.com/ANTsX/ANTsPy) 的 DiReCT（KellyKapowski）测量皮质厚度。需要 `antspyx`（`uv sync --extra thickness`；`requirements.txt` 和 Docker 镜像中已包含），在 CPU 上每例约增加 15 分钟。参见[皮质厚度](#-皮质厚度)。
* **--no-n4**：跳过 N4 偏置场校正（适用于已校正的图像）。
* **--batch-size**：每次前向推理处理的 2.5D 切片数，默认为 `16`。
* **--no-amp**：禁用 CUDA 自动混合精度（AMP），以全精度运行推理。

## 📏 皮质厚度
使用 `--thickness` 时，OpenMAP-T1 基于自身的分区结果，采用 ANTs 的 DiReCT 算法（`ants.kelly_kapowski`，即 `antsCorticalThickness.sh` 的方法，参数相同）测量皮质厚度。280 个区域被归为灰质（大脑皮质，不含海马和海马伞）、白质（其他所有脑区，包括深部灰质、脑干和小脑）和 CSF（脑沟、脑裂、脑池和脑室）。皮质厚度在 1 mm 处理网格上计算。

* `thickness/A_thickness.nii.gz`：皮质厚度图（mm，皮质以外为 0）。
* `csv/A_Thickness_Type1_Level5.csv` … `csv/A_Thickness_Type1_Level2.csv`：每个皮质区域的平均皮质厚度（mm，区域内体素的平均值）。仅输出含有皮质区域的层级，即 Type1 Level2（大脑皮质）至 Level5。Type1 Level1 与 Type2 将皮质与其他组织合并，因此没有皮质厚度表。海马和海马伞不计算皮质厚度，因此 `CerebralCortex`（Level2）与 `Limbic`（Level3）为其余皮质的平均值。

## 输出空间
推理在内部的 1 mm 等方网格上进行。默认将分区图与中间掩膜重采样回 N4 校正后的 canonical 输入几何（`native`）。若需保持 1 mm 网格或同时保存两种版本，请使用 `--output-space`：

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

1 mm 输出的文件名带 `_1mm` 后缀（例如 `A_Type1_Level5_1mm.nii.gz`、`A_cropped_mask_1mm.nii.gz`）。`original/` 文件夹始终按输入几何保存。CSV 区域体积始终在处理用的 1 mm 网格上计算，与此选项无关。

## 可选加速流程
OpenMAP-T1 支持以下互斥标志，仅执行特定步骤以缩短处理时间。

* **仅人脸裁剪**：若只需裁剪并跳过后续步骤：

```bash
# uv
uv run python src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER --only-face-cropping
```

```bash
# pip
python3 src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER --only-face-cropping
```

* **仅去颅骨**：若只需去颅骨并跳过其他步骤。去颅骨以人脸裁剪为前提，裁剪步骤不会被跳过：

```bash
# uv
uv run python src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER --only-skull-stripping
```

```bash
# pip
python3 src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER --only-skull-stripping
```

## ⚡ GPU 使用
OpenMAP-T1 在检测到 GPU 时会自动使用 CUDA（启动时显示 `Using device: cuda`）。建议尽可能使用 GPU 运行。单次运行使用一块 GPU。

**本地**指定 GPU（例如 GPU 1）时，在命令前添加 `CUDA_VISIBLE_DEVICES=N`：

```bash
# uv
CUDA_VISIBLE_DEVICES=1 uv run python src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER
```

```bash
# pip
CUDA_VISIBLE_DEVICES=1 python3 src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER
```

Windows 用户若出现错误，请将 `python3` 改为 `python`。

## ⏱️ 处理时间
**使用 RTX 3090 时，每例约需 32 秒**（含启动与模型加载；单例处理约 17～20 秒）。在输入文件夹中放入多张图像时，模型只加载一次，因此从第 2 例起，每例用时与下表的“单例处理”大致相同。使用 `--thickness` 时，每例另需约 15 分钟（CPU）。

以下为默认设置（`--output-space native`）下的实测值。处理时间会因图像大小、硬件以及机器的其他负载而异。

| 环境 | 设备 | 单例处理 | 单例总计（含启动与模型加载） |
|---|---|---|---|
| NVIDIA GeForce RTX 3090（1 块），启用 AMP | CUDA | 约 17～20 秒 | 约 32 秒 |
| Apple M3（16 GB 统一内存） | MPS | 约 47 秒 | 约 50.5 秒 |
| 仅 CPU（24 核） | CPU | 约 196 秒（3 分 16 秒） | 约 210 秒（3 分 30 秒） |

MPS 数据来自 V4 对单个病例的一次实测。含 N4 校正的处理耗时为 46.8 秒，从启动到完成模型加载、处理和所有文件写入共耗时 50.5 秒。

每次运行的第一例可能因预热而较慢。在 Apple Silicon 上，同时运行占用大量内存的其他应用会明显拖慢处理速度。

# 文件夹结构
各输出图像和表格的内容（附图）请参见 **[docs/zh/outputs.md](outputs.md)**。

输入图像须为 NIfTI 格式（`.nii` 或 `.nii.gz`）。默认输出为 `.nii.gz`（可用 `--output-ext .nii` 改为 `.nii`）。

下列目录树为 `--output-space native`（重采样回 N4 校正后的 canonical 输入网格）的默认结构。`--output-space conform` 使用相同子文件夹名，但文件保持 1 mm 网格，文件名带 `_1mm`（例如 `A_Type1_Level5_1mm.nii.gz`）。`--output-space both` 在下列 native 结构之外，将 1 mm 版本额外保存于 `conform/`（例如 `conform/parcellated/A_Type1_Level5_1mm.nii.gz`）。
```
INPUT_FOLDER/
   ├ A.nii or .nii.gz
   ├ B.nii or .nii.gz
   ├ *.nii or .nii.gz

OUTPUT_FOLDER/
   ├── processing_log.txt
   ├── failed_cases.csv             # 仅在出现失败、跳过或体积异常偏小病例时生成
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
   │   │   └── A_Thickness_*.csv     # 仅 --thickness 时（Type1 Level2～5）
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
   │   ├── qc                       # 目视检查用（PNG，一张轴状面切片）
   │   │   ├── A_qc.png             # cropping | skull stripping | parcellation
   │   │   └── A_thickness.png      # 仅 --thickness 时
   │   ├── stripped
   │   │   ├── A_stripped_mask.nii.gz
   │   │   └── A_stripped.nii.gz
   │   ├── thickness                # 仅 --thickness 时
   │   │   └── A_thickness.nii.gz
   │   └── conform/                 # 仅 --output-space both 时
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

OpenMAP-T1 使用 3 个 2.5D U-Net，分别应用于矢状面、冠状面和轴状面切片并平均其概率：`cropping` 以 2 mm 分辨率定位头部，`stripping` 提取颅内容积，`parcellation` 预测左右合并的 139 类及左右半球，并组合为 280 个区域。随后按几何规则将额沟、中央沟和顶沟分为外侧与内侧。旧版本的权重（`CNet`、`SSNet`、`PNet`、`HNet`）不能用于本版本。

运行时的所有终端输出（标准输出、标准错误及进度日志）都会自动保存在 `OUTPUT_FOLDER` 根目录下的 `processing_log.txt` 中。

若处理失败、被短接标志跳过，或全脑标签体积异常偏小（默认：1 mm 等方网格上 &lt; 10,000 mm³），会记录在 `OUTPUT_FOLDER` 根目录的 `failed_cases.csv` 中。列包括：`case_id`、`input_path`、`status`（`failed`、`skipped` 或 `low_volume`）、`reason`、`total_brain_volume_mm3`。

## 🗺️ Level 元数据（JHU-Atlas）
[`level/`](../../level/) 文件夹包含 JHU-atlas 分层定义与映射表（采用 OpenMAP-T1c 引入的区域定义，包括脑沟 CSF 内外分割及蛛网膜下腔脑池）。

- `level/OpenMAP-T1_multilevel_lookup_table_dictionary.csv` 记录了 **Type1 Level5** 的正式 ROI 名称及其多层级映射关系。
- Type1 文本字典命名为 `Type1Level1.txt` 到 `Type1Level5.txt`。
- Type2 文本字典命名为 `Type2Level1.txt` 到 `Type2Level5.txt`。每行格式为 `编号<TAB>名称`，与分区图像中的标签值以及 CSV 文件的列顺序一一对应。
- Type2 Level5 将额沟、中央沟和顶沟各自的外侧与内侧脑沟 CSF 合并为一个标签；Level3 的对应关系则将左右蛛网膜下腔池合并。

# 📎 补充信息
![supplementary_level](../../media/readme/Multilevel.png)
OpenMAP-T1 将全脑划分为五级层次结构，最粗级别为 8 个结构，最细级别为 280 个结构。

* 如需进一步可视化和详细分析，可使用 [3D Slicer](https://www.slicer.org/)。3D Slicer 是免费开源的医学图像计算平台，提供分割、配准和 3D 可视化工具，适合探索 OpenMAP-T1 生成的分区图。

* 也可使用 [ROIEditor](https://www.mristudio.org/installation.html)。ROIEditor 是专为医学影像 ROI 创建与编辑设计的免费开源应用，界面友好，便于在 OpenMAP-T1 分区图上分离和分析特定区域。

## 🗺️ JHU-MNI Eve Atlas Viewer

在网页浏览器中，基于 JHU-MNI Eve T1 模板浏览 OpenMAP-T1 的脑区，无需安装。

**👉 [https://oishilab.github.io/JHU-MNI-Eve-Atlas-Viewer/](https://oishilab.github.io/JHU-MNI-Eve-Atlas-Viewer/)**

[![显示轴状面、冠状面、矢状面、三维表面和脑区列表的 JHU-MNI Eve Atlas Viewer](../../media/readme/atlas_viewer.png)](https://oishilab.github.io/JHU-MNI-Eve-Atlas-Viewer/)

- **视图**：轴状面、冠状面、矢状面切片和三维表面，并显示 MNI 坐标。
- **层级**：可切换 Type 1 / Type 2 以及 Level 1–5。
- **搜索**：按脑区名称、代码或标签编号查找。
- **选择**：可合并左右、多选脑区，并在三维中单独显示。
- **语言**：英语（正式版本）、日语和中文（由 GPT 翻译）。

所显示的标签是 OpenMAP-T1（V4）对 JHU-MNI single-subject（JHU-MNI-ss，通称 Eve）图谱 T1 模板的分区结果。本查看器用于研究和教学。源代码见 [OishiLab/JHU-MNI-Eve-Atlas-Viewer](https://github.com/OishiLab/JHU-MNI-Eve-Atlas-Viewer)。

# ❓ 常见问题（FAQ）

* **同一项研究可以合并不同版本或模型更新前后的结果吗？**<br>
建议所有受试者和时间点使用相同的代码和模型权重。V4 使用 SynthSeg 改进了灰白质交界处的训练标注。组织边界和颅内区域分割方法的变化可能使同一扫描的脑区体积、颅内容积（ICV）和皮质厚度出现差异。如果研究中途更新模型，建议用相同条件重新处理全部图像。

* **皮质厚度的测量方法与 FreeSurfer 有何不同？**<br>
[FreeSurfer](https://doi.org/10.1073/pnas.200033797) 重建白质表面和软脑膜表面，在每个顶点取两个方向最短距离的平均值。OpenMAP-T1 使用 ANTs 的 DiReCT，在 1 mm 各向同性体素网格上根据皮质内外边界之间的位移估算厚度。两种方法均以毫米为单位，但测量值可能不同，建议同一研究使用统一的方法。

* **皮质厚度 CSV 报告哪些数值？测量需要多长时间？**<br>
使用 `--thickness` 后，Type1 的 Level 2 至 5 分别报告各脑区中厚度为正的皮质灰质体素的平均厚度，不包括海马和海马伞。使用 CPU 测量每例约需额外 15 分钟。

* **OpenMAP-T1 的主要贡献是什么？**<br>
使用 RTX 3090 时，OpenMAP-T1 可在约 32 秒内处理一张 T1 加权图像；仅使用 CPU 时约 3.5 分钟（参见[处理时间](#%EF%B8%8F-处理时间)）。此外，OpenMAP-T1 对成像环境差异和脑萎缩具有较高鲁棒性。

* **OpenMAP-T1 使用哪个图谱？**<br>
OpenMAP-T1 采用 JHU 图谱。

* **OpenMAP-T1 能否用于 2D 图像？**<br>
论文中未包含，但我们的内部测试表明 2D 图像也可运行。不过部分区域可能会丢失。

* **运行 OpenMAP-T1 需要多少 GPU 显存？**<br>
我们的实验在 24 GB 显存的 NVIDIA RTX3090 上进行。推理所需显存更少，但由于利用 CNN 的全卷积特性，实际需求取决于图像大小。典型图像可在 4 GB 以下显存运行。若出现显存不足，请检查：1）体素间距是否正确；2）MRI 是否仅包含头部区域。

* **OpenMAP-T1 是否支持 MacBook 的 Apple Silicon（MPS）？**<br>
支持。OpenMAP-T1 在 Apple Silicon Mac（M 系列芯片）上支持 MPS（Metal Performance Shaders）。可用时会自动使用 MPS 加速，比纯 CPU 更快。

* **OpenMAP-T1c 怎么样了？**<br>
以前的版本有两种：侧重脑实质的 OpenMAP-T1，以及使用从 T2 加权 MRI 配准的标签训练、更加关注脑沟、外侧裂和蛛网膜下腔脑池等 CSF 的 OpenMAP-T1c。本版本是使用两者合并后的标签训练的单一模型，并采用 OpenMAP-T1c 的区域定义。自 [MRICloud](https://mricloud.org/) 时期以来，JHU 图谱一直在持续扩展；以前的 OpenMAP-T1 沿用传统定义（V10B），因此其输出中有些 CSF 标签与本版本并非一一对应。如果您希望对 CSF 进行更加精细和准确的分割（在有 T2 加权图像的情况下），推荐使用 [OpenMAP-T2](https://github.com/OishiLab/OpenMAP-T2)。

* **Type 1 和 Type 2 有何区别？**<br>
Type 1 将脑表面结构分为皮层和皮层下白质，通常用于大多数情况。Type 2 将皮层和皮层下白质作为单一 ROI 输出，适用于希望减少 ROI 数量或使用低分辨率 PET 量化局部脑血流量等参数时。

* **CSV 输出的区域体积单位是什么？为何是整数？**<br>
单位为立方毫米（mm³）。数值为整数，是因为在预处理中将图像 conform 到 1×1×1 mm 各向同性体素后，以各 ROI 的体素数计算体积，每个体素对应 1 mm³。默认将 NIfTI 分区图重采样回 N4 校正后的 canonical 输入几何（`--output-space native`）。若也需要与 CSV 相同 1 mm 网格的 NIfTI，请使用 `--output-space conform` 或 `both`（1 mm 版文件名带 `_1mm`）。

* **`{basename}_Summary.csv` 包含哪些指标？**<br>
每例的 `csv/A_Summary.csv` 包含在 1 mm 各向同性网格上统计的四项体积，单位为 mm³。`ICV_mm3` 是全部 280 个区域的总体积。按 Type1 Level 2 分类，`Sulci_mm3` 为双侧脑沟的总体积（含外侧裂），`Ventricles_mm3` 为脑室组的总体积（含脉络丛标签）。`BrainParenchyma_mm3` 为颅内容积减去脑沟、脑室和蛛网膜下池体积后的脑实质体积。

* **`{basename}_SylvianRatio.csv`（例如 `A_SylvianRatio.csv`）是什么？**<br>
该文件记录双侧外侧裂（Sylvian fissure）体积与额叶、中央沟及顶叶脑沟 CSF 总体积之比：`(Sylvian Fissure L+R) / (Frontal Sulcus LR + Central Sulcus LR + Parietal Sulcus LR)`。可用于定量评估特发性正常压力脑积水（iNPH）中的蛛网膜下腔不成比例扩大（DESH）等特征。

* **`failed_cases.csv` 记录什么内容？**<br>
批量处理结束时，若有失败、被 `--only-face-cropping` / `--only-skull-stripping` 跳过，或全脑标签体积异常偏小（默认 &lt; 10,000 mm³）的病例，会在 `OUTPUT_FOLDER` 下生成 `failed_cases.csv`。

* **是否提供训练代码？**<br>
不提供。训练代码与无法公开的数据紧密相关。

# 📝 引用
使用 OpenMAP-T1 时，请引用已发表的期刊论文（Human Brain Mapping, 2024），而不是 medRxiv 预印本。请从 **[PubMed](https://pubmed.ncbi.nlm.nih.gov/39523990/)** 获取引用信息，以确保与期刊版本一致。PubMed 的 **Cite** 按钮可提供 APA、MLA、AMA、NLM 等标准格式的引用，请选择您投稿的期刊或所在机构要求的格式。下方也提供了 BibTeX 条目。

**BibTeX 格式:**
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

## 皮质厚度测量

如果使用了 `--thickness`，请在引用 OpenMAP-T1 论文的同时引用以下 DiReCT 原始论文。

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

# 📚 相关研究
以下研究在 T1 加权 MRI 的高级分割与分析中使用了 OpenMAP-T1。
* **[Data-driven schizophrenia subtyping via brain atrophy trajectories and functional connectivity](https://www.nature.com/articles/s41398-026-03968-w)**  
   *作者:* Daisuke Yoshimaru, Kazuya Ouchi, Shuhei Shibukawa, Masakazu Ozawa, Motoki Hirabayashi, Ami Yuzawa, Tomokazu Tsurugizawa, Kenichi Oishi, Hirotaka James Okano;  
   *期刊:* Translational Psychiatry
* **[Change points for dynamic biomarkers in the Alzheimer's disease pathological cascade: A 30-year cohort study](https://alz-journals.onlinelibrary.wiley.com/doi/full/10.1002/alz.70544)**  
   *作者:* Yuto Uchida, Kei Nishimaki, Anja Soldan, Corinne Pettigrew, Sara Grace Ho, Abhay Moghekar, Mei-Cheng Wang, Michael I. Miller, Marilyn Albert, Kenichi Oishi;
   *期刊:* Alzheimer's & dementia
* **[Acceleration of Brain Atrophy and Progression From Normal Cognition to Mild Cognitive Impairment](https://jamanetwork.com/journals/jamanetworkopen/fullarticle/2825474)**  
   *作者:* Yuto Uchida, MD, PhD; Kei Nishimaki; Anja Soldan, PhD; Abhay Moghekar, MBBS; Marilyn Albert, PhD; Kenichi Oishi, MD, PhD;  
   *期刊:* JAMA Network Open
* **[A Neural Network Approach to Identify Left–Right Orientation of Anatomical Brain MRI](https://pmc.ncbi.nlm.nih.gov/articles/PMC11808181/)**  
   *作者:* Kei Nishimaki; Hitoshi Iyatomi, PhD; Kenichi Oishi, MD, PhD;  
   *期刊:* Brain and Behavior
* **[Preserved Limbic White Matter Predicts Favorable 2-Year Outcomes in Neonatal Hypoxic-Ischemic Encephalopathy](https://doi.org/10.1002/cns3.70047)**  
   *作者:* Xingyu Chen, Shuhei Tomoshige, Ria Wright, Vera J Burton, Gwendolyn Gerner, Nathanael Kuo, Jill S Chotiyanonta, Raul Chavez-Valdez, Ernest M Graham, Frances J Northington, Kenichi Oishi;  
   *期刊:* Annals of the Child Neurology Society
* **[Utilizing routinely acquired clinical neuroimaging and electronic health record data to advance precision medicine in dementia care](https://doi.org/10.1080/09540261.2026.2714142)**  
   *作者:* Kenichi Oishi, Roy Adams, Milap A Nowrangi, Peter P Zandi, Constantine G Lyketsos;  
   *期刊:* International Review of Psychiatry
