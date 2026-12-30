![Cover](media/readme/Cover.png)

![Explain](media/readme/Explain.png)

# OpenMAP-T1
![Figure3](media/readme/Representative.png)

**Languages**: [English](README.md) | [日本語 (Japanese)](docs/ja/README.md) | [中文 (Chinese)](docs/zh/README.md)

[![PubMed](https://img.shields.io/badge/PubMed-39523990-326599.svg)](https://pubmed.ncbi.nlm.nih.gov/39523990/)
[![Human Brain Mapping](https://img.shields.io/badge/Published-Human%20Brain%20Mapping-%2300629B)](https://onlinelibrary.wiley.com/doi/full/10.1002/hbm.70063)
![Python 3.12 / 3.13](https://img.shields.io/badge/Python-3.12%20%7C%203.13-brightgreen.svg)
[![HuggingFace Application](https://img.shields.io/badge/HuggingFace-Application-orange.svg)](https://huggingface.co/spaces/OishiLab/OpenMAP-T1)
![OpenMAP series: T1](https://img.shields.io/badge/OpenMAP%20series-T1-blue.svg)
[![RTX 3090: about 32 s per scan](https://img.shields.io/badge/RTX%203090-32%20s%20per%20scan-brightgreen.svg?logo=nvidia&logoColor=white)](#%EF%B8%8F-processing-time)
[![Apple M3 (MPS): about 50.5 s per scan](https://img.shields.io/badge/Apple%20M3%20%28MPS%29-50.5%20s%20per%20scan-blue.svg?logo=apple&logoColor=white)](#%EF%B8%8F-processing-time)
[![Output examples](https://img.shields.io/badge/Output-examples-8A2BE2.svg)](docs/en/outputs.md)

[![Thank you — 50 GitHub stars](https://img.shields.io/badge/thank%20you!-50%20GitHub%20stars-D5312A?style=for-the-badge&logo=github&logoColor=white)](https://github.com/OishiLab/OpenMAP-T1)

## What's new in OpenMAP-T1 V4

- **Cortical thickness measurements.** Use `--thickness` to generate a thickness map and export mean thickness by cortical region to CSV, both in millimeters.
- **CSF segmentation.** V4 segments cerebrospinal fluid (CSF) in the cortical sulci, Sylvian fissures and subarachnoid cisterns.
- **More robust segmentation across datasets.** V4 handles a wider range of T1-weighted MRI datasets, including scans already skull-stripped by another model.
- **Clearer cortical boundaries.** V4 better delineates the boundary between cortical gray matter and the underlying white matter.
- **Faster whole-brain parcellation.** With default settings, processing one scan took about 32 seconds on an RTX 3090 and 50.5 seconds on an Apple M3 (MPS), including startup and model loading. Measuring cortical thickness takes additional time.
- **Web atlas viewer.** Browse the 280 regions on the JHU-MNI Eve T1 template in your web browser with the [JHU-MNI Eve Atlas Viewer](https://oishilab.github.io/JHU-MNI-Eve-Atlas-Viewer/) ([details](#%EF%B8%8F-jhu-mni-eve-atlas-viewer)).

## Original publication

**OpenMAP-T1: A Rapid Deep-Learning Approach to Parcellate 280 Anatomical Regions to Cover the Whole Brain**<br>
**Author**: [Kei Nishimaki](https://scholar.google.com/citations?user=iJPjUEkAAAAJ&hl=ja), [Kengo Onda](https://scholar.google.com/citations?user=GEXxaywAAAAJ&hl=en), [Kumpei Ikuta](https://scholar.google.com/citations?user=Q9h-OP8AAAAJ&hl=ja), [Jill Chotiyanonta](https://www.researchgate.net/profile/Jill-Chotiyanonta), [Yuto Uchida](https://scholar.google.com/citations?user=rKPaAF4AAAAJ&hl=ja), [Susumu Mori](https://scholar.google.com/citations?user=eiGSZdMAAAAJ&hl=en), [Hitoshi Iyatomi](https://scholar.google.com/citations?user=ghyQxvIAAAAJ&hl=ja), [Kenichi Oishi](https://www.hopkinsmedicine.org/profiles/details/kenichi-oishi)<br>

The Russell H. Morgan Department of Radiology and Radiological Science, The Johns Hopkins University School of Medicine, Baltimore, MD, USA <br>
Department of Applied Informatics, Graduate School of Science and Engineering, Hosei University, Tokyo, Japan <br>
The Richman Family Precision Medicine Center of Excellence in Alzheimer's Disease, Johns Hopkins University School of Medicine, Baltimore, MD, USA<br>

<details>
<summary>Abstract</summary>

*This study introduces OpenMAP-T1, a deep learning-based method for rapid and accurate whole brain parcellation in T1-weighted brain MRI, aiming to overcome the limitations of conventional normalization-to-atlas-based approaches and multi-atlas label-fusion (MALF) techniques. Brain image parcellation is a fundamental process in neuroscientific and clinical research, enabling detailed analysis of specific cerebral regions. Normalization-to-atlas-based methods have been employed for this task, but they face limitations due to variations in brain morphology, especially in pathological conditions. The MALF techniques improved the accuracy of the image parcellation and robustness to variations in brain morphology but at the cost of high computational demand that requires lengthy processing time. OpenMAP-T1 integrates several convolutional neural network models across six phases: preprocessing, cropping, skull stripping, parcellation, hemisphere segmentation, and final merging. This process involves standardizing MRI images, isolating the brain tissue, and parcellating it into 280 anatomical structures that cover the whole brain, including detailed gray and white matter structures, while simplifying the parcellation processes and incorporating robust training to handle various scan types and conditions. The OpenMAP-T1 was tested on eight available open resources, including real-world clinical images, demonstrating robustness across different datasets with variations in scanner types, magnetic field strengths, and image processing techniques like defacing. Compared to existing methods, OpenMAP-T1 significantly reduced the processing time per image from several hours to less than 90 seconds without compromising accuracy. It was particularly effective in handling images with intensity inhomogeneity and varying head positions, conditions commonly seen in clinical settings. The adaptability of OpenMAP-T1 to a wide range of MRI datasets and robustness to various scan conditions highlight its potential as a versatile tool in neuroimaging.*

</details>

Paper: https://onlinelibrary.wiley.com/doi/full/10.1002/hbm.70063<br>
Cloud Application: https://huggingface.co/spaces/OishiLab/OpenMAP-T1<br>
Output examples: **[what OpenMAP-T1 produces, with figures](docs/en/outputs.md)** (parcellation at every level, skull stripping, cortical thickness, QC images)<br>
Published in **Human Brain Mapping**<br>

![OpenMAP-T1 pipeline in sagittal, coronal and axial views](media/outputs/pipeline.png)

*From left to right, the columns show the N4-corrected MRI, cropping box (yellow), intracranial mask (blue), 280-region parcellation and optional cortical thickness (`--thickness`).*

## 🧠 OpenMAP series
OpenMAP is a family of deep-learning models that parcellate the whole brain into 280 anatomical regions.

- **OpenMAP-T1** (this repository) takes a T1-weighted MRI. This version uses the region definitions that were introduced with OpenMAP-T1c (CSF of the cortical sulci split into external and internal parts, Sylvian fissures, and subarachnoid cisterns), so OpenMAP-T1 and OpenMAP-T1c are now one model and there is no separate OpenMAP-T1c mode.
- For finer CSF segmentation from a T2-weighted MRI, use **[OpenMAP-T2](https://github.com/OishiLab/OpenMAP-T2)**.

## 📋 Requirements
- **Python 3.12 or 3.13** (scipy 1.15 and ANTsPy, used for the cortical thickness, have wheels up to Python 3.13). The Docker image uses Python 3.13.18.
- **PyTorch 2.14.1 or later**. The project lockfile selects 2.15.0 for `uv sync`. For pip, install PyTorch separately.
- Other pinned libraries: nibabel 5.4.2, numpy 2.3.5, pandas 3.0.6, scipy 1.15.3, SimpleITK 2.5.6, tqdm 4.70.1; antspyx 0.6.3 for `--thickness` (scipy and numpy are pinned to the newest versions ANTsPy supports)

# 📦 Installation
**OpenMAP-T1 parcellates the whole brain into 280 anatomical regions using the JHU atlas.**

## Installation with uv (Recommended)

[uv](https://github.com/astral-sh/uv) is an extremely fast Python package installer and resolver written in Rust. It provides a faster alternative to pip for managing dependencies.

0. Install uv<br>
   Install uv using one of the following methods:

   **macOS and Linux:**
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   **Windows:**
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

   Or using pip:
   ```bash
   pip install uv
   ```

1. Clone the [develop branch](https://github.com/OishiLab/OpenMAP-T1/tree/develop) and enter the project directory.
```
git clone --branch develop https://github.com/OishiLab/OpenMAP-T1.git
cd OpenMAP-T1
```

2. Install dependencies with uv (including PyTorch):
```
uv sync
```

3. Request and download the **OpenMAP-T1** pretrained models using the link below. Place all three `.pth` files directly in `MODEL_FOLDER`.

4. You can run OpenMAP-T1!

## Installation with pip (Alternative)

0. Install **Python 3.12 or 3.13** and create a virtual environment.

1. Clone the [develop branch](https://github.com/OishiLab/OpenMAP-T1/tree/develop) and enter the project directory.
```
git clone --branch develop https://github.com/OishiLab/OpenMAP-T1.git
cd OpenMAP-T1
```
2. Install PyTorch compatible with your environment.<br>
https://pytorch.org/

Use PyTorch 2.14.1 or later. To match `uv.lock`, choose 2.15.0.

Once you select your environment, the required commands will be displayed.

![image](media/readme/PyTorch.png)

If you want to install an older PyTorch environment, you can download it from the link below.<br>
https://pytorch.org/get-started/previous-versions/

3. Install libraries other than PyTorch:
```
pip install -r requirements.txt
```
4. Request and download the **OpenMAP-T1** pretrained models using the link below. Place all three `.pth` files directly in `MODEL_FOLDER`.

5. You can run OpenMAP-T1!

# 🐳 Docker
To build and run OpenMAP-T1 in a Docker container (including GPU use in Docker), see **[docs/en/docker.md](docs/en/docker.md)**.

# ⬇️ How to download the pretrained model.
You can get the pretrained model from this link.
[Link of pretrained model](https://forms.office.com/Pages/ResponsePage.aspx?id=OPSkn-axO0eAP4b4rt8N7Iz6VabmlEBIhG4j3FiMk75UQUxBMkVPTzlIQTQ1UEZJSFY1NURDNzRERC4u)

![image](media/readme/Download_pretrained.png)

# 💻 All Commands
Using OpenMAP-T1 is straightforward. You can use it in a terminal on Linux, macOS, or Windows. We provide CPU as well as GPU support. Running on GPU is a lot faster though and should always be preferred. Here is a minimal example of how you can use OpenMAP-T1.

## Basic Usage
Run the script from your terminal using:

```bash
# uv (if you installed with uv sync)
uv run python src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER
```

```bash
# pip (activate virtual environment first: source .venv/bin/activate)
python3 src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER
```

```bash
# Save outputs as .nii (optional; default is .nii.gz)
python3 src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER --output-ext .nii
```

* **-i INPUT_FOLDER**: Specifies the folder containing the input brain MRI images (or a single `.nii` / `.nii.gz` file).
* **-o OUTPUT_FOLDER**: Defines the folder where the results will be saved. This folder will be created automatically if it does not exist.
* **-m MODEL_FOLDER**: Indicates the folder containing the pretrained models (`cropping.pth`, `stripping.pth`, `parcellation.pth`).
* **--output-ext {.nii.gz, .nii}**: Output extension for generated NIfTI files. Default is `.nii.gz`.
* **--output-space {native, conform, both}**: Voxel grid for saved NIfTI outputs in `cropped/`, `stripped/`, `parcellated/`, and `thickness/`. Default is `native`.
   * `native`: Resample to the N4-corrected canonical input grid (default; same filenames as in earlier releases).
   * `conform`: Keep the 1 mm isotropic 256³ processing grid; filenames include the `_1mm` suffix.
   * `both`: Write both versions; 1 mm files are saved under `conform/` with the `_1mm` suffix.
* **--thickness**: Also measure the cortical thickness with [ANTsPy](https://github.com/ANTsX/ANTsPy) (DiReCT / KellyKapowski). Requires `antspyx` (`uv sync --extra thickness`; included in `requirements.txt` and in the Docker image) and adds about 15 minutes per case on the CPU. See [Cortical Thickness](#-cortical-thickness).
* **--no-n4**: Skip the N4 bias field correction (for images that are already bias-corrected).
* **--batch-size**: Number of 2.5D slices processed per forward pass. Default is `16`.
* **--no-amp**: Disable CUDA automatic mixed precision (run CUDA inference in full precision).

## 📏 Cortical Thickness
With `--thickness`, OpenMAP-T1 measures the cortical thickness from its own parcellation with the DiReCT algorithm of ANTs (`ants.kelly_kapowski`, the method of `antsCorticalThickness.sh`, with the same parameters). The 280 regions are grouped into grey matter (the cerebral cortex, without the hippocampus and fimbria), white matter (every other brain region, including deep grey matter, brainstem and cerebellum), and CSF (sulci, fissures, cisterns and ventricles). The thickness is computed on the 1 mm processing grid.

* `thickness/A_thickness.nii.gz`: thickness map in mm (0 outside the cortex).
* `csv/A_Thickness_Type1_Level5.csv` … `csv/A_Thickness_Type1_Level2.csv`: mean thickness (mm) of every cortical region (the mean over its voxels), for the levels that have cortical regions: Type1 Level2 (cerebral cortex) to Level5. Type1 Level1 and Type2 merge the cortex with other tissue and have no thickness table. The hippocampus and fimbria have no thickness, so `CerebralCortex` (Level2) and `Limbic` (Level3) are the means over the rest of the cortex.

## Output Space
Inference runs on a 1 mm isotropic grid internally. By default, saved parcellation maps and intermediate masks are resampled back to the N4-corrected canonical input geometry (`native`). To keep outputs on the 1 mm grid, or to save both grids, use `--output-space`:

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

1 mm outputs use the `_1mm` suffix (for example, `A_Type1_Level5_1mm.nii.gz`, `A_cropped_mask_1mm.nii.gz`). The `original/` folder is always saved in the input-derived geometry. CSV regional volumes are always computed on the 1 mm grid, regardless of this option.

## Optional Fast Processing Steps
OpenMAP-T1 now allows you to perform only specific processing steps using the following mutually exclusive flags. By specifying these options, OpenMAP-T1 skips unnecessary processing steps, which can significantly reduce overall processing time.

* **Only Face Cropping**: If you only want to perform face cropping and skip the rest of the processing steps, use:

```bash
# uv
uv run python src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER --only-face-cropping
```

```bash
# pip
python3 src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER --only-face-cropping
```

* **Only Skull Stripping**: If you want to perform only skull stripping and skip all other processing steps, use the skull stripping flag. Note that skull stripping requires face cropping as a prerequisite, so face cropping is not considered one of the "other processing" steps that are skipped, use:

```bash
# uv
uv run python src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER --only-skull-stripping
```

```bash
# pip
python3 src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER --only-skull-stripping
```

## ⚡ Using GPU
OpenMAP-T1 selects CUDA automatically when a GPU is available (`Using device: cuda` at startup). GPU execution is much faster than CPU and is recommended whenever possible. Each run uses a single GPU.

To pin a **specific GPU** locally (for example, GPU 1), prepend `CUDA_VISIBLE_DEVICES=N`:

```bash
# uv
CUDA_VISIBLE_DEVICES=1 uv run python src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER
```

```bash
# pip
CUDA_VISIBLE_DEVICES=1 python3 src/parcellation.py -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER
```

If an error occurs for Windows users, please change `python3` to `python`.

## ⏱️ Processing Time
**One scan takes about 32 seconds on an RTX 3090** (including startup and model loading; about 17-20 s of processing per case). When you put several images in the input folder, the models are loaded only once, so each additional case takes about the per-case processing time shown below. `--thickness` adds about 15 minutes per case (CPU).

Measured with default options (`--output-space native`). Times vary with image size, hardware, and other load on the machine.

| Environment | Device | Per-case processing | Total for one case (incl. startup and model loading) |
|---|---|---|---|
| NVIDIA GeForce RTX 3090 (1 GPU), AMP enabled | CUDA | about 17-20 s | about 32 s |
| Apple M3 (16 GB unified memory) | MPS | about 47 s | about 50.5 s |
| CPU only (24 cores) | CPU | about 196 s (3 min 16 s) | about 210 s (3 min 30 s) |

The MPS figures come from one V4 run on a single scan. Processing took 46.8 s including N4 correction. The full command took 50.5 s including startup, model loading and all file writes.

The first case of a run can be slower because of warm-up. On Apple Silicon, running other memory-heavy applications at the same time can slow processing noticeably.

# Folder
What each output map and table contains, with figures, is explained in **[docs/en/outputs.md](docs/en/outputs.md)** ([日本語](docs/ja/outputs.md)).

All input images must be NIfTI files (`.nii` or `.nii.gz`). By default, generated NIfTI outputs are saved as `.nii.gz` (use `--output-ext .nii` to save as `.nii`).

The tree below shows the default layout with `--output-space native` (outputs resampled to the N4-corrected canonical input grid). With `--output-space conform`, the same subfolder names are used, but files remain on the 1 mm grid and include `_1mm` in the filename (for example, `A_Type1_Level5_1mm.nii.gz`). With `--output-space both`, the native layout is written as shown, and 1 mm copies are added under `conform/` (for example, `conform/parcellated/A_Type1_Level5_1mm.nii.gz`).
```
INPUT_FOLDER/
   ├ A.nii or .nii.gz
   ├ B.nii or .nii.gz
   ├ *.nii or .nii.gz

OUTPUT_FOLDER/
   ├── processing_log.txt
   ├── failed_cases.csv             # only when a case fails, is skipped, or is low_volume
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
   │   │   └── A_Thickness_*.csv     # only with --thickness (Type1 Level2-5)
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
   │   ├── qc                       # quick visual check (PNG, one axial slice)
   │   │   ├── A_qc.png             # cropping | skull stripping | parcellation
   │   │   └── A_thickness.png      # only with --thickness
   │   ├── stripped
   │   │   ├── A_stripped_mask.nii.gz
   │   │   └── A_stripped.nii.gz
   │   ├── thickness                # only with --thickness
   │   │   └── A_thickness.nii.gz
   │   └── conform/                 # only with --output-space both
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

OpenMAP-T1 runs three 2.5D U-Nets, each applied to the sagittal, coronal, and axial slices with their probabilities averaged: `cropping` finds the head at 2 mm, `stripping` extracts the intracranial volume, and `parcellation` predicts 139 classes (left and right merged) together with the hemisphere, which are combined into the 280 regions. The external and internal parts of the frontal, central, and parietal sulci are then separated by a geometric rule. Weights of earlier releases (`CNet`, `SSNet`, `PNet`, `HNet`) are not supported by this version.

All runtime console messages (stdout, stderr, and progress logs) are automatically saved to `processing_log.txt` at the root of `OUTPUT_FOLDER`.

If any case fails, is skipped by a short-circuit flag, or yields a clearly abnormal total brain volume (default: &lt; 10,000 mm³ on the 1 mm isotropic grid), it is listed in `failed_cases.csv` at the root of `OUTPUT_FOLDER`. Columns: `case_id`, `input_path`, `status` (`failed`, `skipped`, or `low_volume`), `reason`, and `total_brain_volume_mm3`.

## 🗺️ Level Metadata (JHU-Atlas)
The [`level/`](level/) folder contains lookup tables and hierarchy definitions related to the JHU-atlas-based parcellation (the region definitions introduced with OpenMAP-T1c: internal/external sulcal CSF and subarachnoid cisterns).

- `level/OpenMAP-T1_multilevel_lookup_table_dictionary.csv` includes the official ROI names for **Type1 Level5** and their corresponding multilevel mappings.
- Type1 text dictionaries are named `Type1Level1.txt` to `Type1Level5.txt`.
- Type2 text dictionaries are named `Type2Level1.txt` to `Type2Level5.txt`. Each line is `number<TAB>name`, matching the label values in the parcellated images and the column order of the CSV files.
- Type2 Level5 merges the external and internal sulcal CSF of each frontal, central, and parietal sulcus into one label, and the Level3 mappings merge the left and right subarachnoid cisterns.

# 📎 Supplementary information
![supplementary_level](media/readme/Multilevel.png)
The OpenMAP-T1 parcellates the entire brain into five hierarchical structural levels, with the coarsest level comprising eight structures and the finest level comprising 280 structures.

* For additional visualization and detailed analysis, you can also utilize [3D Slicer](https://www.slicer.org/). 3D Slicer is a free, open-source platform for medical image computing that provides robust tools for segmentation, registration, and 3D visualization, making it an excellent choice for exploring the parcellation maps generated by OpenMAP-T1.

*  For additional visualization and detailed analysis, [ROIEditor](https://www.mristudio.org/installation.html) is also an excellent tool. ROIEditor is a free, open-source application specifically designed for creating and editing regions of interest (ROIs) in medical imaging. Its user-friendly interface facilitates precise segmentation and fine-tuning, making it ideal for isolating and analyzing specific regions on parcellation maps generated by OpenMAP-T1.

## 🗺️ JHU-MNI Eve Atlas Viewer

Browse the OpenMAP-T1 regions on the JHU-MNI Eve T1 template in your web browser. There is nothing to install.

**👉 [https://oishilab.github.io/JHU-MNI-Eve-Atlas-Viewer/](https://oishilab.github.io/JHU-MNI-Eve-Atlas-Viewer/)**

[![JHU-MNI Eve Atlas Viewer showing axial, coronal and sagittal slices, a 3D surface and the region list](media/readme/atlas_viewer.png)](https://oishilab.github.io/JHU-MNI-Eve-Atlas-Viewer/)

- **Views**: axial, coronal and sagittal slices and a 3D surface, with MNI coordinates.
- **Hierarchy**: switch between Type 1 and Type 2, Level 1 to Level 5.
- **Search**: find regions by name, code or label ID.
- **Select**: merge left and right, pick several regions, and isolate them in 3D.
- **Languages**: English (official version), 日本語 and 中文 (translated by GPT).

The labels shown are the OpenMAP-T1 (V4) segmentation of the T1-weighted template of the JHU-MNI single-subject (JHU-MNI-ss, "Eve") atlas. The viewer is for research and education. Its source code is in [OishiLab/JHU-MNI-Eve-Atlas-Viewer](https://github.com/OishiLab/JHU-MNI-Eve-Atlas-Viewer).

# ❓ FAQ

* **Can I combine results from different releases or model updates?**<br>
Use the same code and model weights for every participant and time point. V4 uses training labels refined with SynthSeg around the gray–white matter boundary. Changes to tissue boundaries and intracranial segmentation can affect regional volumes, intracranial volume (ICV) and cortical thickness even for the same scan. If you update the model during a study, reprocess all scans together.

* **How does cortical thickness differ from FreeSurfer's measurement?**<br>
[FreeSurfer](https://doi.org/10.1073/pnas.200033797) reconstructs the white and pial surfaces and averages the nearest distances in both directions at each vertex. OpenMAP-T1 uses ANTs DiReCT to estimate thickness from the displacement between the inner and outer cortical boundaries on a 1 mm voxel grid. The two methods can give different values in millimeters. Use one method consistently across a study.

* **What does the thickness CSV report, and how long does it take?**<br>
With `--thickness`, Type1 Levels 2–5 report the mean of positive thickness values within each region's cortical gray matter. The hippocampus and fimbria are excluded. Allow about 15 additional minutes per scan on the CPU.

* **What are the contributions of OpenMAP-T1?**<br>
On an RTX 3090, OpenMAP-T1 processes a T1-weighted image in about 32 seconds, and on a CPU only in about 3.5 minutes (see [Processing Time](#%EF%B8%8F-processing-time)). Moreover, OpenMAP-T1 is highly robust against variations in imaging environments and brain atrophy.

* **Which atlas is used in OpenMAP-T1?**<br>
OpenMAP-T1 employs the JHU atlas.

* **Can OpenMAP-T1 be used with 2D imaging data?**<br>
Although not included in the paper, our private tests indicate that OpenMAP-T1 can also work with 2D imaging. However, using 2D data might result in some regions being lost.

* **How much GPU memory do I need to run OpenMAP-T1?**<br>
We ran all our experiments on NVIDIA RTX3090 GPUs with 24 GB memory. For inference you will need less, but since inference is implemented by exploiting the fully convolutional nature of CNNs the amount of memory required depends on your image. A typical image should run with less than 4 GB of GPU memory consumption. If you run into out of memory problems please check the following: 1) Make sure the voxel spacing of your data is correct and 2) Ensure your MRI image only contains the head region.

* **Can OpenMAP-T1 use Apple Silicon (MPS) on MacBook?**<br>
Yes. OpenMAP-T1 supports MPS (Metal Performance Shaders) on Apple Silicon Macs (M-series chips). When running on a MacBook with Apple Silicon, it automatically uses MPS for GPU acceleration if available, which is faster than CPU-only execution.

* **What happened to OpenMAP-T1c?**<br>
Earlier releases offered two variants: OpenMAP-T1, focused on the brain parenchyma, and OpenMAP-T1c, trained on labels registered from T2-weighted MRI with more attention to the CSF of the cortical sulci, Sylvian fissures, and subarachnoid cisterns. This version is a single model trained on labels that combine both, and it uses the OpenMAP-T1c region definitions. The JHU atlas has continued to be extended since the [MRICloud](https://mricloud.org/) era; the earlier OpenMAP-T1 followed the conventional definition (V10B), so a few CSF labels of its outputs do not correspond one to one with this version. If you want even more detailed and accurate CSF segmentation (when T2-weighted MRI is available), we recommend using [OpenMAP-T2](https://github.com/OishiLab/OpenMAP-T2).

* **What is the difference between Type 1 and Type 2?**<br>
Type 1 outputs the brain surface structure by separating it into the cortex and the subcortical white matter. Typically, Type 1 is used in most cases. In contrast, Type 2 outputs the cortex and the subcortical white matter as a single ROI. Type 2 may be employed when it is desirable to minimize the number of ROIs in data analysis or when quantifying parameters such as regional cerebral blood flow using low-resolution PET images.

* **What units are the regional volumes in the CSV outputs, and why are they whole numbers?**<br>
Volumes are in cubic millimeters (mm³). They are reported as integers with no fractional part because they are computed as voxel counts per region on the preprocessed image that has been conformed to 1 × 1 × 1 mm isotropic spacing, so each voxel represents exactly 1 mm³. By default, saved NIfTI parcellation maps are resampled back to the N4-corrected canonical input geometry (`--output-space native`). Use `--output-space conform` or `both` if you also want NIfTI files on the same 1 mm grid as the CSV volumes (filenames include `_1mm`).

* **What does `{basename}_Summary.csv` contain?**<br>
Each scan produces `csv/A_Summary.csv` with four volumes in mm³ on the 1 mm grid. `ICV_mm3` sums all 280 regions. `Sulci_mm3` combines both Type1 Level 2 sulcal groups, including the Sylvian fissures. `Ventricles_mm3` includes the entire `Ventricle` group, including the choroid plexus labels. `BrainParenchyma_mm3` is ICV minus sulci, ventricles and subarachnoid cisterns.

* **What is `{basename}_SylvianRatio.csv` (e.g., `A_SylvianRatio.csv`)?**<br>
This file reports the ratio of the bilateral Sylvian fissure volume to the total sulcal CSF volume of the frontal, central, and parietal sulci: `(Sylvian Fissure L+R) / (Frontal Sulcus LR + Central Sulcus LR + Parietal Sulcus LR)`. It is intended as a quantitative index for evaluating conditions such as Disproportionately Enlarged Subarachnoid Space Hydrocephalus (DESH) in idiopathic normal pressure hydrocephalus (iNPH).

* **What is recorded in `failed_cases.csv`?**<br>
At the end of a batch run, OpenMAP-T1 writes `failed_cases.csv` under `OUTPUT_FOLDER` when at least one case failed, was skipped by `--only-face-cropping` / `--only-skull-stripping`, or produced an abnormally small total labeled brain volume (&lt; 10,000 mm³ by default).

* **Will you provide the training code as well?**<br>
No. The training code is tightly wound around the data which we cannot make public.

# 📝 Citation
If you use OpenMAP-T1, please cite the published journal article (Human Brain Mapping, 2024), not the medRxiv preprint. Please obtain the citation from **[PubMed](https://pubmed.ncbi.nlm.nih.gov/39523990/)** so that it matches the journal version. PubMed's **Cite** button provides the citation in standard styles such as APA, MLA, AMA, and NLM, so please use the one your journal or institution requires. A BibTeX entry is also provided below.

**BibTeX:**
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

## Citing the cortical thickness method

If you use `--thickness`, please cite the original DiReCT paper in addition to the OpenMAP-T1 paper.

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

# 📚 Related Research
The following studies have utilized OpenMAP-T1 for advanced segmentation and analysis in T1-weighted MRI. 
* **[Data-driven schizophrenia subtyping via brain atrophy trajectories and functional connectivity](https://www.nature.com/articles/s41398-026-03968-w)**  
   *Authors:* Daisuke Yoshimaru, Kazuya Ouchi, Shuhei Shibukawa, Masakazu Ozawa, Motoki Hirabayashi, Ami Yuzawa, Tomokazu Tsurugizawa, Kenichi Oishi, Hirotaka James Okano;  
   *Journal:* Translational Psychiatry
* **[Change points for dynamic biomarkers in the Alzheimer's disease pathological cascade: A 30-year cohort study](https://alz-journals.onlinelibrary.wiley.com/doi/full/10.1002/alz.70544)**  
   *Authors:* Yuto Uchida, Kei Nishimaki, Anja Soldan, Corinne Pettigrew, Sara Grace Ho, Abhay Moghekar, Mei-Cheng Wang, Michael I. Miller, Marilyn Albert, Kenichi Oishi;
   *Journal:* Alzheimer's & dementia
* **[Acceleration of Brain Atrophy and Progression From Normal Cognition to Mild Cognitive Impairment](https://jamanetwork.com/journals/jamanetworkopen/fullarticle/2825474)**  
   *Authors:* Yuto Uchida, MD, PhD; Kei Nishimaki; Anja Soldan, PhD; Abhay Moghekar, MBBS; Marilyn Albert, PhD; Kenichi Oishi, MD, PhD;  
   *Journal:* JAMA Network Open
* **[A Neural Network Approach to Identify Left–Right Orientation of Anatomical Brain MRI](https://pmc.ncbi.nlm.nih.gov/articles/PMC11808181/)**  
   *Authors:* Kei Nishimaki; Hitoshi Iyatomi, PhD; Kenichi Oishi, MD, PhD;  
   *Journal:* Brain and Behavior
* **[Preserved Limbic White Matter Predicts Favorable 2-Year Outcomes in Neonatal Hypoxic-Ischemic Encephalopathy](https://doi.org/10.1002/cns3.70047)**  
   *Authors:* Xingyu Chen, Shuhei Tomoshige, Ria Wright, Vera J Burton, Gwendolyn Gerner, Nathanael Kuo, Jill S Chotiyanonta, Raul Chavez-Valdez, Ernest M Graham, Frances J Northington, Kenichi Oishi;  
   *Journal:* Annals of the Child Neurology Society
* **[Utilizing routinely acquired clinical neuroimaging and electronic health record data to advance precision medicine in dementia care](https://doi.org/10.1080/09540261.2026.2714142)**  
   *Authors:* Kenichi Oishi, Roy Adams, Milap A Nowrangi, Peter P Zandi, Constantine G Lyketsos;  
   *Journal:* International Review of Psychiatry
