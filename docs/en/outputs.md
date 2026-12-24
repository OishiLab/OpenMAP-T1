# OpenMAP-T1 outputs

**Languages**: English | [日本語](../ja/outputs.md) | [中文](../zh/outputs.md)

This page shows what OpenMAP-T1 writes for each input image and what every map looks like. The file layout is described in the [main README](../../README.md#folder).

![Pipeline](../../media/outputs/pipeline.png)

*From left to right: the input after N4 bias correction on the 1 mm processing grid, the cropping box (yellow), the intracranial volume (blue), the 280-region parcellation (Type1 Level5), and the cortical thickness (`--thickness`). Rows are sagittal, coronal and axial slices.*

## How the maps are made

OpenMAP-T1 runs three 2.5D U-Nets. Each one predicts every sagittal, coronal and axial slice from five neighbouring slices, and the class probabilities of the three planes are averaged.

| Step | Model | Output |
|---|---|---|
| Preprocessing | — | The image is reoriented to RAS, corrected for intensity inhomogeneity (N4), and resampled to a 256³ grid of 1 mm voxels. All maps are computed on this grid. |
| 1. Cropping | `cropping.pth` (2 mm) | A box around the brain, wherever the head is in the field of view. Its centre is used to centre the next step. |
| 2. Skull stripping | `stripping.pth` | The intracranial volume (ICV): brain, CSF and ventricles inside the skull. The input may be a whole head, defaced, or already skull-stripped. |
| 3. Parcellation | `parcellation.pth` | 139 regions with left and right merged, and the hemisphere (left / right). They are combined into the 280 regions inside the ICV. The frontal, central and parietal sulci are then divided into external and internal parts by a geometric rule (a wedge of ±30° around the vertical through the brain centre, in the frame of the mid-sagittal plane). |
| Cortical thickness (optional) | ANTsPy | DiReCT (`ants.kelly_kapowski`) on the cortex of the parcellation. |

## Masks: `cropped/` and `stripped/`

| File | Content |
|---|---|
| `cropped/A_cropped_mask.nii.gz` | The cropping box (1 inside). It is coarse (2 mm) and generous on purpose: it only has to contain the brain. |
| `cropped/A_cropped.nii.gz` | The N4-corrected image inside the box. |
| `stripped/A_stripped_mask.nii.gz` | The intracranial volume (1 inside). |
| `stripped/A_stripped.nii.gz` | The N4-corrected image inside the ICV (skull-stripped image). |

The ICV is the union of all 280 regions: every voxel of the mask has a label in `parcellated/`, and the total of `csv/A_Type1_Level1.csv` is the ICV volume.

Each scan produces `csv/A_Summary.csv` with four volumes in mm³ on the 1 mm grid. `ICV_mm3` sums all 280 regions. `Sulci_mm3` combines both Type1 Level 2 sulcal groups, including the Sylvian fissures. `Ventricles_mm3` includes the entire `Ventricle` group, including the choroid plexus labels. `BrainParenchyma_mm3` is ICV minus sulci, ventricles and subarachnoid cisterns.

## Parcellation maps: `parcellated/`

Each file is a label image: the voxel value is the region number, and `level/Type1LevelN.txt` / `level/Type2LevelN.txt` give the name of every number (also the column order of the CSV files). The finest level, `Type1_Level5`, has 280 regions; the other levels merge them.

![Levels](../../media/outputs/levels.png)

*Type1 (top two rows) and Type2 (bottom two rows), Level1 to Level5, on a coronal and an axial slice. Colours are per region (left and right in the same colour).*

* **Type1** separates the cortex from the subcortical white matter (for example `SFG_L` cortex and `SFG_L` white matter are different regions).
* **Type2** merges the cortex with its underlying white matter into one region (for example `SF_L`), which is useful with few ROIs or low-resolution images such as PET.
* **Level1** has 8 regions (left / right telencephalon, diencephalon, mesencephalon, metencephalon, myelencephalon, CSF); **Level5** has the full detail.
* CSF has its own regions: the lateral, third and fourth ventricles, the sulci (frontal, central and parietal sulci split into external and internal parts, the Sylvian fissure, cingulate, occipital and temporal sulci), and the subarachnoid cisterns. `csv/A_SylvianRatio.csv` reports (Sylvian fissure L+R) / (frontal + central + parietal sulci L+R).

## Volumes: `csv/`

`csv/A_<level>.csv` has one column per region and its volume in mm³. Volumes are counted on the 1 mm processing grid (1 voxel = 1 mm³), so they do not depend on the voxel size of the input.

## Cortical thickness: `thickness/` (with `--thickness`)

![Thickness](../../media/outputs/thickness.png)

*Left: the thickness map on axial slices from the level of the ventricles to the vertex. Right: the mean thickness of each lobe (`csv/A_Thickness_Type1_Level3.csv`).*

The parcellation is turned into the three tissue classes DiReCT expects:

| Class | Regions |
|---|---|
| grey matter | the cerebral cortex (Type1_Level2 `CerebralCortex`), without the hippocampus and the fimbria |
| white matter (inner side) | every other brain region: cerebral white matter, deep grey matter, hippocampus, fimbria, brainstem, cerebellum |
| CSF (outer side) | sulci, Sylvian fissure, subarachnoid cisterns, ventricles |

DiReCT is run on the 1 mm grid with the parameters of `antsCorticalThickness.sh` (45 iterations, gradient step 0.025, smoothing 1.5, thickness prior 10 mm). It takes about 15 minutes per case on the CPU (measured with about 10 cores).

| File | Content |
|---|---|
| `thickness/A_thickness.nii.gz` | Thickness in mm at every cortical voxel (0 elsewhere). |
| `csv/A_Thickness_Type1_Level5.csv` … `csv/A_Thickness_Type1_Level2.csv` | Mean thickness (mm) of every cortical region: the mean over its voxels (for example `CerebralCortex_L` in Type1 Level2 is the mean over the left cortex). |

Thickness tables exist only for the levels that have cortical regions, Type1 Level2 (cerebral cortex) to Level5. Type1 Level1 (telencephalon) and every Type2 level merge the cortex with the white matter and other tissue, so they have no cortical thickness. The hippocampus and fimbria have no thickness: `CerebralCortex` (Level2) and `Limbic` (Level3), which contain them, are the means over the rest of the cortex.

## Quality control: `qc/`

PNG images for a quick visual check of many cases. They show the same axial slice of the 1 mm processing grid (through the centre found by the cropping step) on the N4-corrected image, in neurological convention (anterior up, the right hemisphere on the right).

| File | Content |
|---|---|
| `qc/A_qc.png` | three panels side by side: cropping box (yellow outline), intracranial volume (blue), the 280 regions (Type1 Level5). Written when the parcellation is done (with `--only-face-cropping` / `--only-skull-stripping`, the panels up to that step). |
| `qc/A_thickness.png` | cortical thickness, 0-5 mm (with `--thickness`) |

They are written in the background and add only a fraction of a second per case.

## Different scanners and datasets

![Datasets](../../media/outputs/datasets.png)

*The same pipeline on images from different public datasets and scanners.*
