import argparse
import glob
import os
import sys
import time
from functools import partial

import numpy as np
import torch
from tqdm import tqdm as std_tqdm

# tqdm wrapper with dynamic terminal width
tqdm = partial(std_tqdm, dynamic_ncols=True)

# Project-local utilities
from utils.models.load_model import load_model
from utils.output.make_csv import make_csv
from utils.output.make_level import create_parcellated_images
from utils.output.output_space import (
    OUTPUT_SPACE_CHOICES,
    NativeMap,
    Saver,
    make_image,
    save_mask_and_masked,
    save_volume,
)
from utils.output.processing_log import ProcessingLog, capture_console_output
from utils.output.qc import QCWriter
from utils.pipeline.cropping import cropping
from utils.pipeline.infer import Runner
from utils.pipeline.parcellate import parcellation
from utils.pipeline.preprocessing import load_canonical, preprocessing
from utils.pipeline.stripping import stripping


def create_parser():
    """
    Build and return the CLI argument parser.

    Returns:
        argparse.Namespace: Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(description="Run OpenMAP-T1 on T1-weighted brain MRI.")
    parser.add_argument(
        "-i",
        required=True,
        help="Input NIfTI file (.nii or .nii.gz) or a folder containing NIfTI files (searched recursively).",
    )
    parser.add_argument(
        "-o",
        required=True,
        help=("Output folder where results will be written. " "The folder is created automatically if it does not exist."),
    )
    parser.add_argument(
        "-m",
        required=True,
        help="Folder containing the pretrained models (cropping.pth, stripping.pth, parcellation.pth).",
    )
    parser.add_argument(
        "--output-ext",
        default=".nii.gz",
        choices=[".nii.gz", ".nii"],
        help="Output NIfTI extension for saved images (default: .nii.gz).",
    )
    parser.add_argument(
        "--output-space",
        default="native",
        choices=list(OUTPUT_SPACE_CHOICES),
        help=(
            "Geometry for saved NIfTI outputs. "
            "'native': the N4-corrected canonical input grid (default). "
            "'conform': the 1 mm isotropic 256³ processing grid. "
            "'both': write both versions (1 mm outputs under conform/)."
        ),
    )
    parser.add_argument(
        "--thickness",
        action="store_true",
        help="Also measure the cortical thickness with ANTsPy (DiReCT / KellyKapowski). Requires antspyx; adds about 15 minutes per case on the CPU.",
    )
    parser.add_argument(
        "--no-n4",
        action="store_true",
        help="Skip the N4 bias field correction (for images that are already bias-corrected).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Slices per forward pass (default: 16).",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable CUDA automatic mixed precision.",
    )

    # Mutually exclusive short-circuit modes: run only a subset of the full pipeline.
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--only-face-cropping",
        action="store_true",
        help=("Run only the face-cropping step and exit early. " "All subsequent steps are skipped."),
    )
    group.add_argument(
        "--only-skull-stripping",
        action="store_true",
        help=("Run up to and including skull stripping and exit early. " "Parcellation and later steps are skipped."),
    )

    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if args.thickness:
        try:
            import ants  # noqa: F401
        except ImportError:
            parser.error("--thickness needs ANTsPy: pip install antspyx")
    print("Parsed arguments:", args)
    return args


def find_inputs(path: str) -> list[str]:
    if os.path.isfile(path):
        if not (path.endswith(".nii") or path.endswith(".nii.gz")):
            print(f"Error: Input file {path} is not a NIfTI file (.nii or .nii.gz).")
            sys.exit(1)
        print(f"Input file {path} exists.")
        return [path]
    if os.path.isdir(path):
        print(f"Input directory {path} exists.")
        found = sorted(
            sorted(glob.glob(os.path.join(path, "**/*.nii"), recursive=True))
            + sorted(glob.glob(os.path.join(path, "**/*.nii.gz"), recursive=True))
        )
        print(f"Found {len(found)} NIfTI files in {path}")
        return found
    print(f"Error: Input path {path} does not exist.")
    sys.exit(1)


def case_name(path: str) -> str:
    basename = os.path.basename(path)
    for ext in (".nii.gz", ".nii"):
        if basename.endswith(ext):
            return basename[: -len(ext)]
    return basename


def main():
    """
    Execute the OpenMAP-T1 pipeline.

    Processing outline per input NIfTI:
      1) Read the image in canonical (RAS+) orientation; N4 bias correction; conform to 256³ at 1 mm.
      2) Cropping: the box around the head (2 mm model) and its centre.
      3) Skull stripping: the intracranial volume (ICV).
      4) Parcellation: 280 regions inside the ICV (139 merged classes + hemisphere, combined;
         sulci split into external / internal parts).
      5) Volume CSVs for every level; label images for every level.
      6) Optional cortical thickness (ANTsPy DiReCT) and its regional CSVs.
    """
    with capture_console_output() as console_log:
        # Citation block printed at runtime for proper attribution.
        print(
            "\n#######################################################################\n"
            "Please cite the following paper when using OpenMAP-T1:\n"
            "Kei Nishimaki, Kengo Onda, Kumpei Ikuta, Jill Chotiyanonta, Yuto Uchida, Susumu Mori, "
            "Hitoshi Iyatomi, Kenichi Oishi, Alzheimer's Disease Neuroimaging Initiative, and "
            "Australian Imaging Biomarkers and Lifestyle Flagship Study of Ageing (2024).\n"
            "OpenMAP-T1: A Rapid Deep-Learning Approach to Parcellate 280 Anatomical Regions to Cover the Whole Brain.\n"
            "paper: https://onlinelibrary.wiley.com/doi/full/10.1002/hbm.70063.\n"
            "Published in Human Brain Mapping.\n"
            "#######################################################################\n"
        )

        opt = create_parser()
        console_log.bind_output_folder(opt.o)

        # Device selection order: CUDA → Apple MPS → CPU.
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
        use_amp = (not opt.no_amp) and device.type == "cuda"
        if device.type == "cuda":
            # Benchmarking takes several seconds on the first case and saves almost nothing on the next ones.
            torch.backends.cudnn.benchmark = False
        print(f"Using device: {device} (amp={use_amp})")

        try:
            print("Loading models:")
            models = load_model(opt.m, device)
            runners = {task: Runner(model, device, batch_size=opt.batch_size, amp=use_amp) for task, model in models.items()}
            print("Load complete !!")
        except Exception as e:
            print(f"Error during model loading: {e}")
            sys.exit(1)

        pathes = find_inputs(opt.i)
        processing_log = ProcessingLog()
        os.makedirs(opt.o, exist_ok=True)
        saver = Saver()
        ext, space = opt.output_ext, opt.output_space

        # The files of a case are written in the background while the next case is preprocessed;
        # `pending` is the case whose files may still be being written.
        pending = None

        def finish_writing():
            nonlocal pending
            if pending is None:
                return
            try:
                saver.wait()
            except Exception as e:
                print(f"Error writing the outputs of {pending[0]}: {e}")
                processing_log.add_failed(pending[0], pending[1], f"writing outputs: {e}")
            pending = None

        for path in tqdm(pathes):
            basename = case_name(path)
            try:
                t0 = time.time()
                output_dir = os.path.join(opt.o, basename)
                os.makedirs(output_dir, exist_ok=True)

                # 1) canonical copy, N4, conform
                original = load_canonical(path)
                odata, data, x = preprocessing(original, device, n4=not opt.no_n4)
                finish_writing()
                saver.save(make_image(original.get_fdata(dtype="float32"), original.affine), os.path.join(output_dir, "original", f"{basename}{ext}"))
                if not opt.no_n4:
                    saver.save(make_image(odata.get_fdata(dtype="float32"), odata.affine), os.path.join(output_dir, "original", f"{basename}_N4{ext}"))
                nmap = NativeMap(odata, data) if space in ("native", "both") else None
                t1 = time.time()

                # 2) cropping
                centre, box = cropping(x, runners["cropping"])
                save_mask_and_masked(saver, nmap, output_dir, basename, "cropped", box, odata, data, ext, space)
                qc = QCWriter(saver, output_dir, basename, np.asarray(data.dataobj), centre)
                qc.cropping(box)
                if opt.only_face_cropping:
                    processing_log.add_skipped(path, basename, "Pipeline stopped early (--only-face-cropping).")
                    qc.finish()
                    pending = (path, basename)
                    continue

                # 3) skull stripping
                icv = stripping(x, centre, box, runners["stripping"])
                if not icv.any():
                    raise RuntimeError("no intracranial voxel found")
                save_mask_and_masked(saver, nmap, output_dir, basename, "stripped", icv, odata, data, ext, space)
                qc.stripping(icv)
                if opt.only_skull_stripping:
                    processing_log.add_skipped(path, basename, "Pipeline stopped early (--only-skull-stripping).")
                    qc.finish()
                    pending = (path, basename)
                    continue

                # 4) parcellation
                labels = parcellation(x, icv, runners["parcellation"])
                t2 = time.time()

                # 5) volumes and label images
                processing_log.check_low_volume(path, basename, labels)
                make_csv(labels, output_dir, basename)
                create_parcellated_images(saver, nmap, labels, output_dir, basename, data, ext, space)
                qc.parcellated(labels)

                # 6) cortical thickness
                if opt.thickness:
                    from utils.output.thickness import cortical_thickness, make_thickness_csv

                    t3 = time.time()
                    thickness = cortical_thickness(labels)
                    save_volume(saver, nmap, output_dir, "thickness", basename, "thickness", thickness, data, ext, space, "float32")
                    make_thickness_csv(labels, thickness, output_dir, basename)
                    qc.thickness(thickness)
                    print(f"{basename}: cortical thickness {time.time() - t3:.1f} s")

                pending = (path, basename)
                print(
                    f"{basename}: ICV {icv.sum() / 1000:.0f} mL (preprocess {t1 - t0:.1f} s, networks {t2 - t1:.1f} s, "
                    f"total {time.time() - t0:.1f} s)"
                )

            except Exception as e:
                # Robust per-file error isolation: proceed to the next case on failure.
                finish_writing()
                try:
                    saver.wait()  # files of this (failed) case
                except Exception:
                    pass
                print(f"Error processing {path}: {e}")
                processing_log.add_failed(path, basename, str(e))
                continue

        finish_writing()
        saver.close()
        processing_log.save(opt.o)
    return


if __name__ == "__main__":
    main()
