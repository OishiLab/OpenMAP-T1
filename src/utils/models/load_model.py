"""Load the three pretrained models of OpenMAP-T1: cropping, stripping and parcellation.

`-m` is a folder with one weight file per model, in either layout:

  MODEL_DIR/cropping.pth, MODEL_DIR/stripping.pth, MODEL_DIR/parcellation.pth
  MODEL_DIR/<task>/models/model.pth     (a training run; latest.pth is used while it runs)

Each file holds {"task", "config", "state_dict"}: the network is built from "config".
"""

from __future__ import annotations

from pathlib import Path

import torch

from utils.models.network import UNet25D, build_model

TASKS = ("cropping", "stripping", "parcellation")
EXPECTED_HEADS = {
    "cropping": {"crop": 2},
    "stripping": {"icv": 2},
    "parcellation": {"parc": 139, "hemi": 3},
}


def find_weights(model_dir: Path, task: str) -> Path:
    candidates = [
        model_dir / f"{task}.pth",
        model_dir / task / "models" / "model.pth",
        model_dir / task / "models" / "latest.pth",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"No weights for {task} in {model_dir} (looked for {', '.join(str(c) for c in candidates)}).")


def load_one(path: Path, task: str, device: torch.device) -> tuple[UNet25D, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "config" not in ckpt or "state_dict" not in ckpt:
        raise ValueError(
            f"{path} is not an OpenMAP-T1 weight file of this version (expected the keys 'config' and "
            "'state_dict'). Weights of OpenMAP-T1 V1-V3 and OpenMAP-T1c are not supported."
        )
    heads = dict(ckpt["config"]["heads"])
    if heads != EXPECTED_HEADS[task]:
        raise ValueError(f"{path}: heads {heads} do not match the {task} model {EXPECTED_HEADS[task]}.")
    model = build_model(ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device).eval().to(memory_format=torch.channels_last)
    return model, ckpt


def load_model(model_dir: str | Path, device: torch.device) -> dict[str, UNet25D]:
    """-> {"cropping": model, "stripping": model, "parcellation": model}"""
    model_dir = Path(model_dir).expanduser().resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model folder does not exist: {model_dir}")
    models = {}
    for task in TASKS:
        path = find_weights(model_dir, task)
        models[task], ckpt = load_one(path, task, device)
        it = ckpt.get("iter")
        print(f"  {task:<13}: {path}" + (f" (iteration {it})" if it is not None else ""))
    return models
