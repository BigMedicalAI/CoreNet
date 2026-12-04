import argparse
import json

import nibabel as nib
import numpy as np
import torch

from network import load_model, predict_diagnosis, predict_os


def read_mri(args):
    images = [nib.load(path) for path in (args.t2, args.t1, args.t1ce, args.flair)]
    volumes = [image.get_fdata(dtype=np.float32) for image in images]
    if any(v.shape != (196, 196, 196) or not np.isfinite(v).all() for v in volumes):
        raise ValueError("Expected four finite MRI volumes with shape 196 x 196 x 196")
    if any(not np.allclose(image.affine, images[0].affine, rtol=0, atol=1e-3) for image in images):
        raise ValueError("MRI volumes must be aligned to the same grid")

    return torch.from_numpy(np.stack(volumes)[None]).to(args.device)


def main():
    parser = argparse.ArgumentParser()
    shared = argparse.ArgumentParser(add_help=False)
    for option in ("model", "t2", "t1", "t1ce", "flair"):
        shared.add_argument(f"--{option}", required=True)
    shared.add_argument("--device", default="cpu")
    commands = parser.add_subparsers(dest="task", required=True)
    commands.add_parser("diagnosis", parents=[shared])
    os_parser = commands.add_parser("os", parents=[shared])
    os_parser.add_argument("--age", type=float, required=True)
    os_parser.add_argument("--sex", choices=("female", "male"), required=True)
    args = parser.parse_args()
    try:
        mri = read_mri(args)
        model = load_model(args.model, args.device)
        if args.task == "diagnosis":
            result = predict_diagnosis(model, mri)
        else:
            result = predict_os(model, mri, args.age, args.sex)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
