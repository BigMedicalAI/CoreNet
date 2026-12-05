# CoRE-Net inference

CoRE-Net provides single-patient inference for IDH mutation and WHO grade prediction, and for overall survival (OS) risk scoring.

## Environment

The command-line interface was tested with Python 3.13, PyTorch 2.8.0 (CPU), NumPy 2.2.6, and NiBabel 5.3.2.

```bash
python -m pip install torch==2.8.0 numpy==2.2.6 nibabel==5.3.2
```

The default device is CPU. To use a GPU, install a CUDA-enabled PyTorch build and pass `--device cuda`.

## Model weights

Request the diagnosis and OS weights from the corresponding authors. Access requires a signed data use agreement. Download the approved TorchScript `.pt` model for the selected task and pass its local filename to `--model`. The repository licence covers the source code. Model access and use are governed by the agreement.

## MRI preparation

For one patient, prepare four co-registered 3D NIfTI volumes on the same grid. Reorient to RAS, resample to 1 mm isotropic spacing, and centre-crop or zero-pad to 196 × 196 × 196 voxels. For each sequence, z-score the nonzero voxels independently and keep the background at zero. The resulting input is four `196³` volumes in this order.

| Channel | MRI sequence | Argument |
|---|---|---|
| 1 | T2WI | `--t2` |
| 2 | T1WI | `--t1` |
| 3 | CE-T1WI | `--t1ce` |
| 4 | FLAIR | `--flair` |

## Inference and outputs

```bash
python test.py diagnosis --model diagnosis.pt --t2 T2.nii.gz --t1 T1.nii.gz --t1ce T1ce.nii.gz --flair FLAIR.nii.gz
python test.py os --model os.pt --t2 T2.nii.gz --t1 T1.nii.gz --t1ce T1ce.nii.gz --flair FLAIR.nii.gz --age AGE --sex SEX
```

- **Diagnosis.** The JSON output contains `idh_mutation`, `who_grade_2`, `who_grade_3`, and `who_grade_4`. These are probabilities. The three grade probabilities sum to one.
- **Overall survival.** Supply age in years and sex as `female` or `male`. The JSON output `risk` is a relative log-risk score. A higher value indicates greater predicted mortality hazard.
