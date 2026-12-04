import math

import torch


def load_model(path, device):
    return torch.jit.load(path, map_location=device).eval()


@torch.inference_mode()
def predict_diagnosis(model, mri):
    output = model(mri)
    if output.shape != (1, 4) or not torch.isfinite(output).all():
        raise ValueError("Expected one row of four diagnostic probabilities")
    if not ((output >= 0) & (output <= 1)).all():
        raise ValueError("Diagnostic probabilities must be between 0 and 1")
    if not math.isclose(output[0, 1:].sum().item(), 1, abs_tol=1e-4):
        raise ValueError("WHO grade probabilities must sum to 1")
    labels = ("idh_mutation", "who_grade_2", "who_grade_3", "who_grade_4")
    return dict(zip(labels, output[0].tolist()))


@torch.inference_mode()
def predict_os(model, mri, age, sex):
    if not math.isfinite(age) or age < 0:
        raise ValueError("Age must be finite and non-negative")
    clinical = mri.new_tensor([[age, float(sex == "male")]])
    output = model(mri, clinical)
    if output.shape not in ((1,), (1, 1)) or not torch.isfinite(output).all():
        raise ValueError("Expected a single finite OS risk score")
    return {"risk": output.item()}
