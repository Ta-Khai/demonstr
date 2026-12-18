"""Inference-only registry replacing training DataLoader imports in ZIP models.py."""
GAF_FUSION_INPUT_TYPES = {"gasf_gadf_stack", "gasf_gadf_wsum", "gasf_gadf_dual"}


class Labels(dict):
    def __missing__(self, k):
        if k == "raw1d": return "Raw 1D"
        if is_composite_input_type(k):
            return k.upper()
        raise KeyError(k)


INPUT_TYPE_LABELS = Labels({k: k for k in ["gasf", "gadf", "cwt", *GAF_FUSION_INPUT_TYPES]})



def is_composite_input_type(k):
    t = k.split("_")
    return len(t) > 1 and len(set(t)) == len(t) and set(t) <= {"gasf", "gadf", "fusion", "cwt"}


def composite_channels(k):
    if not is_composite_input_type(k):
        raise ValueError("Invalid composite input type")
    return len(k.split("_"))
