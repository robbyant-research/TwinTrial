"""Image geometry and measured UAR inputs for single-camera H12 replay."""
import numpy as np
import torch
from torchvision.transforms.functional import resize


def prepare_initial(frame, embodiment):
    """Convert a native RGB camera frame to the model's training geometry."""
    if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
        raise ValueError("Expected native uint8 HWC RGB")
    pixels = torch.from_numpy(frame.copy()).permute(2, 0, 1).float() / 255
    if embodiment == "gr1":
        pixels = resize(pixels, [480, 640], antialias=True)
    elif pixels.shape[-2:] != (480, 640):
        raise ValueError("Expected a 480x640 AgiBot camera frame")
    return resize(pixels, [384, 512], antialias=True).permute(1, 2, 0).numpy()


def evaluation_frames(prediction, native_hw):
    """Restore native aspect, then apply the evaluation center crop and resize."""
    pixels = torch.from_numpy(prediction.copy()).permute(0, 3, 1, 2).float()
    pixels = resize(pixels, list(native_hw), antialias=True) / 255
    h, w = native_hw
    ch, cw = (h, int(h * 4 / 3)) if w / h > 4 / 3 else (int(w / (4 / 3)), w)
    y, x = (h - ch) // 2, (w - cw) // 2
    cropped = pixels[:, :, y:y+ch, x:x+cw]
    return (resize(cropped, [480, 640], antialias=True) * 255).clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()


def read_case(data, embodiment):
    initial = data["initial"] if "initial" in data else prepare_initial(data["native_rgb"], embodiment)
    conditions = data["conditions"]
    if initial.shape != (384, 512, 3) or conditions.shape != (4, 49, 256):
        raise ValueError("Expected one 384x512 RGB view and four 49x256 UAR tables")
    if conditions.dtype != np.float32 or not np.isfinite(conditions).all():
        raise ValueError("Expected finite fp32 UAR values")
    if embodiment == "agibot":
        if not all(np.array_equal(conditions[0], table) for table in conditions[1:]):
            raise ValueError("AgiBot uses a common first-camera reference for all windows")
        timestamps = data["timestamp_offsets_s"]
    else:
        timestamps = data["raw_indices"] / 20
    if timestamps.shape != (49,) or not np.isfinite(timestamps).all() or not np.all(np.diff(timestamps) > 0):
        raise ValueError("Expected 49 increasing observation timestamps")
    return initial[None], conditions, timestamps
