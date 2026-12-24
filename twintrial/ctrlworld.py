"""Load the public Ctrl-World Dynamics class and checkpoint from a user checkout."""
import ast
from functools import lru_cache
import hashlib
import os
from pathlib import Path

import einops
import numpy as np
import torch


@lru_cache(maxsize=1)
def load_model():
    # Robert-gyj/Ctrl-World at 99fb20683fd79dfa6d0c6feb9d49c6c55eecd50d
    root = os.getenv("CTRL_WORLD_ROOT")
    if not root:
        raise RuntimeError("Set CTRL_WORLD_ROOT to the Ctrl-World checkout containing models/action_adapter")
    directory = Path(root) / "models" / "action_adapter"
    source = (directory / "train2.py").read_bytes()
    weights = directory / "model2_15_9.pth"
    if hashlib.sha256(source).hexdigest() != "44e5c91d8339512c1a121b72159e77a4aa469dbb134d3f0b373a7447af8a88e2":
        raise ValueError("Unexpected Dynamics source")
    if hashlib.sha256(weights.read_bytes()).hexdigest() != "b1a232a9c0539127ca23e202fd4fbc5c4756d385c890dd4af792ade51dc72f77":
        raise ValueError("Unexpected Dynamics weights")
    definition, = [node for node in ast.parse(source).body
                   if isinstance(node, ast.ClassDef) and node.name == "Dynamics"]
    namespace = dict(torch=torch, nn=torch.nn, np=np, einops=einops)
    exec(compile(ast.Module(body=[definition], type_ignores=[]), "train2.py", "exec"), namespace)
    model = namespace["Dynamics"](action_dim=7, action_num=15, hidden_size=512)
    model.device = "cpu"
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval()


@torch.inference_mode()
def predict(state, commands):
    padded = np.concatenate((commands, np.repeat(commands[-1:], 5, axis=0)))
    joints = load_model()(state[None,:7], padded[:,:7], None, training=False)
    return np.concatenate((joints[:10], commands[:,7:]), axis=1).astype(np.float32)
