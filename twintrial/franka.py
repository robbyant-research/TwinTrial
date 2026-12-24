import numpy as np
from scipy.spatial.transform import Rotation


def joint_to_ee_pose(joint_states):
    """Batched exact first-eight-DH FK used in Ctrl-World models/utils.py.

    The upstream function defines ten transforms but only multiplies eight;
    deliberately do not append the hand rotation or tool offset. Euler xyz is
    the extrinsic convention used by scipy Rotation.as_euler('xyz').
    """
    states = np.asarray(joint_states, dtype=np.float64)
    if states.ndim < 1 or states.shape[-1] != 8 or not np.isfinite(states).all():
        raise ValueError('Expected finite joint7 + gripper states')
    flat = states.reshape(-1, 8)
    transform = np.broadcast_to(np.eye(4), (len(flat), 4, 4)).copy()
    dh = ((0, .333, 0), (0, 0, -np.pi/2), (0, .316, np.pi/2),
          (.0825, 0, np.pi/2), (-.0825, .384, -np.pi/2),
          (0, 0, np.pi/2), (.088, 0, np.pi/2), (0, .107, 0))
    for i, (a, d, alpha) in enumerate(dh):
        q = flat[:, i] if i < 7 else np.zeros(len(flat))
        cq, sq, ca, sa = np.cos(q), np.sin(q), np.cos(alpha), np.sin(alpha)
        step = np.zeros_like(transform)
        step[:, 0, 0], step[:, 0, 1], step[:, 0, 3] = cq, -sq, a
        step[:, 1, 0], step[:, 1, 1], step[:, 1, 2], step[:, 1, 3] = sq*ca, cq*ca, -sa, -sa*d
        step[:, 2, 0], step[:, 2, 1], step[:, 2, 2], step[:, 2, 3] = sq*sa, cq*sa, ca, ca*d
        step[:, 3, 3] = 1
        transform = transform @ step
    rotation = transform[:, :3, :3]
    cy = np.hypot(rotation[:, 0, 0], rotation[:, 1, 0])
    angles = np.stack((np.arctan2(rotation[:, 2, 1], rotation[:, 2, 2]),
                       np.arctan2(-rotation[:, 2, 0], cy),
                       np.arctan2(rotation[:, 1, 0], rotation[:, 0, 0])), axis=-1)
    # Match scipy's deterministic third-angle-zero convention at gimbal lock.
    locked = cy <= 1e-7
    angles[locked, 0] = np.arctan2(-rotation[locked, 1, 2], rotation[locked, 1, 1])
    angles[locked, 2] = 0
    pose = np.concatenate((transform[:, :3, 3], angles, flat[:, 7:8]), axis=-1)
    return pose.reshape(*states.shape[:-1], 7).astype(np.float32)


def state_rows(joints):
    pose = joint_to_ee_pose(np.asarray(joints,dtype=np.float32)).astype(np.float64)
    rows = np.zeros((len(pose),256),dtype=np.float32)
    xyz = pose[:,:3]
    magnitude = np.abs(xyz)
    rows[:,36:39] = np.sign(xyz)*(np.minimum(magnitude,2)+2*np.tanh(np.maximum(magnitude-2,0)/2))
    rot = Rotation.from_euler("xyz",pose[:,3:6]).as_matrix()
    rows[:,39:45] = np.concatenate((rot[:,:,0],rot[:,:,1]),axis=1)
    rows[:,45] = (1-np.clip(pose[:,6],0,1))*0.085/0.12
    rows[:,70] = (1/15)/0.1
    rows[:,78] = 1
    rows[:,128+36:128+46] = 1
    rows[:,128+70:128+79] = 1
    return rows
