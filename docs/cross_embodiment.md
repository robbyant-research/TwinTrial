# Single-camera open-loop replay (GR-1 and AgiBot)

Use `scripts/infer.py --embodiment gr1` or `--embodiment agibot` with the matching
weights, asset directory, case NPZ, prompt, seed 42 and output directory.
Each case produces 49 frames at 10 fps. The four 12-step windows use consecutive
seeds, the preceding generated frame and latent memory.

This page describes the case file. The repository does not include scripts that
build case files from the raw GR-1 or AgiBot releases; the description below is
meant to make that preprocessing reproducible.

## Case file

| Key | Shape, type | Content |
|---|---|---|
| `native_rgb` or `initial` | (H, W, 3) uint8 | First camera frame: either the native frame or the prepared 384 × 512 RGB image. GR-1 frames are stretched to 480 × 640 before resizing to the model resolution; AgiBot frames start at 480 × 640. |
| `conditions` | (4, 49, 256) float32 | One action/state table per window (see below). |
| `raw_indices` (GR-1) | (49,) int | Indices of the 49 frames in the original 20 Hz recording. |
| `timestamp_offsets_s` (AgiBot) | (49,) float | Measured time of each frame, in seconds since the first. |

For scoring at the official resolution, pass the uint8 predictions and the native
height and width to `twintrial.cross_embodiment.evaluation_frames`.

## Unified action representation (UAR)

Each row `conditions[k, i, :]` describes one time step. Values 0–127 hold the
values and values 128–255 a validity flag for each of them (1 = valid). Unused
slots have value 0 and flag 0. A valid slot may still hold 0, for example the
inactive entries of a one-hot code. Indices below are 0-based and ranges exclude
the right end.

| Value slots | GR-1 | AgiBot |
|---|---|---|
| 0:7, 29:36 | left, right arm, 7 joints each | left, right arm, 7 joints each |
| 7:10, 36:39 | left, right hand base origin, xyz | left, right flange origin, xyz |
| 10:16, 39:45 | left, right wrist orientation, 6D | left, right flange orientation (after the fixed axis change below), 6D |
| 16, 45 | thumb-tip to index-tip distance in metres / 0.12, not clipped | gripper opening, normalized per side (below) |
| 17:29, 46:58 | fingertips of thumb, index, middle and ring finger in the wrist frame, xyz each, metres / 0.12, then compressed with S | invalid |
| 58:61 | waist yaw, pitch, roll | invalid |
| 61:64, 64:70 | current camera position (xyz) and orientation (6D) in the anchor camera frame | same |
| 70 | time step / 0.1 s (always 1) | measured time since the previous row / 0.1 s (1 on row 0) |
| 71:75 | embodiment one-hot, `[0, 1, 0, 0]` (gr1) | `[0, 0, 1, 0]` (dual-arm gripper) |
| 75:78 | data-quality one-hot, `[1, 0, 0]` | invalid |
| 78:80 | reserved, invalid | invalid |
| 80:86, 86:92 | left, right hand, 6 joints each | invalid |
| 92:128 | reserved, invalid | invalid |

The embodiment order is human hand, GR-1, dual-arm gripper, camera only. In
practice the valid value slots are [0, 78) ∪ [80, 92) for GR-1 and
[0, 17) ∪ [29, 46) ∪ [61, 75) for AgiBot.

**Frames.** Let C_i be the camera-to-base transform at step i and a the anchor
step of the table. Camera slots hold inv(C_a) C_i, and end-effector slots hold
inv(C_a) E_i, where E_i maps the end-effector frame to the robot base. No
camera extrinsics beyond the robot's own head or camera kinematics are needed.

**Positions** are in metres (divided by 1 m) and compressed per component with
S(x) = sign(x) · (min(|x|, 2) + 2 tanh(max(|x| − 2, 0) / 2)).

**Rotations** are written as 6D: the three components of the first column of
the rotation matrix followed by those of the second column. They are
orthonormalized when read back.

**Joints** are normalized as clip(2 (q − lo) / (hi − lo) − 1, −1, 1), with q in
radians and the limits below.

Non-finite values invalidate their whole slot group. The final array is finite
float32.

## GR-1

**Sampling.** From the 20 Hz recording, 49 frames are taken at b + 2, b + 4, …,
b + 98 (10 Hz) and their indices are stored as `raw_indices`; model time is
index / 20. `observation.state` and `action` are read at the same indices and
arranged according to the dataset's `meta/modality.json`. The two quaternion
groups of the hand base links are dropped from the 52-dimensional action,
leaving a 44-dimensional layout.

**Sources.** Arm, hand and waist joint slots come from the commanded `action`.
Forward kinematics uses the commanded arm and hand joints together with the
measured waist and neck joints from `observation.state`; the legs are held at
their neutral pose, and the neck only enters forward kinematics. The arm joint
order is shoulder pitch, roll, yaw, elbow pitch, wrist yaw, roll, pitch. The hand
joints are the proximal pitch of index, middle, ring and little finger, then the
thumb's proximal pitch and yaw.

**Kinematics.** Forward kinematics uses the Fourier GR-1 T1/T2 URDF with the
6-DoF hand. The hand joints are sign-flipped by [−1, −1, −1, −1, +1, −1] for
the URDF, and mimic joints are filled as in the URDF; joint normalization uses
the dataset's own sign. The camera pose is the `head_pitch_link` pose times the
head camera extrinsic: translation [−0.082, −0.017, 0.217] m and roll-pitch-yaw
[0, 0.677, −0.023] rad on GR1T2 ([−0.135, −0.021, −0.048] m and [0, 0.48, 0] rad
on GR1T1), composed as Rz Ry Rx and right-multiplied by
[[0, 0, 1], [−1, 0, 0], [0, −1, 0]] so that the optical axes point right, down
and forward.

**Wrist frame.** The origin is the hand base link. Z points from the wrist to the
mean of the four non-thumb proximal joints. X is the vector from the index to
the little-finger proximal joint, with its Z component removed and normalized.
Y = Z × X. Fingertips are expressed in this basis, with Y negated for the left
hand. The wrist rotation slot holds [X Y Z] Mᵀ with
M = [[0, 0, 1], [1, 0, 0], [0, 1, 0]] for the right hand and
M = [[0, 0, 1], [−1, 0, 0], [0, −1, 0]] for the left.

**Joint limits (rad), GR1T2.** Left arm lo [−2.79, −0.57, −2.97, −2.27, −2.97,
−0.87, −0.61], hi [1.92, 2.53, 2.97, 2.27, 2.97, 0.96, 0.61]. Right arm lo
[−2.79, −2.53, −2.97, −2.27, −2.97, −0.96, −0.61], hi [1.92, 0.57, 2.97, 2.27,
2.97, 0.87, 0.61]. GR1T1 replaces the two ±2.53 bounds with ±3.27. Each hand: lo
all 0, hi [1.602, 1.603, 1.602, 1.602, 1.159, 1.676]. Waist lo [−1.05, −0.52,
−0.7], hi [1.05, 1.22, 0.7].

**Precision.** To reproduce our inputs exactly: camera positions are stored in
fp32; camera rotations, per-frame wrist poses in the camera frame, local
fingertips and normalized joints pass through fp16 and are converted back to
float64 before the final encoding; the thumb–index distance is computed from the
quantized values.

**Tables.** Each window k has its own table, anchored at that window's current
frame (row 12k), so the four tables differ in their camera and end-effector
slots unless the camera is static.

## AgiBot

**Sampling.** A 49-frame window takes every third frame of the recording
(start + 3i). `timestamp_offsets_s` = (timestamp_ns[i] − timestamp_ns[0]) / 1e9,
and the measured times set slot 70 and the history spacing.

**Sources.** From the H5 file: `state/joint/position` (left arm indices 21–27,
right arm 61–67, joint 1 to 7), `state/end/position`, `state/end/orientation`
(xyzw quaternion) and `state/effector/position`, together with the per-frame
camera-to-base matrices in `head_extrinsic_params_aligned.json`. The base is
treated as fixed; odometry is not compensated.

**Flanges.** The flange position is used without an offset. Both flange
rotations are written as R(C_0)ᵀ R_flange [[0, −1, 0], [0, 0, −1], [1, 0, 0]].

**Gripper.** clip(1 − (raw − min) / (max − min), 0, 1), dimensionless, with
[min, max] = [34.4, 123.91304347826087] on the left and
[34.577777777777776, 122.01428571428572] on the right (statistics over the
training and validation frames).

**Joint limits (rad).** Symmetric bounds ±[3.14, —, 3.10, 1.48, 3.10, 1.74,
3.10] for joints 1–7, except joint 2: [−2.09, 1.48] on the left and
[−1.48, 2.09] on the right.

**Tables.** All four windows use the same table, anchored at the first camera
frame of the case.

## Window alignment

For window k (k = 0…3), t = 12k. Row t of table k gives the current state, and
rows t + 1 to t + 12 give the 12 future conditions. In the first window the
three history entries all point to step 0 and their block states are zero. Later
windows use history entries [0, t − 12, t − 12] from the same table; of the three
history blocks the first is zero and the other two hold rows t − 7 to t in groups
of four, and the history times relative to the current step are taken from
[0, t − 4, t].
