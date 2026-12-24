# TwinTrial World Models

Inference code and checkpoints for **Correlation Is Not Agreement: Rethinking World Models as Robot Policy Evaluators**.

[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://robbyant-research.github.io/TwinTrial/)
[![Paper](https://img.shields.io/badge/Paper-arXiv-b31b1b)](https://arxiv.org/abs/2612.26425)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-TwinTrial--WM-yellow)](https://huggingface.co/Robbyant-Research/TwinTrial-WM)
[![Data](https://img.shields.io/badge/%F0%9F%A4%97%20Data-Franka419-yellow)](https://huggingface.co/datasets/Robbyant-Research/TwinTrial-Franka419)
[![Code license](https://img.shields.io/badge/License-Apache%202.0-blue)](LICENSE)
[![Data license](https://img.shields.io/badge/Data%20License-CC%20BY%204.0-lightgrey)](https://creativecommons.org/licenses/by/4.0/)

![Overview of the world model: training data and unified action representation, the video model, and closed-loop rollout](assets/pipeline.png)

**The world model under study.** (a) The model is pretrained on egocentric human video, then post-trained on one robot. Human and robot motion share the slots of a unified action representation (UAR); dashed squares are unobserved slots. (b) For each view, the anchor frame, the last executed window and the current frame condition the generation of the next 12 frames. (c) In closed loop, a dynamics model turns the policy's commands into robot states, and the executed frames become the next memory. Open-loop replay uses the measured robot states instead.

This repository runs the action-conditioned world models from the paper. It covers:

- **Open-loop replay.** Given a first frame and a recorded robot trajectory, generate the video that the trajectory would produce. This works for Franka (three cameras), GR-1, and AgiBot (one camera each).
- **Closed-loop rollout.** A real policy (π0, π0-FAST or π0.5 from openpi) acts inside the world model for 450 frames.
- **TwinTrial evaluation.** A GPT judge scores every rollout. The protocol then checks, case by case, whether the world model reaches the same success or failure verdict as the real robot.
- **Paper results.** Every judge verdict behind the paper's tables is released with the Franka419 data, and one script recomputes the tables from them.

Training code is not included.

## 📑 Contents

- [Models](#models)
- [Installation](#installation)
- [Open-loop replay](#open-loop-replay)
- [Closed-loop rollout](#closed-loop-rollout)
- [TwinTrial evaluation](#twintrial-evaluation)
- [Franka419 data](#franka419-data)
- [Paper results](#paper-results)
- [Citation](#citation)
- [License](#license)

<a id="models"></a>

## 🤖 Models

All checkpoints are in a single Hugging Face repository, one folder per model. Every checkpoint is the fp32, non-EMA weights used for the paper's results. Each model is a 5.1B-parameter Wan2.2-TI2V-5B backbone with action, state and multi-view conditioning added.

| Folder | Model in the paper | Post-training steps | Use |
|---|---|---|---|
| `ego-100k/` | Ego-100k (main model) | 100k | Franka open and closed loop |
| `ego-20k/` | Ego-20k | 20k | Franka open and closed loop (ablation: post-training length) |
| `wan-init/` | Wan-init | 20k | Franka open and closed loop (ablation: no ego-video pretraining) |
| `ego-20k-real-rollouts/` | + real rollouts | 20k | Franka open and closed loop (ablation: real policy rollouts in the last 5k steps) |
| `gr1/` | GR-1 (Ego-init in supp.) | 20k | GR-1 open loop |
| `agibot/` | AgiBot (Ego-init in supp.) | 20k | AgiBot open loop |
| `ego-pretrain/` | Ego-video pretrained base | none | Starting point for post-training; `scripts/infer.py` cannot run it |

The download commands use the `hf` command-line tool from `huggingface_hub`, which both requirement files install.

```sh
hf download Robbyant-Research/TwinTrial-WM --include "ego-100k/*" --local-dir weights   # one model
hf download Robbyant-Research/TwinTrial-WM --local-dir weights                          # all models
```

<a id="installation"></a>

## 🛠️ Installation

For the world models, you need a Hopper GPU (H100/H20/H800) with FlashAttention 3, Python 3.10.1 or later (we used 3.12), and PyTorch and torchvision with CUDA.

```sh
pip install -r requirements.txt        # diffsynth==2.2.4 (DiffSynth-Studio)
pip install -e .
```

`requirements.txt` pins neither PyTorch nor torchvision; install the two together for your CUDA version first. FlashAttention 3 is not on PyPI: build it from the `hopper/` directory of [flash-attention](https://github.com/Dao-AILab/flash-attention) against your PyTorch and CUDA, then check that `python -c "from flash_attn_3 import flash_attn_interface"` succeeds. We ran our checks with a PyTorch 2.12 development build, CUDA 13.0 and FlashAttention 3.0.0.

The judge and the table script need neither a GPU nor `requirements.txt`, but `requirements-eval.txt` needs Python 3.12 or later. Install them in a separate environment: the judge's OpenCV needs NumPy 2, while openpi-client needs NumPy below 2.

```sh
pip install -r requirements-eval.txt
pip install -e .
```

The VAE, tokenizer and text encoder come from the public Wan2.2 TI2V-5B release in Diffusers format. Download them once and pass the folder as `--assets`:

```sh
hf download Wan-AI/Wan2.2-TI2V-5B-Diffusers --include "vae/*" "tokenizer/*" "text_encoder/*" --local-dir wan-assets
```

<a id="open-loop-replay"></a>

## 🎬 Open-loop replay

### Franka

The paper evaluates seven Franka tasks:

| Task | Instruction |
|---|---|
| T1 | fold the towel |
| T2 | close the laptop |
| T3 | pull one tissue out of the box |
| T4 | put the pen in the cup |
| T5 | pick up the green block and place in white plate |
| T6 | stack the green block on the red cylinder |
| T7 | moving the towel from left to right |

```sh
python scripts/infer.py --weights weights/ego-100k/model.safetensors --assets wan-assets \
  --case CASE.npz --prompt "moving the towel from left to right" --seed 42 --output out/open
```

Use `--weights` to switch between the four Franka checkpoints; [docs/franka_variants.md](docs/franka_variants.md) lists their paths. They all share the same assets.

The case file `CASE.npz` contains:

- `images`: the first frame from the three cameras, in the order external-1, wrist, external-2. The array has shape (3, 192, 320, 3), RGB, either uint8 or float in [0, 1].
- `states`: the recorded trajectory, one row per control step. Each row holds seven joint angles in radians followed by gripper closedness.

The model predicts 12 control steps per window and conditions each window on the frames it generated earlier. It treats one control step as 1/15 s, so the output is one 15 fps MP4 per camera. The real robot ran at about 12.6 steps per second; for the measured time of each step, use `source_times_seconds` in the Franka419 trajectories.

The defaults are the paper's settings: fp32 weights with BF16 autocast, and the flow-UniPC sampler with 30 steps, shift 5 and no classifier-free guidance. Use `--seed 42` to match the paper's open-loop runs.

### GR-1 and AgiBot

```sh
python scripts/infer.py --embodiment gr1 --weights weights/gr1/model.safetensors --assets wan-assets \
  --case CASE.npz --prompt "PROMPT" --seed 42 --output out/gr1
```

Use `--embodiment agibot` with `weights/agibot/` for AgiBot. Each case produces 49 frames at 10 fps from four 12-step windows. The case file format, the image geometry and the layout of the 256-dimensional action and state vector for both robots are described in [docs/cross_embodiment.md](docs/cross_embodiment.md). The repository does not include preprocessing scripts for the raw GR-1 and AgiBot datasets.

<a id="closed-loop-rollout"></a>

## 🔁 Closed-loop rollout

In a closed-loop rollout, a policy queries the world model instead of the real robot. Each round has four steps:

1. The policy sees the generated frames and predicts an action chunk.
2. The first 8 actions are executed.
3. A joint-dynamics model turns the commanded actions into joint states.
4. The world model renders the next frames from those states.

A full rollout is 57 rounds, or 450 frames.

**1. Serve a policy.** You need [openpi](https://github.com/Physical-Intelligence/openpi) and its DROID checkpoints (`pi0_droid`, `pi0_fast_droid`, `pi05_droid`; JAX only):

```sh
python scripts/serve_policy.py --config pi05_droid --checkpoint PATH/TO/pi05_droid --port 8000
```

The server makes the policy's sampling noise depend only on the rollout seed and round number. It listens on `127.0.0.1` by default; `--host` changes the address, and `scripts/closed_loop.py` takes the matching `--host` and `--port`.

**2. Get the dynamics model.** Clone [Ctrl-World](https://github.com/Robert-gyj/Ctrl-World) and check out commit `99fb20683fd79dfa6d0c6feb9d49c6c55eecd50d`, which already contains the released action adapter at `models/action_adapter/model2_15_9.pth`. Set `CTRL_WORLD_ROOT` to the checkout. The code checks the adapter's source file and weights by sha256, so other commits may be rejected.

**3. Run the rollout:**

```sh
CTRL_WORLD_ROOT=/path/to/Ctrl-World python scripts/closed_loop.py \
  --weights weights/ego-100k/model.safetensors --assets wan-assets \
  --case CASE.npz --prompt "fold the towel" --seed 42 --port 8000 --output out/closed
```

The case file contains `images` as above and either `state`, the initial 8-dimensional joint state, or `states`, of which the first row is used. The `cases/<trial_id>.npz` files of the Franka419 dataset can therefore be used directly. Float images in [0, 1] are converted to uint8 by rounding x × 255. Pass `--dynamics module:function` to use another dynamics model. Use `--weights` to switch between the four Franka checkpoints ([docs/franka_variants.md](docs/franka_variants.md)).

> **Note:** The openpi servers for π0 and π0-FAST are not bit-reproducible, and the closed loop amplifies small differences. Individual rollouts with these two policies will therefore differ from the paper's videos.

<a id="twintrial-evaluation"></a>

## ⚖️ TwinTrial evaluation

`twintrial/eval/` contains the judge and the protocol metrics used in the paper.

```sh
export OPENAI_API_KEY=...            # optional: OPENAI_BASE_URL; HTTPS_PROXY is respected
python -m twintrial.eval VIDEOS CASES.json OUTPUT
python -m twintrial.eval VIDEOS CASES.json OUTPUT --resume   # continue an interrupted run
```

`CASES.json` lists the cases for one model in one setting: open loop, closed loop or RoboArena. Each case gives:

- `case_id`, `instruction` and the real-robot `label` (true for success);
- `videos`: the generated videos, in the order ext1, wrist, ext2, as paths relative to `VIDEOS`;
- `times`: the timestamp of every frame, starting from zero.

Some fields depend on the setting:

- **Franka.** Add `task` (one of `T1`, `T2`, `T3`, `T4`, `T5`, `T6`, `T7`). The judge then uses that task's success card, as in the paper. Open-loop cases can also set `effective_end_step`.
- **RoboArena.** Omit `task` to use the generic success rules, and set `camera_labels: "left-right"`.
- **Aggregate metrics.** Add `cell`, the task–policy pair a case belongs to.
- **Paired fidelity (open loop).** Add `real_videos`, the three real videos in the same order (relative to `VIDEOS`), and optionally `real_times` (default: `times`). The judge then also rates the real videos, and the output reports the generated video's Perspectivity and validity minus the real video's. `perspective_size` ([width, height]) sets the frame size for Perspectivity; by default the smallest generated view is used.

Optional fields must be present in all cases or in none; the run checks the whole list before sending any request.

The output is `verdicts.jsonl`, with one success verdict and fidelity scores (per-view Perspectivity and validity) per case, and `metrics.csv` with the TwinTrial agreement metrics.

The judge is `gpt-6.1-sol` with medium reasoning effort, and it sends five requests per video, plus four for the real video when `real_videos` is given. In December 2026 this cost about \$0.26 per video, so one model on all 419 Franka trials costs roughly \$110.

Rate limits, server errors, timeouts and dropped connections are retried up to three times per request, waiting 1, 2 and 4 s (`--retries N` changes the number; 0 disables retries). Each finished case is appended to `verdicts.jsonl` at once. With `--resume`, the run skips the cases already in `verdicts.jsonl`, scores the rest and rewrites `metrics.csv` from all of them. Use the same case list and videos as the interrupted run; a case that was being scored when the run stopped is scored and billed again.

The judge depends on a closed API. If the model is retired or changed, results can no longer be reproduced exactly.

<a id="franka419-data"></a>

## 📦 Franka419 data

The 419 real Franka trials used in the paper are released as [Robbyant-Research/TwinTrial-Franka419](https://huggingface.co/datasets/Robbyant-Research/TwinTrial-Franka419). Each trial has its three camera videos, the state and action trajectory, two human success labels and a `CASE.npz` for open-loop replay. `cases_openloop.json` and `cases_closedloop.json` are ready-made case lists for `python -m twintrial.eval`. The dataset card describes every file format.

```sh
hf download Robbyant-Research/TwinTrial-Franka419 --repo-type dataset --local-dir franka419
```

To replay a trial, pass its case file and its `instruction` from `metadata.jsonl` to `scripts/infer.py` as `--case` and `--prompt`. The case lists expect the three videos of each trial in a folder named after its `trial_id`, so write each rollout to its own folder and pass the parent folder as `VIDEOS`:

```sh
python scripts/infer.py --weights weights/ego-100k/model.safetensors --assets wan-assets \
  --case franka419/cases/TRIAL_ID.npz --prompt "INSTRUCTION" --seed 42 --output out/open/TRIAL_ID
python -m twintrial.eval out/open franka419/cases_openloop.json out/open-eval
```

The evaluation needs the videos of every trial in the case list. For closed-loop rollouts, use `cases_closedloop.json` in the same way.

<a id="paper-results"></a>

## 📊 Paper results

`results/` in the dataset holds the judge verdicts for every model in the paper on Franka419 (open and closed loop) and RoboArena119, together with the human spot-check annotations. To recompute the paper's tables from these files without calling the judge:

```sh
hf download Robbyant-Research/TwinTrial-Franka419 --repo-type dataset --include "results/*" --local-dir franka419
python scripts/reproduce_tables.py franka419/results --output tables.csv
```

The script recomputes 1,352 numbers from 13 tables in the main text and the supplementary material, including all 218 numbers in the main-text agreement, RoboArena and fidelity tables (the main-text paired-differences table of training choices, Table 6, is not included). It prints, per table, how many match the paper, and all 1,352 match the arXiv version. (The conference submission reported one 95% interval bound in the few-data table, Wan-init with 10% DROID, as 2.2 percentage points; it recomputes as 2.1, which the arXiv version reports.)

<a id="citation"></a>

## 📝 Citation

```bibtex
@article{twintrial2026,
  title   = {Correlation Is Not Agreement: Rethinking World Models as Robot Policy Evaluators},
  author  = {Qin Zhao and Haobo Li and Yanhong Zeng and Xinyang Wang and Zeyu Lou and Yujun Shen and Bo Dai},
  journal = {arXiv preprint arXiv:2612.26425},
  year    = {2026}
}
```

<a id="license"></a>

## 📄 License

Copyright 2026 Ant Group Co., Ltd.

Code: [Apache-2.0](LICENSE) (see [NOTICE](NOTICE) for third-party notices). Weights: Apache-2.0; they are derived from Wan2.2-TI2V-5B (Apache-2.0). Franka419 dataset: CC BY 4.0. The Perspectivity prompt (`twintrial/eval/resources/fidelity_perspectivity.txt`) reproduces the rubric of WorldArena, published under CC BY 4.0; see [NOTICE](NOTICE). This project builds on Wan2.2, DiffSynth-Studio, openpi and Ctrl-World.
