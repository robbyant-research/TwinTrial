"""Replay a measured joint trajectory with three-view video memory."""
import argparse
from pathlib import Path
import numpy as np
import torch
from twintrial.pipeline import ModelConfig, TwinTrialPipeline
from twintrial.franka import state_rows
from twintrial.video import write_video


@torch.inference_mode()
@torch.autocast("cuda", dtype=torch.bfloat16)
def run(args, on_window=None):
    embodiment = getattr(args, "embodiment", "franka")
    single = embodiment in ("gr1", "agibot")
    with np.load(args.case, allow_pickle=False) as data:
        if single:
            from twintrial.cross_embodiment import read_case
            images, conditions, timestamps = read_case(data, embodiment)
            length = 49
        else:
            images, joints = data["images"], data["states"]
            if images.shape != (3,192,320,3) or joints.ndim != 2 or joints.shape[1] != 8 or len(joints)<2:
                raise ValueError("Expected three 192x320 RGB views and a joint7+gripper trajectory")
            length = len(joints)
    if images.dtype == np.uint8:
        images = images.astype(np.float32)/255
    if not np.isfinite(images).all() or images.min()<0 or images.max()>1:
        raise ValueError("RGB values must be uint8 or normalized to [0,1]")
    pipe = TwinTrialPipeline.from_pretrained(ModelConfig(path=str(args.weights)), args.assets, args.prompt)
    pixels = torch.as_tensor(images,device="cuda",dtype=torch.float32)
    if not single:
        trajectory = torch.from_numpy(state_rows(joints)).cuda()
    def quantize(values):
        scaled = values * 255
        return (np.rint(scaled) if single else scaled).astype(np.uint8)
    video = [quantize(images[:,None])]
    for index, start in enumerate(range(0,length-1,12)):
        if single:
            trajectory = torch.from_numpy(conditions[index]).cuda()
        current = pipe.encode_frame(pixels.contiguous())
        if start == 0:
            anchor = current
            history = anchor.expand(-1,-1,-1,3,-1,-1)
            history_states = trajectory[:1].expand(3,-1)
        clean = current.new_zeros(1,current.size(1),48,7,*current.shape[-2:])
        clean[:,:,:,:3] = history
        clean[:,:,:,3:4] = current
        mask = clean.new_ones(1,current.size(1),1,7,*current.shape[-2:])
        mask[:,:,:,:4] = 0
        times = [-start/15,-4/15,0] if start else [0,0,0]
        if single:
            refs = [0,start-4,start] if start else [0,0,0]
            times = timestamps[refs]-timestamps[start]
            previous = max(0,start-12)
            history_states = trajectory[[0,previous,previous]]
            if start:
                block_states = torch.cat((trajectory.new_zeros(4,256),trajectory[start-7:start+1]))[None]
        aux = dict(history_fps=10 if single else 15,history_states=history_states[None],current_state=trajectory[start:start+1],
                   history_times=trajectory.new_tensor(np.asarray(times)[None]),image_cond=[dict(
                   first_frame_mask=mask,condition_sigma=torch.zeros_like(mask,dtype=torch.float32),
                   latent_condition=clean,clean_latent_condition=clean)])
        if start:
            aux.update(history_kind=trajectory.new_tensor([[0,1,1]],dtype=torch.long),
                       history_block_states=block_states)
        ids = np.minimum(start+np.arange(1,13),length-1)
        actions = trajectory[ids][None]
        def capture(*values):
            on_window(index, *values)
        latent, frames = pipe(actions, aux, args.seed + index, capture if on_window else None)
        execute = min(12,length-1-start)
        video.append(quantize(frames[0,:,1:execute+1].cpu().numpy()))
        if start+execute<length-1:
            pixels = frames[0,:,execute]
            history = torch.cat((anchor,latent[:,:,:,-2:]),3)
            history_states = torch.stack((trajectory[0],trajectory[start],trajectory[start]))
            block_states = torch.cat((torch.zeros_like(actions[:,:4]),actions[:,4:]),1)
    args.output.mkdir(parents=True,exist_ok=True)
    for name,frames in zip(("view",) if single else ("ext1","wrist","ext2"),np.concatenate(video,axis=1)):
        write_video(args.output/(name+".mp4"),frames,rate=10 if single else 15)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("weights","assets","case","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--embodiment", choices=("franka","gr1","agibot"), default="franka")
    parser.add_argument("--prompt",required=True)
    parser.add_argument("--seed",type=int,required=True)
    run(parser.parse_args())
