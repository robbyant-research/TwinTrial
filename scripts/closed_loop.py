"""Run a 450-frame Ego rollout with a seeded openpi websocket endpoint."""
import argparse
from pathlib import Path

import numpy as np
import torch
from openpi_client import image_tools, websocket_client_policy

from twintrial.pipeline import ModelConfig, TwinTrialPipeline
from twintrial.franka import state_rows
from twintrial.video import write_video


def read_initial(path):
    with np.load(path, allow_pickle=False) as data:
        images = data["images"]
        if "state" in data:
            state = data["state"]
        else:
            states = data["states"]
            if states.ndim != 2 or states.shape[1] != 8 or not len(states):
                raise ValueError("Expected nonempty (N, 8) states")
            state = states[0]
    if images.shape != (3, 192, 320, 3) or state.shape != (8,):
        raise ValueError("Expected three 192x320 RGB views and an initial joint8 state")
    if np.issubdtype(images.dtype, np.floating):
        if not np.all((images >= 0) & (images <= 1)):
            raise ValueError("Float images must be in [0, 1]")
        images = np.rint(images * 255).astype(np.uint8)
    elif images.dtype != np.uint8:
        raise ValueError("Expected uint8 or floating-point RGB")
    return images, state.astype(np.float32)


@torch.inference_mode()
@torch.autocast("cuda", dtype=torch.bfloat16)
def run(args, dynamics, observe=None):
    # CPU reduction order affects the joint state supplied to the next policy query.
    torch.set_num_threads(4)
    client = websocket_client_policy.WebsocketClientPolicy(host=args.host, port=args.port)
    if client.get_server_metadata().get("seed_protocol") != "fold_in_round":
        raise ValueError("Expected a round-seeded JAX policy server")
    images, state = read_initial(args.case)
    pipe = TwinTrialPipeline.from_pretrained(ModelConfig(path=str(args.weights)), args.assets, args.prompt)
    video = [images[:, None]]
    pixels = torch.tensor(images.astype(np.float32)/255, device="cuda")
    for start in range(0,449,8):
        observation = {
            "observation/exterior_image_1_left": image_tools.resize_with_pad(images[0],224,224),
            "observation/wrist_image_left": image_tools.resize_with_pad(images[1],224,224),
            "observation/joint_position": state[:7].copy(),
            "observation/gripper_position": state[7:].copy(),
            "prompt": args.prompt, "rollout_seed": args.seed, "policy_round": start//8,
        }
        raw = np.asarray(client.infer(observation)["actions"], dtype=np.float32)
        if raw.ndim != 2 or raw.shape[1] != 8 or len(raw)<10 or not np.isfinite(raw).all():
            raise ValueError("Expected at least ten finite joint8 commands")
        commands = raw[:10].copy()
        commands[:,:7] = commands[:,:7].clip(-1,1)
        commands[:,7] = commands[:,7] > .5
        future = dynamics(state, commands)
        if future.shape != (10,8) or not np.isfinite(future).all():
            raise ValueError("Invalid predicted joint states")
        sequence = np.concatenate((state[None],future,np.repeat(future[-1:],2,axis=0)))
        rows = torch.from_numpy(state_rows(sequence)).cuda()
        actions = rows[None,1:]
        current = pipe.encode_frame(pixels.contiguous())
        if start == 0:
            anchor = current
            initial_state = rows[0]
            history = anchor.expand(-1,-1,-1,3,-1,-1)
            history_states = initial_state.expand(3,-1)
        clean = current.new_zeros(1,3,48,7,12,20)
        clean[:,:,:,:3] = history
        clean[:,:,:,3:4] = current
        mask = clean.new_ones(1,3,1,7,12,20)
        mask[:,:,:,:4] = 0
        times = [-start/15,-4/15,0] if start else [0,0,0]
        aux = dict(history_states=history_states[None], current_state=rows[:1],
                   history_times=rows.new_tensor([times]), image_cond=[dict(
                   first_frame_mask=mask,condition_sigma=torch.zeros_like(mask,dtype=torch.float32),
                   latent_condition=clean,clean_latent_condition=clean)])
        if start:
            aux.update(history_kind=rows.new_tensor([[0,1,1]],dtype=torch.long),history_block_states=block_states)
        first = []
        def capture(pred, *unused):
            first.append(pred)
        latent, frames = pipe(actions, aux, args.seed + start, capture if observe else None)
        execute = min(8,449-start)
        generated = (frames[0,:,1:execute+1]*255).byte().cpu().numpy()
        if observe:
            observe(start,observation,raw,commands,future,first[0],generated,aux)
        video.append(generated)
        images, state = generated[:,-1], future[execute-1]
        pixels = frames[0,:,execute]
        history = torch.cat((anchor,latent[:,:,:,4:6]),3)
        history_states = torch.stack((initial_state,rows[0],rows[0]))
        block_states = torch.cat((torch.zeros_like(actions[:,:4]),actions[:,:8]),1)
    args.output.mkdir(parents=True,exist_ok=True)
    for view, frames in zip(("ext1","wrist","ext2"),np.concatenate(video,axis=1)):
        write_video(args.output/(view+".mp4"),frames)


if __name__ == "__main__":
    from importlib import import_module
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights","assets","case","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--prompt",required=True)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--host",default="127.0.0.1")
    parser.add_argument("--port",type=int,required=True)
    parser.add_argument("--dynamics",default="twintrial.ctrlworld:predict",help="module:function accepting state[8], commands[10,8]")
    args = parser.parse_args()
    module, name = args.dynamics.split(":")
    run(args,getattr(import_module(module),name))
