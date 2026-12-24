"""Sample and decode one 12-control-step window."""
import numpy as np
import torch
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler
from einops import rearrange


def flow_schedule(device):
    solver = UniPCMultistepScheduler(prediction_type="flow_prediction",
                                     use_flow_sigmas=True, solver_order=2)
    solver.set_timesteps(30, device=device)
    base = np.linspace(float(np.float32(0.999)), 0, 31)[:-1]
    shifted = 5 * base / (1 + 4 * base)
    solver.sigmas = torch.tensor(np.append(shifted, 0), dtype=torch.float32)
    solver.timesteps = torch.tensor(shifted*1000, device=device, dtype=torch.int64)
    return solver


def load_vae(path):
    vae = AutoencoderKLWan.from_pretrained(path, torch_dtype=torch.float32).eval().cuda()
    for module in vae.modules():
        if isinstance(module, torch.nn.Conv3d):
            module.to(memory_format=torch.channels_last_3d)
    return vae


def vae_stats(vae):
    def vector(values):
        return torch.tensor(values,dtype=torch.float32).view(1,-1,1,1,1)
    return vector(vae.config.latents_mean).cuda(), (1/vector(vae.config.latents_std)).cuda()


@torch.inference_mode()
@torch.autocast("cuda",dtype=torch.bfloat16)
def sample(model, vae, noise, text, action, aux, observe=None):
    solver = flow_schedule(noise.device)
    image = aux["image_cond"][0]
    mask = image["first_frame_mask"].float()
    def restore(z):
        return z * mask + image["latent_condition"].float() * (1-mask)
    def tokens(z):
        return rearrange(z,"b v c t h w -> b (v t h w) c")
    z = restore(noise)
    for step in solver.timesteps:
        sigma = torch.full((1,), step.item()/1000, device=z.device)
        pred = model(z,sigma,text,action,aux)
        if observe is not None and step == solver.timesteps[0]:
            observe(pred, aux)
        updated = solver.step(tokens(pred.float()),step,tokens(z),return_dict=False)[0]
        z = restore(rearrange(updated,"b (v t h w) c -> b v c t h w",v=z.size(1),t=z.size(3),h=z.size(4),w=z.size(5)))
    mean, inverse_std = vae_stats(vae)
    dec = (z*mask+image["clean_latent_condition"].float()*(1-mask))[0,:,:,3:]
    frames = vae.decode(dec/inverse_std+mean).sample.float().clamp(-1,1)
    return z, ((frames+1)/2).permute(0,2,3,4,1).unsqueeze(0)
