"""Three-view, single-window Ego DiT using DiffSynth Wan blocks."""
import sys
import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange
from flash_attn_3 import flash_attn_interface
# Both public import paths can point to one extension on Hopper systems.
sys.modules.setdefault("flash_attn_interface", flash_attn_interface)
flash_attn_varlen_func = flash_attn_interface.flash_attn_varlen_func
from diffsynth.models.wan_video_dit import DiTBlock
from diffusers.models.embeddings import get_timestep_embedding


def norm(x, module):
    y = x.float()
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + module.eps)
    return (module.weight * y).to(x.dtype)


def rotate(x, angles):
    c, s = angles
    pairs = x.float().unflatten(-1, (-1, 2))
    orthogonal = torch.stack((-pairs[..., 1], pairs[..., 0]), -1).flatten(-2)
    return (x.float() * c + orthogonal * s).to(x.dtype)


def rotary(times, height, width, views, dtype):
    axes = (times, torch.arange(views * (height + 1)), torch.arange(width))
    tables = []
    for positions, dim in zip(axes, (44, 42, 42)):
        inv = 1 / (10000 ** (torch.arange(0, dim, 2, device=positions.device).float() / dim))
        angles = positions[:, None] * inv
        tables.append([fn(angles).repeat_interleave(2, -1).to(times.device, dtype)
                       for fn in (torch.cos, torch.sin)])
    def table(index):
        time, rows, cols = [axis[index] for axis in tables]
        shape = (len(times), height, width, -1)
        chunks = []
        for view in range(views):
            start = view * (height + 1)
            chunks.append(torch.cat((time[:, None, None].expand(shape),
                           rows[start:start+height][None, :, None].expand(shape),
                           cols[None, None].expand(shape)), -1))
        return torch.stack(chunks).reshape(1, -1, 1, 128)
    return table(0), table(1)


def attention(q, k, v):
    n, m = q.shape[1], k.shape[1]
    def offsets(length):
        return torch.tensor([0, length], device=q.device, dtype=torch.int32)
    result = flash_attn_varlen_func(q[0], k[0], v[0], offsets(n), offsets(m), n, m,
                                    causal=False, deterministic=torch.are_deterministic_algorithms_enabled())
    return result.reshape(1, n, -1)


class EgoBlock(DiTBlock):
    def __init__(self):
        super().__init__(False, 3072, 24, 14336, 1e-6)
        attn = self.self_attn
        del attn.q, attn.k, attn.v
        attn.qkv = nn.Linear(3072, 9216)

    def forward(self, x, text, modulation, angles):
        shift, scale, gate, shift2, scale2, gate2 = (self.modulation + modulation.float()).unbind(2)
        h = (self.norm1(x.float()) * (1 + scale) + shift).to(x.dtype)
        a = self.self_attn
        q,k,v = a.qkv(h).chunk(3, -1)
        def heads(t):
            return t.unflatten(-1, (24, 128))
        q = rotate(heads(norm(q,a.norm_q)), angles)
        k = rotate(heads(norm(k,a.norm_k)), angles)
        x = self.gate(x.float(), gate, a.o(attention(q,k,heads(v))).float()).to(x.dtype)
        a = self.cross_attn
        h = self.norm3(x.float()).to(x.dtype)
        q = heads(norm(a.q(h),a.norm_q))
        k = heads(norm(a.k(text),a.norm_k))
        x = x + a.o(attention(q,k,heads(a.v(text))))
        h = (self.norm2(x.float()) * (1 + scale2) + shift2).to(x.dtype)
        return self.gate(x.float(), gate2, self.ffn(h).float()).to(x.dtype)


BLOCK_KEYS = {
    "attn.qkv":"self_attn.qkv", "attn.proj":"self_attn.o",
    "attn.q_norm":"self_attn.norm_q", "attn.k_norm":"self_attn.norm_k",
    "cross_attn_norm":"norm3", "cross_attn.to_q":"cross_attn.q",
    "cross_attn.to_k":"cross_attn.k", "cross_attn.to_v":"cross_attn.v",
    "cross_attn.to_out.0":"cross_attn.o", "cross_attn.norm_q":"cross_attn.norm_q",
    "cross_attn.norm_k":"cross_attn.norm_k", "mlp.fc1":"ffn.0", "mlp.fc2":"ffn.2",
}


class EgoWindow:
    def __init__(self, params, device="cuda"):
        self.blocks = []
        for i in range(30):
            with torch.device("meta"):
                block = EgoBlock()
            prefix = f"blocks.{i}."
            local = {"modulation":params.pop(prefix+"scale_shift_table").reshape(1,6,3072)}
            for key in list(params):
                if key.startswith(prefix):
                    name, field = key[len(prefix):].rsplit(".",1)
                    local[BLOCK_KEYS[name]+"."+field] = params.pop(key)
            block.load_state_dict(local, strict=True, assign=True)
            self.blocks.append(block.eval().to(device))
        self.params = {k:v.to(device) for k,v in params.items()}

    def linear(self, name, x):
        return F.linear(x,self.params[name+".weight"],self.params[name+".bias"])

    def branch(self, name, x):
        prefix = name + ".proj."
        if prefix+"0.weight" in self.params:
            x = F.layer_norm(x, (x.shape[-1],), self.params[prefix+"0.weight"], self.params[prefix+"0.bias"])
        return self.linear(prefix+"3", F.gelu(self.linear(prefix+"1", x)))

    @torch.no_grad()
    @torch.autocast("cuda",dtype=torch.bfloat16)
    def __call__(self, z, sigma, text, action, aux):
        cond = aux["image_cond"][0]
        mask = cond["first_frame_mask"]
        z = z * mask + cond["latent_condition"] * (1-mask)
        _,views,_,frames,height,width = z.shape
        h,w = height//2,width//2
        x = self.linear("x_embedder.proj",rearrange(z,"b v c t (h p) (w q) -> b (v t h w) (p q c)",p=2,q=2))
        steps = (mask.float()*sigma + cond["condition_sigma"])[:,:,0,:,::2,::2].flatten()
        emb = get_timestep_embedding(steps*1000,256,flip_sin_to_cos=True,downscale_freq_shift=0)
        t = self.linear("t_embedder.timestep_embedder.linear_2", F.silu(self.linear("t_embedder.timestep_embedder.linear_1",emb))).unsqueeze(0)
        mod = self.linear("time_projection.linear",F.silu(t)).unflatten(-1,(6,3072))
        text = self.linear("cond_proj.proj.linear_1", F.gelu(self.linear("cond_proj.proj.linear_0",text),approximate="tanh"))
        times = torch.cat((aux["history_times"][0]*aux.get("history_fps", 15)/4, torch.arange(frames-3,device=x.device)))
        angles = rotary(times,h,w,views,x.dtype)
        for side in ("d","6d"):
            actions = self.branch("action_embedder_"+side,action.reshape(1,3,1024))
            current = self.branch("state_embedder_"+side,aux["current_state"]).unsqueeze(1)
            history = self.branch("state_embedder_"+side,aux["history_states"].reshape(3,256)).reshape(1,3,-1)
            if "history_block_states" in aux:
                blocks = aux["history_block_states"].reshape(1,3,1024)
                history = history + self.branch("action_embedder_"+side, blocks) * aux["history_kind"][...,None]
            continuous = torch.cat((torch.zeros_like(actions[:,:1]),actions),1) + current
            values = torch.cat((history,continuous),1).repeat_interleave(h*w,1).repeat(1,views,1)
            if side=="d":
                x = x + values
            else:
                mod = mod + values.unflatten(-1,(6,3072))
        for block in self.blocks:
            x = block(x,text,mod,angles)
        shift,scale = (self.params["final_layer.scale_shift_table"].reshape(1,1,2,-1)+t.unsqueeze(2)).unbind(2)
        x = (F.layer_norm(x.float(),(3072,),eps=1e-6)*(1+scale)+shift).to(x.dtype)
        x = self.linear("final_layer.linear",x)
        return rearrange(x,"b (v t h w) (p q c) -> b v c t (h p) (w q)",v=views,t=frames,h=h,w=w,p=2,q=2)
