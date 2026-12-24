"""TwinTrial window inference with DiffSynth model configs and seeded noise."""
from pathlib import Path

import torch
from transformers import AutoTokenizer, UMT5EncoderModel

from twintrial.model import EgoWindow
from diffsynth.core import ModelConfig, load_state_dict
from diffsynth.diffusion.base_pipeline import BasePipeline
from twintrial.sampling import load_vae, sample, vae_stats


class TwinTrialPipeline(BasePipeline):
    @classmethod
    def from_pretrained(cls, model_config: ModelConfig, assets, prompt):
        pipe = cls(device="cuda", torch_dtype=torch.float32)
        assets = Path(assets)
        pipe.vae = load_vae(assets / "vae")
        pipe.mean, pipe.inv_std = vae_stats(pipe.vae)
        tokenizer = AutoTokenizer.from_pretrained(assets / "tokenizer")
        encoder = UMT5EncoderModel.from_pretrained(
            assets / "text_encoder", torch_dtype=torch.bfloat16
        ).eval().cuda()
        ids = tokenizer([prompt], padding="max_length", max_length=512,
                        truncation=True, return_tensors="pt").to(pipe.device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            text = encoder(input_ids=ids.input_ids, attention_mask=ids.attention_mask).last_hidden_state
            pipe.text = text * ids.attention_mask.bool().unsqueeze(-1)
        del encoder
        model_config.download_if_necessary()
        pipe.dit = EgoWindow(load_state_dict(model_config.path))
        return pipe

    @torch.inference_mode()
    @torch.autocast("cuda", dtype=torch.bfloat16)
    def encode_frame(self, images):
        pixels = images.permute(0, 3, 1, 2).unsqueeze(2)
        views = []
        for rgb in pixels.split(1):
            enc = self.vae.encode((rgb - 0.5) / 0.5).latent_dist.mode()
            views.append(((enc.float() - self.mean) * self.inv_std).to(enc))
        return torch.cat(views, 0).unsqueeze(0)

    def forward(self, actions, aux, seed, observe=None):
        shape = aux["image_cond"][0]["latent_condition"].shape
        noise = self.generate_noise(shape, seed=seed, rand_device=self.device)
        first = []
        latent, frames = sample(self.dit, self.vae, noise, self.text, actions, aux,
                                (lambda pred, _: first.append(pred)) if observe else None)
        if observe:
            observe(first[0], latent, frames, aux, actions, self.text, noise, self.dit, self.vae)
        return latent, frames
