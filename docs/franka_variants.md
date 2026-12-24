# Franka ablation checkpoints

All three variants work with both the open-loop replay command ([README](../README.md#franka)) and the closed-loop rollout command ([README](../README.md#closed-loop-rollout)). Select the checkpoint with `--weights`.

| Variant | Weights relative to the weights directory |
| --- | --- |
| Ego-20k | `ego-20k/model.safetensors` |
| Wan-init | `wan-init/model.safetensors` |
| + real rollouts | `ego-20k-real-rollouts/model.safetensors` |

Each file contains the non-EMA fp32 parameters. Use the same Wan tokenizer, text encoder and VAE for all three variants.
