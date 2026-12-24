"""Serve an external DROID JAX checkpoint with deterministic per-round sampling."""
import argparse
import dataclasses

import jax
from openpi.policies import policy_config
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from openpi.training import config


class RoundPolicy:
    def __init__(self, policy):
        self.policy = policy

    def infer(self, observation):
        obs = dict(observation)
        seed, index = int(obs.pop("rollout_seed")), int(obs.pop("policy_round"))
        self.policy._rng = jax.random.fold_in(jax.random.key(seed), index)
        return self.policy.infer(obs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",required=True,choices=("pi0_droid","pi0_fast_droid","pi05_droid"))
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port",type=int,required=True)
    parser.add_argument("--fast-tokenizer")
    args = parser.parse_args()
    spec = config.get_config(args.config)
    if args.fast_tokenizer:
        spec = dataclasses.replace(spec,model=dataclasses.replace(spec.model,
            fast_model_tokenizer_kwargs={"fast_tokenizer_path":args.fast_tokenizer}))
    policy = policy_config.create_trained_policy(spec,args.checkpoint)
    if policy._is_pytorch_model:
        raise ValueError("Expected a JAX checkpoint")
    WebsocketPolicyServer(RoundPolicy(policy),host=args.host,port=args.port,
                          metadata={"seed_protocol":"fold_in_round","policy":args.config}).serve_forever()
