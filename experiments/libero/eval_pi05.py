"""LeRobot evaluation with strict local PI05 loading and GPU memory reporting.

The vendored PI05 loader catches weight-loading exceptions. This entry point
uses the same key conversion but propagates failures to prevent random-weight
evaluation. It does not change the model's inference implementation.
"""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pi05.modeling_pi05 import PI05Policy


def strict_local_load(cls, pretrained_name_or_path, *, config=None, **kwargs):
    path = Path(pretrained_name_or_path)
    if not (path / "model.safetensors").is_file():
        raise FileNotFoundError(f"Missing local checkpoint: {path}")
    config = config or PreTrainedConfig.from_pretrained(path, local_files_only=True)
    policy = cls(config)
    weights = load_file(str(path / "model.safetensors"))
    weights = policy._fix_pytorch_state_dict_keys(weights, config)
    weights = {k if k.startswith("model.") else f"model.{k}": v for k, v in weights.items()}
    weights = policy._prepare_pretrained_state_dict(weights)
    policy.load_state_dict(weights, strict=True)
    print(f"Verified strict checkpoint loading: {len(weights)} tensors", flush=True)
    return policy


def main():
    PI05Policy.from_pretrained = classmethod(strict_local_load)
    from lerobot.scripts.lerobot_eval import main as lerobot_main
    try:
        lerobot_main()
    finally:
        if torch.cuda.is_available():
            print("CUDA_MEMORY " + json.dumps({
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            }), flush=True)


if __name__ == "__main__":
    main()
