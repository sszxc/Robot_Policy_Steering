"""Measure synthetic PI05 chunk throughput; this is not a LIBERO success evaluation."""
import gc
import json
import time

import torch

from experiments.libero.eval_pi05 import strict_local_load
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from platforms.paths import data_root, output_path


def main():
    path = data_root() / "pi05_libero/checkpoint"
    config = PreTrainedConfig.from_pretrained(path, local_files_only=True)
    config.compile_model = False
    config.gradient_checkpointing = False
    policy = strict_local_load(PI05Policy, path, config=config).eval()
    report = {"kind": "synthetic_inference_only", "gpu": torch.cuda.get_device_name(), "batches": []}
    destination = output_path("libero", "pi05", "vanilla", "setup", "inference-benchmark.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    for size in [1, 2, 5, 10]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        batch = {
            "observation.images.image": torch.zeros(size, 3, 256, 256, device="cuda"),
            "observation.images.image2": torch.zeros(size, 3, 256, 256, device="cuda"),
            "observation.state": torch.zeros(size, 8, device="cuda"),
            OBS_LANGUAGE_TOKENS: torch.ones(size, 200, dtype=torch.long, device="cuda"),
            OBS_LANGUAGE_ATTENTION_MASK: torch.ones(size, 200, dtype=torch.bool, device="cuda"),
        }
        row = {"batch_size": size}
        try:
            with torch.inference_mode():
                policy.predict_action_chunk(batch)
                torch.cuda.synchronize()
                start = time.perf_counter()
                for _ in range(3):
                    actions = policy.predict_action_chunk(batch)
                torch.cuda.synchronize()
            row.update(seconds_per_chunk=(time.perf_counter() - start) / 3,
                       finite=bool(torch.isfinite(actions).all()), shape=list(actions.shape))
            del actions
        except torch.cuda.OutOfMemoryError:
            row["oom"] = True
        row.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   peak_reserved_bytes=torch.cuda.max_memory_reserved())
        report["batches"].append(row)
        destination.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(row), flush=True)
        del batch
        if row.get("oom"):
            break


if __name__ == "__main__":
    main()
