"""Download pinned PI05 assets and make an offline evaluation directory."""
import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download

from platforms.paths import data_root, repo_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((repo_root() / "experiments/libero/baselines/pi05-local.json").read_text())
    root = data_root() / "pi05_libero"
    policy = root / "checkpoint"
    snapshot_download(
        manifest["policy"]["repo"], revision=manifest["policy"]["revision"],
        local_dir=policy, max_workers=4,
    )
    assert (policy / "model.safetensors").stat().st_size == manifest["policy"]["weights_bytes"]
    if args.weights_only:
        return
    tokenizer = root / "tokenizer"
    snapshot_download(
        manifest["tokenizer"]["repo"], revision=manifest["tokenizer"]["revision"],
        local_dir=tokenizer, allow_patterns=["*token*", "special_tokens_map.json", "config.json"],
    )
    from transformers import AutoTokenizer
    AutoTokenizer.from_pretrained(tokenizer, local_files_only=True)
    # Keep the downloaded checkpoint intact; only the offline copy has local paths.
    offline = root / "offline"
    offline.mkdir(parents=True, exist_ok=True)
    for source in policy.iterdir():
        if source.is_file() and source.name not in ("config.json", "policy_preprocessor.json"):
            target = offline / source.name
            if not target.exists():
                target.symlink_to(source.resolve())
    config = json.loads((policy / "config.json").read_text())
    config.update(text_tokenizer_name=str(tokenizer.resolve()), compile_model=False,
                  gradient_checkpointing=False)
    (offline / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    processor = json.loads((policy / "policy_preprocessor.json").read_text())
    for step in processor["steps"]:
        if step["registry_name"] == "tokenizer_processor":
            step["config"]["tokenizer_name"] = str(tokenizer.resolve())
    (offline / "policy_preprocessor.json").write_text(json.dumps(processor, indent=2) + "\n")
    (offline / "pinned_sources.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(offline)


if __name__ == "__main__":
    main()
