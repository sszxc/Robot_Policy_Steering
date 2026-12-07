"""Write a compact, verified PI05 baseline summary suitable for version control."""
import argparse
import csv
import json
import re
from pathlib import Path


def summarize(folder):
    info = json.loads((folder / "eval_info.json").read_text())
    provenance = json.loads((folder / "provenance.json").read_text())
    verification = json.loads((folder / "verification.json").read_text())
    assert verification["n_episodes"] == info["overall"]["n_episodes"]
    assert verification["n_success"] == info["overall"]["n_success"]
    assert verification["verified_videos"] == info["overall"]["n_episodes"]
    seen = set()
    for task in info["per_task"]:
        key = (task["task_group"], task["task_id"])
        assert key not in seen, key
        seen.add(key)
        traces = json.loads((folder / "episode_traces" / f"{key[0]}_{key[1]}.json").read_text())
        successes = [any(episode["success"]) for episode in traces["episodes"]]
        assert len(successes) == task["n_episodes"], key
        assert successes == task["metrics"]["successes"], key
        assert sum(successes) == task["n_success"], key
    assert sum(t["n_episodes"] for t in info["per_task"]) == verification["n_episodes"]
    assert sum(t["n_success"] for t in info["per_task"]) == verification["n_success"]
    with (folder / "gpu.csv").open() as stream:
        rows = list(csv.DictReader(stream, skipinitialspace=True))
    number = lambda value: float(value.split()[0])
    peaks = {key: max(number(row[key]) for row in rows) for key in rows[0] if key != "timestamp"}
    memory = re.search(r"CUDA_MEMORY (\{[^\n]+\})", (folder / "eval.log").read_text())
    summary = {
        "output_dir": str(folder.resolve()),
        "provenance": provenance,
        "pinned_sources": json.loads((folder / "pinned_sources.json").read_text()),
        "overall": {k: v for k, v in info["overall"].items() if "video" not in k},
        "verified_videos": verification["verified_videos"],
        "gpu_telemetry_sample_interval_s": 2,
        "gpu_sampled_peaks_including_loading": peaks,
        "pytorch_memory": json.loads(memory[1]) if memory else None,
        "tasks": [{k: task[k] for k in (
            "task_id", "task_group", "task_description", "n_episodes", "n_success",
            "pc_success", "pc_success_ci95",
        )} for task in info["per_task"]],
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = summarize(args.folder)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["overall"], indent=2))


if __name__ == "__main__":
    main()
