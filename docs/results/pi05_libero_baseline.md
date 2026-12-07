# PI0.5 / LIBERO-10 local baseline

Completed 2026-10-04 (America/Phoenix): **92/100 successful episodes (92%)**.
95% Wilson interval: **85.0–95.9%**. One seed, 10 tasks × 10 episodes.
All 100 videos were checked for a decodable frame, and every per-episode success
flag was cross-checked against its saved step trace and aggregate counts.

Machine-readable result: [local-baseline-20261004.json](pi05_libero/local-baseline-20261004.json).

## Protocol and resources

- Policy: `lerobot/pi05_libero_finetuned_v044`, the destination of the official
  `lerobot/pi05_libero_finetuned` alias at download time. No training performed.
- Revisions: [pi05-local.json](../../experiments/libero/baselines/pi05-local.json).
- Suite `libero_10`, seed 1000, relative environment actions, fixed initial
  states, hard resets, full default 520-step horizon, 360×360 observations
  resized by the policy to 224×224.
- BF16, batch **5**, one task at a time, asynchronous simulation workers;
  eager inference without compilation. Original checkpoint MEAN_STD normalization,
  two real cameras plus its masked empty camera, 50-step action chunks,
  10 flow-matching inference steps. Memory/RTC extensions disabled.
- NVIDIA GeForce RTX 4090 Laptop GPU, 16,376 MiB VRAM.
- **Sampled total GPU memory peak: 15,836 MiB (15.46 GiB, 96.7% of VRAM)**,
  including rendering and other GPU processes. Two-second sampling may miss
  shorter peaks. PyTorch peak allocated 9.47 GiB, reserved 10.15 GiB.
- Sampled peak GPU utilization 100%, power 98.08 W, temperature 77°C.
  These are peaks, not sustained averages. No OOM occurred.
- Evaluation time **390.2 s (6 min 30 s)** including environment startup and
  episode artifacts, excluding model loading; 3.90 s/episode averaged across
  parallel rollouts. Total including setup/loading: about 7 min 46 s.
- Existing `/home/lab/miniforge3/envs/vla-libero`: torch 2.11.0+cu130,
  transformers 5.5.4, hf-libero 0.1.4, MuJoCo 3.8.1, robosuite 1.4.0.
  Exact dependency versions are archived in the run's `pip-freeze.txt`.

## Per-task results

| ID | Task | Success |
| --- | --- | ---: |
| 0 | Alphabet soup + tomato sauce → basket | 9/10 |
| 1 | Cream cheese + butter → basket | 10/10 |
| 2 | Turn on stove + place moka pot | 8/10 |
| 3 | Black bowl → bottom drawer + close | 10/10 |
| 4 | White mug → left plate; yellow/white mug → right plate | 10/10 |
| 5 | Book → back compartment of caddy | 10/10 |
| 6 | White mug → plate; pudding → right of plate | 10/10 |
| 7 | Alphabet soup + cream cheese → basket | 8/10 |
| 8 | Both moka pots → stove | 9/10 |
| 9 | Yellow/white mug → microwave + close | 8/10 |

All eight failed episodes remain in the results and videos; no reruns replaced
them. Separate smoke tests (2/2 and 5/5 on task 0) are excluded.

## Comparison with the existing SmolVLA baseline

| Local model | LIBERO-10 success | Batch | Reported evaluation time |
| --- | ---: | ---: | ---: |
| SmolVLA (`HuggingFaceVLA/smolvla_libero`) | 39/100 | 1 | ~9668 s |
| PI0.5 (`lerobot/pi05_libero_finetuned_v044`) | 92/100 | 5 | 390.2 s |

Observed success difference: +53 percentage points. Both use 10 episodes per
task and seed 1000, but batch size changes policy sampling and execution paths
differ. These are single-run baselines, not paired trajectories or a controlled
inference-speed comparison. Do not attribute the runtime difference solely to
the model. See [SmolVLA baseline](smolvla_libero_baseline.md).

## How parallelism was selected

Synthetic inference used zero images and dummy tokens, one warmup and three
timed calls; it measured hardware capacity, not task success:

| Batch | Seconds / 50-step chunk | Peak allocated GiB | Peak reserved GiB |
| --- | ---: | ---: | ---: |
| 1 | 0.166 | 8.87 | 9.22 |
| 2 | 0.281 | 9.02 | 9.51 |
| 5 | 0.606 | 9.46 | 10.11 |
| 10 | 1.214 | 10.19 | 11.35 |

Full task-0 smoke runs measured 16.78 s for 2 episodes at batch 2 and 27.61 s
for 5 episodes at batch 5. Different episode counts make this an approximate
throughput comparison. Batch 5 used nearly all VRAM with EGL rendering;
batch 10 was therefore not attempted with real environments.
Raw measurements: `out/libero/pi05/vanilla/setup/`.

## Artifacts and reproduction

Run directory: `out/libero/pi05/vanilla/libero10-full-b5-20261004/`.
Includes `eval_info.json`, `verification.json`, 100 task-labelled videos,
10 step-trace JSON files and trajectory plots, GPU telemetry, dependency
versions, exact command, pinned sources and copies/hashes of relevant source
files and configuration. Runtime artifacts remain outside Git.

`eval_pi05.py` uses the vendored key conversion followed by strict weight
loading, propagating errors rather than allowing the upstream loader to return
a model without loaded weights. All 813 state-dict entries (after tied-embedding
key conversion) loaded successfully. Inference and the LIBERO evaluator are
unchanged.

```bash
# Preparation requires HF authentication with access to the PaliGemma tokenizer.
/home/lab/miniforge3/envs/vla-libero/bin/python -m experiments.libero.prepare_pi05
# Fresh timestamped output directory; defaults to batch 5 and 100 episodes.
bash experiments/libero/run_libero10_pi05.sh
# Replace DIR with the new output directory:
/home/lab/miniforge3/envs/vla-libero/bin/python -m research.evaluation.verify_eval DIR 100
/home/lab/miniforge3/envs/vla-libero/bin/python -m experiments.libero.summarize_pi05 DIR --output SUMMARY.json
```

The tokenizer is prepared offline; no authentication is needed during rollouts.
For another GPU, remeasure batch size and renderer memory before a full run.
