# FlashRUA on Modal

FlashRUA applies inference-systems optimizations to vision-language models that control simulated robot arms on Modal H100 GPUs. Its main inspiration is [FlashCUA](https://cmu-l3.github.io/blog/2026/flashcua) by Pranjal Aggarwal and Sean Welleck, adapted here from computer-use agents to robot-use agents.

> **Not the same project as the arXiv paper named "FlashRUA".** [arXiv 2612.13580](https://arxiv.org/abs/2612.13580) by Lin Yao is a separate paper with the same name. This repository is not an implementation of that paper.

## Overview

The repository contains two experiments:

1. **robosuite Lift, without training.** A five-stage ablation of Qwen2.5-VL-7B-Instruct. The stages change the action format, decoding constraints, prompt and image layout, vLLM server settings, streaming, and a gripper-width guard.
2. **LIBERO-Spatial, with a trained policy.** Inkling-2-Mini fine-tuned with LoRA on Tinker, comparing synchronous decoding with FlashRUA streaming using the same merged checkpoint.

| Experiment | Configuration | Success | Mean episode time (s) | Speedup | Effective VLM wait per action |
| --- | --- | ---: | ---: | ---: | ---: |
| robosuite Lift | Stage 0 baseline | 3/6 | 13.073 | 1.00× | 1462.96 ms (0.68 Hz) |
| robosuite Lift | Stage 4 FlashRUA | 6/6 | 4.011 | 3.26× | 51.50 ms (19.42 Hz) |
| LIBERO-Spatial | Sync baseline | 17/20 | 51.68 | 1.00× | 396.4 ms (2.52 Hz) |
| LIBERO-Spatial | FlashRUA | 20/20 | 24.42 | 2.12× | 181.0 ms (5.52 Hz) |

Estimated H100 cost, using $3.95 per GPU-hour rather than a Modal invoice, was $1.386 for the robosuite ablation and $2.34 for the final LIBERO benchmark. The recorded Tinker training cost was $0. Neither experiment was run on real robot hardware.

## robosuite Lift ablation

This experiment does not fine-tune the model. The separate LIBERO experiment below uses a Tinker-trained Inkling-2-Mini policy.

### Verification scope and limitations

This robosuite experiment covers only one simulation task: `robosuite` Panda `Lift`, seeds 0 through 5, six episodes per stage, and 30 episodes across the five ablation stages.

This robosuite configuration was not verified on multi-task robotics suites such as LIBERO, CALVIN, or RLBench, and it was not verified on real robot hardware.

Other limits that follow from the recorded runs and the code:

- Stage 1 succeeded on 1 of 6 seeds (16.7%). Stage 2 succeeded on 0 of 6 seeds (0.0%). Those two stages are slower on mean episode time than the baseline, even though their mean VLM wait per action is lower.
- Speedup is the ratio of mean episode time at Stage 0 to mean episode time at that stage. It includes failed episodes.
- The side-by-side video is one successful pair: `Lift` seed 1, Stage 0 versus Stage 4. It is not the six-seed mean.
- `total_wall_clock_s` is recorded VLM wait plus robot motion time. Motion time is simulated control time: each control step adds `dt = 0.05` seconds. It is not a separate stopwatch of physics runtime.
- Estimated USD uses the factor in `modal_bench.py`: `gpu_seconds / 3600 * 3.95`. That is the code's estimate, not a Modal invoice.
- `robot_env.py` also defines a `Stack` task, but the recorded benchmark only ran `Lift`.

### Side-by-side rollout

![Animated side-by-side rollout of baseline Stage 0 and FlashRUA Stage 4 on robosuite Lift seed 1](assets/flashrua_vs_baseline.gif)

The GIF and the MP4 are the same recording: `Lift` seed 1, 1280×720, 30 fps, 9.80 seconds, 294 frames. The left panel is Stage 0, labeled `BASELINE (mini-RUA · BF16 · Sync JSON)`. The right panel is Stage 4, labeled `FLASHRUA (FP8 · N-Gram · Prefix+ROI · Stream)`.

On this seed, both runs succeeded. Stage 0 recorded `total_wall_clock_s = 7.775` (shown as 7.78s), 4 turns, 4 actions, VLM wait 5.525 s, and 528 completion tokens. Stage 4 recorded `total_wall_clock_s = 2.599` (shown as 2.60s), 1 turn, 4 actions, VLM wait 0.199 s, and 56 completion tokens. The finished right panel reads `DONE · 3.0x FASTER (2.60s)`. That 3.0x figure is this seed only: 7.775 / 2.599 ≈ 2.99. The six-seed mean wall-clock speedup of Stage 4 versus Stage 0 is 3.26x.

The full MP4 is [assets/flashrua_vs_baseline_sidebyside.mp4](assets/flashrua_vs_baseline_sidebyside.mp4).

![Six keyframes from the Lift seed 1 side-by-side rollout](assets/rollout_keyframes.png)

Keyframes are video frames 0, 59, 117, 176, 234, and 293, at 0.00s, 1.97s, 3.90s, 5.87s, 7.80s, and 9.77s. At 1.97s the right panel is executing a streamed DSL line and the left panel is still waiting on the VLM. At 3.90s the right panel is already marked done at 2.60s while the left panel is waiting. At 7.80s and 9.77s both panels are marked done.

### Ablation chart

![Ablation chart of mean episode time and mean VLM wait per action across five stages](assets/flashrua_ablation_chart.png)

The chart title is `FlashRUA on Modal H100 Ablation — Qwen2.5-VL-7B on robosuite Lift (6 seeds/stage)`. The left plot stacks mean robot motion time and mean blocked VLM wait. The right plot is mean effective VLM wait per robot action. Labels on the chart are rounded: Stage 0 `13.07s (1.0x)` and `1463 ms`; Stage 1 `23.51s (0.6x)` and `222 ms (6.6x)`; Stage 2 `24.84s (0.5x)` and `149 ms (9.8x)`; Stage 3 `4.68s (2.8x)` and `153 ms (9.6x)`; Stage 4 `4.01s (3.3x)` and `52 ms (28.4x)`. The tables below use the unrounded values from `results/flashrua_metrics_summary.json`.

### Five-stage ablation

Means are over the six `Lift` seeds of that stage. Per-action rate in Hz is `1000 / mean_per_action_latency_ms`, computed from the recorded latency. It is not a separately logged field.

| Stage | Model / precision | Success | Mean TTFT (ms) | Mean decode (ms) | Per-action latency (ms) | Per-action rate (Hz) | VLM wait (s) | Robot motion (s) | Total wall-clock (s) | Speedup vs Stage 0 | Mean prompt tokens | Mean tokens/turn |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (mini-RUA) | `Qwen/Qwen2.5-VL-7B-Instruct`, BF16, prefix caching off | 3/6 (50.0%) | 470.81 | 992.16 | 1462.96 | 0.68 | 10.514 | 2.558 | 13.073 | 1.00 | 4520.6 | 126.5 |
| 1: + Compact DSL & Guided Decoding | `Qwen/Qwen2.5-VL-7B-Instruct`, BF16, prefix caching off | 1/6 (16.7%) | 423.05 | 465.29 | 222.08 | 4.50 | 6.407 | 17.100 | 23.507 | 0.56 | 4177.8 | 56.0 |
| 2: + Prefix Cache & ROI Pruning | `Qwen/Qwen2.5-VL-7B-Instruct`, BF16, prefix caching on | 0/6 (0.0%) | 108.34 | 484.42 | 148.90 | 6.72 | 4.841 | 20.000 | 24.841 | 0.53 | 1402.6 | 56.0 |
| 3: + FP8 & N-Gram Spec Decode | `RedHatAI/Qwen2.5-VL-7B-Instruct-FP8-dynamic`, prefix caching on, n-gram speculative decoding on | 6/6 (100.0%) | 127.93 | 482.94 | 152.72 | 6.55 | 0.806 | 3.875 | 4.681 | 2.79 | 928.8 | 56.0 |
| 4: + Full-Duplex Stream & Proprio Guard | Same FP8 checkpoint and server flags as Stage 3 | 6/6 (100.0%) | 91.95 | 493.94 | 51.50 | 19.42 | 0.278 | 3.733 | 4.011 | 3.26 | 941.2 | 56.0 |

Recorded hardware and server version in the summary: GPU `NVIDIA H100 80GB HBM3`, vLLM `0.8.5.post1`.

#### Stage 1 and Stage 2 regressions

Stage 1 success is 16.7% (1 of 6). Mean episode time is 23.507 s, which is 0.56x the Stage 0 mean of 13.073 s. Mean VLM wait fell from 10.514 s to 6.407 s, but mean robot motion time rose from 2.558 s to 17.100 s.

The five failed Stage 1 seeds are 0, 1, 2, 4, and 5. Each of those episodes recorded 8 turns, 32 actions, and `robot_motion_s = 20.0`. In each failed episode, every logged turn repeats the same four-line DSL sequence. The x values in those repeated sequences are `-09`, `-11`, `-09`, `-11`, and `-10` cm. Seed 3 succeeded in 1 turn and 4 actions, with motion time 2.6 s, and its logged output is `m +01 -03 090 g0`, `m +01 -03 082 g0`, `m +01 -03 082 g1`, `m +01 -03 102 g1`.

Stage 2 success is 0.0% (0 of 6). Mean episode time is 24.841 s, which is 0.53x the Stage 0 mean. Mean VLM wait is 4.841 s, and mean robot motion time is 20.000 s.

Seeds 0, 1, 2, 4, and 5 of Stage 2 each recorded 8 turns, 32 actions, and `robot_motion_s = 20.0`. Seed 3 recorded 9 turns, 35 actions, and `robot_motion_s = 20.0`. The logged DSL lines are repeated across turns in these episodes. `max_steps` is 400 and `dt` is 0.05, so 400 × 0.05 = 20.0 s of motion time.

Stage 3 and Stage 4 each succeeded on all six seeds. Their logged DSL x and y values are within a few centimeters of the origin. This README does not assign a cause for the Stage 1 and Stage 2 failures beyond what those logs record.

### Compute and estimated cost

Each group is one vLLM server configuration. GPU seconds are the elapsed time of that Modal H100 function, including server startup, as stored in the group JSON.

| Group | Stages | Prefix caching | FP8 model directory | N-gram speculative decoding | GPU seconds | Estimated USD |
| --- | --- | --- | --- | --- | ---: | ---: |
| `groupA_bf16_nocache` | 0 and 1 | off | no | off | 483.5 | 0.53 |
| `groupB_bf16_cache` | 2 | on | no | off | 444.3 | 0.487 |
| `groupC_fp8_ngram` | 3 and 4 | on | yes | on | 336.7 | 0.369 |
| Total | 0 through 4 | | | | 1264.5 | 1.386 |

`groupA` estimated USD is stored as `0.53`. The other two are stored as `0.487` and `0.369`. The summary totals are `total_gpu_seconds = 1264.5` and `total_est_usd = 1.386`.

Every group JSON records `model_id` as `Qwen/Qwen2.5-VL-7B-Instruct`, including group C. That matches the server flag `--served-model-name`, which is always `MODEL_ID`. Group C sets `server_config.fp8 = true`, and the launcher loads `FP8_MODEL_DIR` when `fp8` is true. The summary separately records `model_fp8 = "RedHatAI/Qwen2.5-VL-7B-Instruct-FP8-dynamic"`.

### What each stage implements

Shared setup, from `robot_env.py` and `agents.py`:

- Environment: `robosuite` `Lift`, robot `Panda`, controller `BASIC`, control frequency 20 Hz, cameras `agentview` and `robot0_eye_in_hand`.
- Success is `self.env._check_success()`.
- Object observations are disabled (`use_object_obs=False`). The cube position hint `red_rgb_xy` comes from a red-pixel mask and a camera raycast onto the plane `z = 0.825`.
- Holding, as shown to the model, is true only when grip is closed and finger width is between 0.020 m and 0.068 m.
- Decoding uses `temperature=0.0` and streaming responses, with usage included.
- Stage 0 allows `max_tokens=320`. Stages 1 through 4 allow `max_tokens=56`. Every logged completion in Stages 1 through 4 has 56 completion tokens.
- An episode stops at success, at a finish command, at `max_turns=10`, or when `robot.steps >= robot.max_steps` (`max_steps=400`).

**Stage 0 — Baseline (mini-RUA).** The model receives the longer system prompt, writes Observation and Thought text, and returns one JSON move. Each turn sends the front image as a 672×672 PNG and the wrist image as a 512×512 PNG. The client waits for the full response before executing that one action. The request keeps the latest six user turns and replaces images on older user turns with the text `(earlier images dropped)`.

**Stage 1 — Compact DSL and guided decoding.** The model is switched to the shorter DSL prompt. It may emit 1 to 4 lines of the form `m +XX +YY ZZZ g0` or `f`. `extra_body["guided_regex"]` is set to `DSL_GUIDED_REGEX`. Actions are still executed only after the full response arrives. Image sizes are the same as Stage 0. The vLLM server is the same BF16 server as Stage 0, with prefix caching disabled.

**Stage 2 — Prefix cache and ROI pruning.** The agent uses the prefix-and-ROI message layout. The first turn pins the initial user message, with front PNG resized to 512 and wrist PNG resized to 224. Later turns send a compact history of up to the last 6 lines plus ROI crops: front crop centered at `(0.50, 0.56)` with `crop_frac=0.52`, wrist crop centered at `(0.50, 0.55)` with `crop_frac=0.80`, both resized to 224 and encoded as JPEG quality 85. The server is started with `--enable-prefix-caching`, `--max-model-len 6144`, and `--limit-mm-per-prompt image=4`. Without prefix caching, those limits are 12288 and `image=16`.

**Stage 3 — FP8 and n-gram speculative decoding.** The agent logic is the same as Stage 2: DSL, guided regex, prefix-and-ROI layout, and no streaming execution. The server loads `RedHatAI/Qwen2.5-VL-7B-Instruct-FP8-dynamic`. The `fp8` branch in `_start_vllm` does not add a quantization flag; the comment says the FP8 checkpoint is loaded directly from `FP8_MODEL_DIR`. The launch command still passes `--dtype bfloat16`. N-gram speculative decoding is passed as `--speculative-config` with `method=ngram`, `num_speculative_tokens=5`, `prompt_lookup_max=4`, and `prompt_lookup_min=2`. Prefix caching stays enabled.

**Stage 4 — Full-duplex stream and proprioceptive guard.** The server configuration is the same as Stage 3. A reader thread pushes each completed output line onto a queue as it arrives, and the robot executes that line while later tokens are still being generated. Effective wait for a line is the arrival time minus robot time already spent in that turn, floored at zero. When the proprioceptive guard is on, a close-gripper action can record `grasp_confirmed`, `grasp_confirmed_early`, `missed_grasp_abort`, or `stall_early_exit`. A `missed_grasp_abort` stops the rest of that streamed queue. Gripper settling uses 8 steps with the guard and 12 without it. The idle-stall exit uses 5 idle steps with the guard and 8 without it.

## LIBERO-Spatial with Tinker-trained Inkling-2-Mini

### Setup

- **Model and training:** [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), trained through the free Tinker variant `thinkingmachines/Inkling-2-Mini:peft:65536:free`. Supervised LoRA fine-tuning used rank 16 and alpha 32, learning rate 5.4e-4 with a linear schedule, and batch size 256.
- **Data:** the LIBERO-Spatial portion of [physical-intelligence/libero](https://huggingface.co/datasets/physical-intelligence/libero), split into 410 training episodes and 22 validation episodes.
- **Training run:** 3 epochs, 588 steps, 51,697,905 trained tokens, recorded cost $0. Validation loss was lowest among the logged evaluations at step 150 (1.262) and rose to 1.815 at step 550.
- **Evaluated checkpoint:** the end of epoch 1 (step 196). Both modes used the same merged model, `models/Inkling-2-Mini-libero-ep1-bf16`, in which the expert weights are stored as BF16.
- **Inputs and outputs:** each call sends a 256×256 third-person image, a 256×256 wrist image, and the task instruction, with no robot state and no history. The model writes 8 actions, each with 7 dimensions encoded as integers from 0 to 999 (56 integers in total). Reasoning is disabled.
- **Serving:** one Modal H100 running vLLM, with the patch in [`libero/patch_vllm_bf16_experts.py`](libero/patch_vllm_bf16_experts.py) to support BF16 experts.

### Protocol

The decoding protocol follows [kratikl/Inkling-MuJoCo](https://huggingface.co/kratikl/Inkling-MuJoCo): median of 16 samples at T=1.0, executing 4 of 8 actions.

- Both modes request 16 samples per call at temperature 1.0, with up to 160 tokens per sample.
- Each motion value is the lower median across samples. The gripper command is decided by majority vote; a tie keeps the current command.
- After executing the first 4 of the 8 predicted actions, the model is queried again. If the first action has no usable prediction, the robot holds its position.
- **Sync baseline:** non-streaming request with prefix caching disabled. The robot waits for the full response and uses only complete samples.
- **FlashRUA:** streaming request with prefix caching enabled. The robot executes each median-decoded action as soon as it is available from the streamed samples. After the fourth action, or when the episode ends, it cancels the remaining generation.
- Both modes ran tasks 0–9, trials 0 and 1, from the same LIBERO initial states, with environment seed 0. Each episode began with 10 settling steps and ended on success or after 220 control steps.

Because FlashRUA can decode an action before a sample finishes, a sample that later proves incomplete can still contribute to an early streamed action. The synchronous baseline discards incomplete samples. The two modes therefore differ in decoder details as well as in streaming and prefix caching.

### Results

Source: [`libero/results/v2_full/summary_metrics.json`](libero/results/v2_full/summary_metrics.json) and [`libero/results/v2_full/episodes.json`](libero/results/v2_full/episodes.json).

| Metric | Sync baseline | FlashRUA |
| --- | ---: | ---: |
| Success | 17/20 (85%) | 20/20 (100%) |
| Mean episode time (s) | 51.68 | 24.42 |
| Speedup by mean episode time | 1.00× | 2.12× |
| Mean blocked VLM wait per episode (s) | 45.87 | 18.76 |
| Effective VLM wait per action (ms) | 396.4 | 181.0 |
| Effective rate from VLM wait (Hz) | 2.52 | 5.52 |
| Mean time to first token (ms), call-weighted | 1568.1 | 124.7 |
| Mean full-call time (ms), call-weighted | 1568.1 | 792.3 |
| Control steps | 2314 | 2073 |
| VLM calls | 585 | 526 |
| Valid VLM calls | 585 | 509 |

LIBERO episode time is measured elapsed time, including failed episodes. Effective VLM wait per action is total blocked VLM wait divided by total control steps; the Hz value is its inverse, not the overall control rate. The synchronous baseline is non-streaming, so its recorded time to first token equals the full call duration. For FlashRUA, time to first token is the arrival of the first content token. FlashRUA's full-call time runs until the stream is canceled and includes robot execution.

The benchmark function ran for 2,129.5 GPU-seconds, an estimated $2.34 at $3.95 per hour. This covers both modes, warmups, and the separate video recording passes.

### Media

![Comparison chart for the synchronous baseline and FlashRUA on LIBERO-Spatial](libero/assets/tinker_libero_comparison_chart.png)

[Side-by-side video](libero/assets/tinker_libero_vs_baseline_sidebyside.mp4): Task 0, Trial 1, "pick up the black bowl between the plate and the ramekin and place it on the plate", played at 3× speed.

![Keyframes from the LIBERO-Spatial Task 0 Trial 1 side-by-side recording](libero/assets/tinker_libero_keyframes.png)

The video is one episode, Task 0 Trial 1, recorded in a separate pass after the benchmark episodes. Both modes succeeded in that recording. The synchronous baseline finished in 42.86 s and FlashRUA in 23.91 s. These times differ from the corresponding Task 0 Trial 1 episodes in the benchmark metrics.

### Merging with re-quantized NVFP4 experts versus BF16 experts

An earlier merge added the LoRA updates and then re-quantized the expert weights to NVFP4 and MXFP8. The later merge dequantized the experts, added the LoRA updates, and stored the experts as BF16 without re-quantizing them.

The merged model with re-quantized NVFP4 experts scored 0 in closed loop, while keeping experts in BF16 restored accuracy close to direct Tinker sampling. This is supported by the following diagnostics; the saved direct Tinker and BF16 frame measurements are for different checkpoints.

Frame diagnostic: 14 frames from demonstration episode 1272, with 16 samples per frame. Error is the mean absolute difference, in action bins, between the median prediction and the demonstration over the first 4 actions and 6 motion dimensions. Lower is better. This demonstration was part of the training split.

| Checkpoint | Direct Tinker sampling | Merged vLLM, re-quantized experts | Merged vLLM, BF16 experts |
| --- | ---: | ---: | ---: |
| Epoch 1 | not reported | 75.7 | 43.4 |
| Final (epoch 3) | 35.7 | 54.25 | not reported |

Closed-loop diagnostics on tasks 0–9, trial 0, using the median decoder:

| Configuration | Success |
| --- | ---: |
| Direct Tinker sampling, epoch 1 | 10/10 |
| Direct Tinker sampling, epoch 2 | 10/10 |
| Direct Tinker sampling, final (epoch 3) | 9/10 |
| Merged vLLM, re-quantized experts, epoch 1, synchronous | 0/10 |

With BF16 experts, the later 20-episode epoch-1 benchmark reported above scored 17/20 synchronously and 20/20 with FlashRUA. The data are in [`libero/results/diagnostics/`](libero/results/diagnostics/).

### Earlier zero-shot and epoch-3 tests

- **Untrained Qwen2.5-VL-7B-Instruct:** in an earlier LIBERO-Spatial test, the baseline scored 0/20 in synchronous mode. The FlashRUA mode, using the RedHatAI FP8 checkpoint of Qwen2.5-VL-7B-Instruct, also scored 0/20. This test used the robosuite-style prompting and actions, with a limit of 300 steps, rather than the trained Inkling protocol.
- **Epoch-3 Inkling-2-Mini:** the final training checkpoint, merged with re-quantized experts, scored 0/20 in synchronous mode and 0/20 with FlashRUA in an earlier run that used temperature 0.0. Direct Tinker sampling of the same checkpoint later scored 9/10 on the diagnostic tasks above.

These earlier results are summarized in [`libero/results/diagnostics/earlier_runs.json`](libero/results/diagnostics/earlier_runs.json).

### Caveats

- The evaluation covers only LIBERO-Spatial, whose tasks all involve picking up a black bowl. Other LIBERO suites and real robots were not tested.
- There are only 2 trials per task, 20 episodes per mode. The difference in success is three episodes.
- The video is one episode, Task 0 Trial 1, from a separate recording pass.
- LIBERO is known to be saturating. Standard LIBERO scores can be high while performance drops under perturbations; see [LIBERO-PRO](https://arxiv.org/abs/2510.03827). This experiment did not test such perturbations.
- The comparison does not isolate how much of the speedup comes from streaming versus prefix caching.
- The LIBERO container uses `vllm/vllm-openai:nightly` and several unpinned packages. The BF16 expert patch depends on specific vLLM source code and may fail on a later image.

## How to run

Install the local Modal client and configure Modal credentials:

```bash
pip install modal
modal setup
```

Both benchmarks store models and artifacts in the Modal volume `flash-rua-vol` and use paid GPU compute.

### robosuite Lift

Run from the repository root. The Modal image pins `vllm==0.8.5.post1`, `qwen-vl-utils==0.0.10`, `robosuite==1.5.1`, `mujoco==3.3.7`, and `transformers==4.51.3`, on `debian_slim` Python 3.11, with GPU `H100`.

```bash
modal run modal_bench.py --mode download
modal run modal_bench.py --mode full_bench
```

`modal_bench.py` mounts its own directory at `/app` in the container.

`download` fetches `Qwen/Qwen2.5-VL-7B-Instruct` and `RedHatAI/Qwen2.5-VL-7B-Instruct-FP8-dynamic` onto the Modal volume `flash-rua-vol`. `full_bench` runs the three stage groups on `Lift` seeds 0 through 5, writes `flashrua_metrics_summary.json` in the repository root, and calls `render_artifacts`, which renders the chart and the side-by-side MP4 on CPU.

The default mode, if `--mode` is omitted, is `download_and_smoke`. Other modes in the entrypoint are `smoke`, `smoke_s4`, and `download`.

`render_outputs.py` contains `render_ablation_chart` and `render_side_by_side_video`. The video renderer reads pickled frame timelines. Those pickle files are not included in this repository.

The JSON files under `results/` are the recorded outputs of the benchmark described above.

### LIBERO-Spatial

Use a separate Python environment from the robosuite setup for local training and rendering:

```bash
pip install huggingface_hub numpy pyarrow pillow chz tinker tinker-cookbook tml-renderers safetensors matplotlib imageio imageio-ffmpeg
cd libero
```

Configure Tinker credentials as required by the Tinker SDK. The training script refuses to run unless its model identifier ends in `:free`; availability of that free tier may change.

```bash
# 1. Download the LIBERO-Spatial demonstrations and train.
python download_spatial.py
python train_tinker.py --name spatial_lora

# 2. Export the epoch-1 sampler checkpoint.
# Copy its sampler_path from runs/spatial_lora/checkpoints.jsonl.
python export_adapter.py --tinker-path "TINKER_SAMPLER_PATH" --out-name ep1

# 3. Put the base model and adapter on the Modal volume (from the libero/ directory).
hf download thinkingmachines/Inkling-2-Mini --local-dir ../Inkling-2-Mini
modal volume create flash-rua-vol   # skip if the volume already exists
modal volume put flash-rua-vol ../Inkling-2-Mini models/Inkling-2-Mini
modal volume put flash-rua-vol checkpoints/ep1/peft adapters/spatial_lora_ep1/peft

# 4. Merge without re-quantizing the experts, then run both modes.
modal run modal_bench_v2.py \
  --merge-from adapters/spatial_lora_ep1/peft \
  --merge-bf16 \
  --model-rel-path models/Inkling-2-Mini-libero-ep1-bf16 \
  --run-tag repro_ep1
```

Replace `TINKER_SAMPLER_PATH` with your own checkpoint path. To benchmark an existing merged model, omit `--merge-from` and `--merge-bf16`. If `--merge-from` is given without `--merge-bf16`, the benchmark uses the earlier merger, which re-quantizes experts to NVFP4 and MXFP8. Merging replaces any existing model at the destination path on the volume.

The local entrypoint defaults to `--model-rel-path models/Inkling-2-Mini-libero-final` and `--run-tag v2_full`. Choose a different run tag, as above, to avoid overwriting the included benchmark `episodes.json`. Use `--no-record` to skip video recording.

To regenerate the chart, video, and summary, download the recorded frames from the volume into the result directory:

```bash
modal volume get flash-rua-vol libero_tinker_results/repro_ep1/recorded_videos.pkl results/repro_ep1/recorded_videos.pkl
python render_v2_full.py results/repro_ep1
```

The renderer also reads `runs/spatial_lora/metrics.jsonl` and `runs/spatial_lora/config.json`. The training logs, dataset, model weights, and pickled video frames from the original run are not included.

By default, LIBERO data, runs, checkpoints, and results are under the `libero/` directory itself. Set `FLASH_RUA_LIBERO_DIR` to use another directory for those files. Mounted Python code always comes from the directory containing the scripts.

To recompute the diagnostic frame errors, run from the repository root:

```bash
python libero/results/diagnostics/binerr.py libero/results/diagnostics/vllm_frames_*.json
```

## Base ideas, references & inspiration

### Primary inspiration: FlashCUA

[FlashCUA](https://x.com/PranjalAggarw16/status/2135423674891039100), by Pranjal Aggarwal and Sean Welleck at Carnegie Mellon University, is a training-free systems stack that turns open vision-language models into real-time computer-use agents, with support for running on Modal. This repository adapts that approach to robot-use agents.

- [Announcement on X](https://x.com/PranjalAggarw16/status/2135423674891039100)
- [Technical blog: Turning Open-Source VLMs into Real-Time Computer-Use](https://cmu-l3.github.io/blog/2026/flashcua)
- [FlashCUA source code](https://github.com/Pranjal2041/FlashCUA)

### Related work

- [FlashRobo, arXiv 2612.36461](https://arxiv.org/abs/2612.36461): speeds up open VLM robot policies through post-training for efficient reasoning, a draft model for multi-token prediction, and a decoding megakernel.
- [StreamRUA, arXiv 2612.26902](https://arxiv.org/abs/2612.26902): a training-free runtime that executes single-line robot actions as they stream in and aborts queued actions when local checks detect faults or changes.
- [TurboRUA](https://littleor.github.io/TurboRUA/): trains a 4B tool-free robot-use VLM with supervised fine-tuning, reinforcement learning, and test-time context management.
- [FastRUA: Getting Robot-Use Agents to Run in Real Time](https://fastrua.ai/blog/2026-11-realtime-rua/): reduces robot-agent latency by cutting the number of requests, shortening context, making tools faster, and overlapping planning with motion.
- [Physical Intelligence on Modal: Real-time inference for robots](https://modal.com/customers/physical-intelligence-runs-real-time-remote-inference-for-robotic-control-on-modal): describes low-latency remote inference on Modal for controlling Physical Intelligence's robots.
- [kratikl/Inkling-MuJoCo](https://huggingface.co/kratikl/Inkling-MuJoCo): a Tinker-trained LoRA adapter for Inkling-2-Mini on LIBERO, and the source of the action format and median-decoding protocol used in the LIBERO experiment here.

> The paper [arXiv 2612.13580, "FlashRUA: Slow-Early, Fast-Late Robot-Use Agents via Amortized Action Queues, Quick Preemption, and Queue-Level RL"](https://arxiv.org/abs/2612.13580), by Lin Yao, is a separate work. This repository is not an implementation of that paper.

### Techniques and their sources

The table links each technique to similar or underlying ideas described on the cited pages. FlashCUA is the primary inspiration; related work is listed for context.

| FlashRUA technique | Source idea |
| --- | --- |
| robosuite compact action DSL, replacing longer JSON output | FlashCUA's compact RIL action language, which removes wrapper syntax from actions. |
| robosuite execution of each completed output line, and LIBERO execution of each streamed median action | FlashCUA streams action execution before the full response is generated. StreamRUA likewise starts line-based robot actions when a newline arrives. |
| robosuite FP8 checkpoint | Reduced-precision weights to lower memory traffic, as in FlashCUA. FlashCUA uses NVFP4 experts with FP8 attention; the robosuite experiment uses the RedHatAI FP8 checkpoint. |
| robosuite n-gram speculative decoding | FlashCUA's use of speculative decoding, implemented here with [vLLM n-gram speculation](https://github.com/vllm-project/vllm/blob/main/docs/features/speculative_decoding/n_gram.md). FlashCUA describes MTP and DFlash2 drafters. |
| robosuite smaller images and region-of-interest crops | Related to FlashCUA's reduction of visual input: it transmits changed screen regions and resizes older screenshots when compacting context. |
| robosuite gripper and proprioceptive guard, which aborts the remaining streamed actions after a missed grasp | Comparable to StreamRUA's local checks, which abort an active stream on proprioceptive faults. |
| Prefix caching in both experiments | [vLLM automatic prefix caching](https://github.com/vllm-project/vllm/blob/main/docs/features/automatic_prefix_caching.md), which reuses KV cache for shared prompt prefixes. FlashCUA also prefills compacted context ahead of time. |
| robosuite guided decoding | [vLLM structured outputs](https://github.com/vllm-project/vllm/blob/main/docs/features/structured_outputs.md), restricting generation to the action grammar. |
| LIBERO action encoding and median of 16 samples at T=1.0, executing 4 of 8 | [kratikl/Inkling-MuJoCo](https://huggingface.co/kratikl/Inkling-MuJoCo), which documents the same median decoder. |
| Serving inference on Modal GPUs | FlashCUA supports Modal deployments; Physical Intelligence's Modal case study describes remote real-time robot inference. |

### Tools, models, and data

- [Tinker](https://thinkingmachines.ai/tinker/): Thinking Machines Lab's training infrastructure, used to fine-tune the LIBERO policy.
- [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini): Thinking Machines Lab's open-weight multimodal model, distributed in mixed NVFP4 and MXFP8 precision.
- [LIBERO repository](https://github.com/Lifelong-Robot-Learning/LIBERO) and [LIBERO paper](https://arxiv.org/abs/2306.03310): benchmark for knowledge transfer in multitask and lifelong robot learning.
- [physical-intelligence/libero dataset](https://huggingface.co/datasets/physical-intelligence/libero): four LIBERO datasets converted to LeRobot format, licensed CC-BY 4.0.
- [robosuite](https://github.com/ARISE-Initiative/robosuite): modular simulation framework and benchmark for robot learning.
- [MuJoCo](https://github.com/google-deepmind/mujoco): general-purpose physics engine.
- [vLLM](https://github.com/vllm-project/vllm): inference and serving library.
- [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct): vision-language model used for the robosuite ablation and the earlier zero-shot LIBERO test.
- [RedHatAI/Qwen2.5-VL-7B-Instruct-FP8-dynamic](https://huggingface.co/RedHatAI/Qwen2.5-VL-7B-Instruct-FP8-dynamic): FP8-quantized Qwen2.5-VL-7B-Instruct checkpoint.
- [Modal](https://modal.com/): cloud infrastructure used to run the benchmarks.

## Repository layout

```text
agents.py                 robosuite ablation stages and metric collection
robot_env.py              robosuite Panda wrapper, RGB cube estimate, proprioceptive guard
modal_bench.py            Modal app and robosuite benchmark entrypoint
render_outputs.py         robosuite chart and side-by-side video renderer
results/                  Recorded robosuite summary and per-group JSON
assets/                   robosuite chart, keyframe grid, GIF, and MP4
libero/                   LIBERO data download, Tinker training, merging, benchmark, results, and media
LICENSE                   MIT
```

## License

MIT. See [LICENSE](LICENSE). Third-party models, datasets, and software remain under their own licenses.
