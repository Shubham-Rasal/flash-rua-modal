# FlashRUA on Modal

Training-free inference-systems changes applied to a vision-language model that controls a simulated robot arm, run on a Modal H100.

This repository adapts ideas from CMU L3's FlashCUA inference stack ([blog](https://cmu-l3.github.io/blog/2026/flashcua)) to a Qwen2.5-VL robot controller in `robosuite`. The code here does not fine-tune the model. The five stages change the action format, decoding constraints, prompt and image layout, vLLM server settings, streaming, and a gripper-width guard.

## Verification scope and limitations

Results in this repository are verified only on one simulation task: `robosuite` Panda `Lift`, seeds 0 through 5, six episodes per stage, and 30 episodes across the five ablation stages.

They are not verified on multi-task robotics suites such as LIBERO, CALVIN, or RLBench, and they are not verified on real robot hardware.

Other limits that follow from the recorded runs and the code:

- Stage 1 succeeded on 1 of 6 seeds (16.7%). Stage 2 succeeded on 0 of 6 seeds (0.0%). Those two stages are slower on mean episode time than the baseline, even though their mean VLM wait per action is lower.
- Speedup is the ratio of mean episode time at Stage 0 to mean episode time at that stage. It includes failed episodes.
- The side-by-side video is one successful pair: `Lift` seed 1, Stage 0 versus Stage 4. It is not the six-seed mean.
- `total_wall_clock_s` is recorded VLM wait plus robot motion time. Motion time is simulated control time: each control step adds `dt = 0.05` seconds. It is not a separate stopwatch of physics runtime.
- Estimated USD uses the factor in `modal_bench.py`: `gpu_seconds / 3600 * 3.95`. That is the code's estimate, not a Modal invoice.
- `robot_env.py` also defines a `Stack` task, but the recorded benchmark only ran `Lift`.

## Side-by-side rollout

![Animated side-by-side rollout of baseline Stage 0 and FlashRUA Stage 4 on robosuite Lift seed 1](assets/flashrua_vs_baseline.gif)

The GIF and the MP4 are the same recording: `Lift` seed 1, 1280×720, 30 fps, 9.80 seconds, 294 frames. The left panel is Stage 0, labeled `BASELINE (mini-RUA · BF16 · Sync JSON)`. The right panel is Stage 4, labeled `FLASHRUA (FP8 · N-Gram · Prefix+ROI · Stream)`.

On this seed, both runs succeeded. Stage 0 recorded `total_wall_clock_s = 7.775` (shown as 7.78s), 4 turns, 4 actions, VLM wait 5.525 s, and 528 completion tokens. Stage 4 recorded `total_wall_clock_s = 2.599` (shown as 2.60s), 1 turn, 4 actions, VLM wait 0.199 s, and 56 completion tokens. The finished right panel reads `DONE · 3.0x FASTER (2.60s)`. That 3.0x figure is this seed only: 7.775 / 2.599 ≈ 2.99. The six-seed mean wall-clock speedup of Stage 4 versus Stage 0 is 3.26x.

The full MP4 is [assets/flashrua_vs_baseline_sidebyside.mp4](assets/flashrua_vs_baseline_sidebyside.mp4).

![Six keyframes from the Lift seed 1 side-by-side rollout](assets/rollout_keyframes.png)

Keyframes are video frames 0, 59, 117, 176, 234, and 293, at 0.00s, 1.97s, 3.90s, 5.87s, 7.80s, and 9.77s. At 1.97s the right panel is executing a streamed DSL line and the left panel is still waiting on the VLM. At 3.90s the right panel is already marked done at 2.60s while the left panel is waiting. At 7.80s and 9.77s both panels are marked done.

## Ablation chart

![Ablation chart of mean episode time and mean VLM wait per action across five stages](assets/flashrua_ablation_chart.png)

The chart title is `FlashRUA on Modal H100 Ablation — Qwen2.5-VL-7B on robosuite Lift (6 seeds/stage)`. The left plot stacks mean robot motion time and mean blocked VLM wait. The right plot is mean effective VLM wait per robot action. Labels on the chart are rounded: Stage 0 `13.07s (1.0x)` and `1463 ms`; Stage 1 `23.51s (0.6x)` and `222 ms (6.6x)`; Stage 2 `24.84s (0.5x)` and `149 ms (9.8x)`; Stage 3 `4.68s (2.8x)` and `153 ms (9.6x)`; Stage 4 `4.01s (3.3x)` and `52 ms (28.4x)`. The tables below use the unrounded values from `results/flashrua_metrics_summary.json`.

## Five-stage ablation

Means are over the six `Lift` seeds of that stage. Per-action rate in Hz is `1000 / mean_per_action_latency_ms`, computed from the recorded latency. It is not a separately logged field.

| Stage | Model / precision | Success | Mean TTFT (ms) | Mean decode (ms) | Per-action latency (ms) | Per-action rate (Hz) | VLM wait (s) | Robot motion (s) | Total wall-clock (s) | Speedup vs Stage 0 | Mean prompt tokens | Mean tokens/turn |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (mini-RUA) | `Qwen/Qwen2.5-VL-7B-Instruct`, BF16, prefix caching off | 3/6 (50.0%) | 470.81 | 992.16 | 1462.96 | 0.68 | 10.514 | 2.558 | 13.073 | 1.00 | 4520.6 | 126.5 |
| 1: + Compact DSL & Guided Decoding | `Qwen/Qwen2.5-VL-7B-Instruct`, BF16, prefix caching off | 1/6 (16.7%) | 423.05 | 465.29 | 222.08 | 4.50 | 6.407 | 17.100 | 23.507 | 0.56 | 4177.8 | 56.0 |
| 2: + Prefix Cache & ROI Pruning | `Qwen/Qwen2.5-VL-7B-Instruct`, BF16, prefix caching on | 0/6 (0.0%) | 108.34 | 484.42 | 148.90 | 6.72 | 4.841 | 20.000 | 24.841 | 0.53 | 1402.6 | 56.0 |
| 3: + FP8 & N-Gram Spec Decode | `RedHatAI/Qwen2.5-VL-7B-Instruct-FP8-dynamic`, prefix caching on, n-gram speculative decoding on | 6/6 (100.0%) | 127.93 | 482.94 | 152.72 | 6.55 | 0.806 | 3.875 | 4.681 | 2.79 | 928.8 | 56.0 |
| 4: + Full-Duplex Stream & Proprio Guard | Same FP8 checkpoint and server flags as Stage 3 | 6/6 (100.0%) | 91.95 | 493.94 | 51.50 | 19.42 | 0.278 | 3.733 | 4.011 | 3.26 | 941.2 | 56.0 |

Recorded hardware and server version in the summary: GPU `NVIDIA H100 80GB HBM3`, vLLM `0.8.5.post1`.

### Stage 1 and Stage 2 regressions

Stage 1 success is 16.7% (1 of 6). Mean episode time is 23.507 s, which is 0.56x the Stage 0 mean of 13.073 s. Mean VLM wait fell from 10.514 s to 6.407 s, but mean robot motion time rose from 2.558 s to 17.100 s.

The five failed Stage 1 seeds are 0, 1, 2, 4, and 5. Each of those episodes recorded 8 turns, 32 actions, and `robot_motion_s = 20.0`. In each failed episode, every logged turn repeats the same four-line DSL sequence. The x values in those repeated sequences are `-09`, `-11`, `-09`, `-11`, and `-10` cm. Seed 3 succeeded in 1 turn and 4 actions, with motion time 2.6 s, and its logged output is `m +01 -03 090 g0`, `m +01 -03 082 g0`, `m +01 -03 082 g1`, `m +01 -03 102 g1`.

Stage 2 success is 0.0% (0 of 6). Mean episode time is 24.841 s, which is 0.53x the Stage 0 mean. Mean VLM wait is 4.841 s, and mean robot motion time is 20.000 s.

Seeds 0, 1, 2, 4, and 5 of Stage 2 each recorded 8 turns, 32 actions, and `robot_motion_s = 20.0`. Seed 3 recorded 9 turns, 35 actions, and `robot_motion_s = 20.0`. The logged DSL lines are repeated across turns in these episodes. `max_steps` is 400 and `dt` is 0.05, so 400 × 0.05 = 20.0 s of motion time.

Stage 3 and Stage 4 each succeeded on all six seeds. Their logged DSL x and y values are within a few centimeters of the origin. This README does not assign a cause for the Stage 1 and Stage 2 failures beyond what those logs record.

## Compute and estimated cost

Each group is one vLLM server configuration. GPU seconds are the elapsed time of that Modal H100 function, including server startup, as stored in the group JSON.

| Group | Stages | Prefix caching | FP8 model directory | N-gram speculative decoding | GPU seconds | Estimated USD |
| --- | --- | --- | --- | --- | ---: | ---: |
| `groupA_bf16_nocache` | 0 and 1 | off | no | off | 483.5 | 0.53 |
| `groupB_bf16_cache` | 2 | on | no | off | 444.3 | 0.487 |
| `groupC_fp8_ngram` | 3 and 4 | on | yes | on | 336.7 | 0.369 |
| Total | 0 through 4 | | | | 1264.5 | 1.386 |

`groupA` estimated USD is stored as `0.53`. The other two are stored as `0.487` and `0.369`. The summary totals are `total_gpu_seconds = 1264.5` and `total_est_usd = 1.386`.

Every group JSON records `model_id` as `Qwen/Qwen2.5-VL-7B-Instruct`, including group C. That matches the server flag `--served-model-name`, which is always `MODEL_ID`. Group C sets `server_config.fp8 = true`, and the launcher loads `FP8_MODEL_DIR` when `fp8` is true. The summary separately records `model_fp8 = "RedHatAI/Qwen2.5-VL-7B-Instruct-FP8-dynamic"`.

## What each stage implements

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

## Reproduction

The Modal image pins `vllm==0.8.5.post1`, `qwen-vl-utils==0.0.10`, `robosuite==1.5.1`, `mujoco==3.3.7`, and `transformers==4.51.3`, on `debian_slim` Python 3.11, with GPU `H100`.

`modal_bench.py` mounts the local directory with:

```python
.add_local_dir("/workspace/flash-rua-modal", remote_path="/app")
```

The local entrypoint also writes the summary to `/workspace/flash-rua-modal/flashrua_metrics_summary.json`. A clone in another directory needs those two paths changed to the clone path before `modal run`.

From a directory that matches those paths, with Modal credentials already configured:

```bash
modal run modal_bench.py --mode download
modal run modal_bench.py --mode full_bench
```

`download` fetches `Qwen/Qwen2.5-VL-7B-Instruct` and `RedHatAI/Qwen2.5-VL-7B-Instruct-FP8-dynamic` onto the Modal volume `flash-rua-vol`. `full_bench` runs the three stage groups on `Lift` seeds 0 through 5, writes the summary, and calls `render_artifacts`, which renders the chart and the side-by-side MP4 on CPU.

The default mode, if `--mode` is omitted, is `download_and_smoke`. Other modes in the entrypoint are `smoke`, `smoke_s4`, and `download`.

`render_outputs.py` contains `render_ablation_chart` and `render_side_by_side_video`. The video renderer reads pickled frame timelines. Those pickle files are not included in this repository.

The JSON files under `results/` are the recorded outputs of the benchmark described above.

## Repository layout

```text
agents.py                 Five ablation stages and metric collection
robot_env.py              robosuite Panda wrapper, RGB cube estimate, proprioceptive guard
modal_bench.py            Modal app, vLLM launch flags, benchmark entrypoint
render_outputs.py         Ablation chart and side-by-side video renderer
results/                  Recorded summary and per-group JSON
assets/                   Chart, keyframe grid, GIF, and MP4
LICENSE                   MIT
```

## License

MIT. See [LICENSE](LICENSE).

## Credit

FlashCUA: [https://cmu-l3.github.io/blog/2026/flashcua](https://cmu-l3.github.io/blog/2026/flashcua).
