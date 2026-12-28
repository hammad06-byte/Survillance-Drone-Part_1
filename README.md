# Quadcopter surveillance

## Review

The supplied specification describes an earlier implementation, but its code section is a placeholder. The project contained the trained `best.pt`. The reported issues suggest four priorities.

1. Move YOLO, SIFT and keyframe search off the live display thread. Full searches on the display thread can create large latency spikes.
2. Gate comparisons on verified registration and field of view. Raw image positions shift when the drone moves. A forced OLD/NEW answer during poor alignment creates false alerts.
3. Require repeated NEW observations on a track. Allow neighboring baseline detections to cover keyframe misses and reserve each baseline identity for a single live object.
4. Resolve class IDs from the supplied model. People get a neutral label and live count. Keep a dated snapshot and event record for each confirmed NEW vehicle or bag.

## Architecture

```mermaid
flowchart LR
    R[Day 1 baseline video] --> I[SIFT keyframes and vehicle/bag inventory]
    C[Thread 1 USB capture and reconnect] --> F[Latest frame]
    F --> P[Thread 2 YOLO, registration, matching and voting]
    I --> P
    P --> O[Latest result]
    F --> D[Main thread optical flow, overlay and timed MP4]
    O --> D
    P --> A[Alert I/O thread for log, snapshot and beep]
```

`main.py` contains the CLI, detection, alignment, tracking and alerts. Edit `DEFAULT_CONFIG` near the top of the file to tune thresholds and class aliases. Pass `--config path/to/settings.yaml` to load a complete custom configuration.

The supplied checkpoint stores `bags`, `people` and `vehical`. The default aliases map these labels to `bag`, `person` and `vehicle` respectively.

The baseline index is built at monitor/offline startup. Each usable keyframe has a SIFT/FLANN index. Live registration searches near the last anchor first, then works through the baseline in bounded batches. The inventory includes linked neighbors and deduplicates adjacent observations. The baseline counts refer to the part visible in the current camera view. If registration fails, existing track colors are held and NEW confirmation pauses. A first-seen or out-of-coverage object stays gray until it can be classified. Missing counts, when enabled, are per comparison and can temporarily include occluded objects.

## Run on Windows

In VS Code, open `main.py` and select **Run Python File in Terminal**. Enter `1` to record the Day 1 baseline or `2` for Day 2 live comparison. The built-in model path is `MODEL_PATH` near the top of `main.py`. If you move the model, edit that setting or pass `--model` with the new path.

Install Python 3.10+ with the Windows Python Launcher. Open PowerShell in this project directory to create the environment and install dependencies.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Record the Day 1 flight from the USB receiver. Press **Q** or **Esc** to finish and finalize the MP4.

```powershell
.\.venv\Scripts\python.exe main.py --mode record --baseline baseline.mp4
```

Automatic camera selection tries a recognized USB receiver first, then the laptop webcam. It scans for a newly connected receiver while using the webcam. If Windows lists your receiver under a different name, add part of that name to `runtime.receiver_names` in `DEFAULT_CONFIG` or force its index with `--live 1`. On Day 2, start the monitor before takeoff to give the baseline time to index.

```powershell
.\.venv\Scripts\python.exe main.py --mode monitor --baseline baseline.mp4 --model best.pt --output day2_output.mp4
```

Compare two recordings without a drone. Offline mode visits every decoded frame and runs detection at the configured fixed step, which defaults to every frame. It encodes at the input video's reported FPS. Remove `--headless` for a preview.

```powershell
.\.venv\Scripts\python.exe main.py --mode offline --baseline baseline.mp4 --test event_day.mp4 --output day2_output.mp4 --headless
```

Alerts appear as a red banner and in the terminal. JPEGs and `events.jsonl` are saved under `alerts/`. Set `runtime.event_log` to `csv` or `none` as needed. Set `runtime.show_missing` to `true` for missing counts. `--device cpu` forces CPU. With a CUDA-enabled PyTorch installation, auto mode selects GPU 0 and enables FP16. `--help` lists CLI options.

## Tuning

| Symptom | Parameter | Adjustment |
|---|---|---|
| Old objects turn red with reliable alignment | `matching.<class>.min_iou`, `min_hist`, `max_distance` | Lower the first two or raise distance slightly. Check baseline detection coverage first. |
| Baseline detector misses a bag in several keyframes | `detection.confidence.bag`, `baseline.interval_seconds` | Lower the confidence threshold or sample keyframes more densely. |
| New objects turn green | `matching.<class>.max_distance`, `min_iou`, `strong_iou` | Lower allowed distance or raise IoU thresholds. |
| False detections or momentary NEW results | `detection.confidence.<class>`, `tracking.confirm`, `tracking.vote_fraction` | Increase the class threshold or confirmation requirement. Confirmation counts consecutive inference observations. |
| Slow YOLO | `--imgsz`, `--step`, `detection.cpu_threads` | Try image size 512, increase the minimum frame step, or tune CPU threads. Recheck bag recall after reducing resolution. |
| Slow registration | `alignment.width`, `features`, `global_budget` | Reduce them gradually and retest alignment recovery. Smaller batches take more processing passes to search the route. |
| Preview or MP4 encoding is slow | `runtime.camera_width`, `camera_height`, `tracking.flow_width` | Lower capture resolution or optical-flow resolution. Keep `output_fps` at 20 or higher for the display target. |
| Signal looks good but camera keeps reopening | `runtime.backend`, `blank_std`, `bad_frames` | Try `dshow` or `msmf`. Lower blank threshold for low-contrast video or increase tolerated failures. |

## Field acceptance tests

| Test | Pass condition |
|---|---|
| Static camera, same scene | Old vehicles and bags are green with no alert. |
| Slow drift, yaw and moderate height change | Alignment stays usable or recovers and labels stay attached without false alerts. |
| Different daylight or exposure | Old objects stay green when registration is reliable. |
| People walking through the scene | Neutral people boxes and a live count. No people alerts. |
| One newly parked vehicle and one newly placed bag | Both stay visible for at least `tracking.confirm` inference observations. Each becomes red and yields one event and one JPEG. |
| Adjacent keyframe misses one old object | A matching linked baseline keyframe still yields green. |
| Aim outside the baseline or blur the feed | No fresh NEW alert for unverified positions. Aim back at the route and check automatic recovery. |
| Drop and restore USB signal | Preview remains responsive, shows signal loss, and resumes after the receiver reconnects. |
| Compare input and output durations | Offline output has the same frame count and playback FPS for a decodable constant-FPS input. Live MP4 follows elapsed time after the first valid frame. |

## Performance and limits

The default preview and MP4 target is 25 FPS. A receiver delivering at least 20 distinct frames per second and sufficient flow/encoding throughput are required for 20 FPS of fresh imagery. A rough planning range at 640 px inference is 2–10 vision updates/s on a CPU laptop or 8–25 on a CUDA laptop. The overlay distinguishes preview FPS from vision updates and result age. Terminal timings report YOLO, SIFT/keyframe search, matching/tracking, preview overlay and encoding.

Repeat the same flight route with comparable camera angles and sufficient overlap. Strong parallax, repetitive ground patterns, occlusion, or a bag too small for the model can defeat registration or detection. The baseline comparison identifies changes at a location, so a moved object can become NEW at its new location. Alert deduplication uses track IDs and registered location plus appearance during the current run. An indistinguishable replacement at the same location can be suppressed, and an object seen after a large move or across unlinked views can alert again. Offline MP4 timing assumes constant-rate footage. A USB driver stuck inside a blocking camera read can delay device recovery while the preview stays responsive.
