# custody-watch

[![checks](https://github.com/marcus-vreis/custody-watch/actions/workflows/checks.yml/badge.svg)](https://github.com/marcus-vreis/custody-watch/actions/workflows/checks.yml) [![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue)](LICENSE) ![Python >=3.11](https://img.shields.io/badge/python-%E2%89%A53.11-blue)

custody-watch is research software that ranks luggage custody changes in airport surveillance video for a human operator to review — not faces, not "suspicious people".

![Top-down view of the synthetic scenario companion_takes: the owner and a companion arrive together and leave a bag; the companion later carries it away; the panel shows the system with no alert and the nearest-person baseline accusing the companion.](assets/demo/companion_takes.gif)

*Synthetic scenario `companion_takes` at 10x, positions by construction with no detector: the nearest-person baseline accuses the companion who arrived with the owner, while the system raises no alert and marks the bag AMBIGUOUS once it has been out of view for 30 s.*

> **Status:** runs end to end, from an `.mp4` to a ranked review page for a human operator. Local CPU verification on Windows (2026-12-01): `pytest` 1855 passed, 1 skipped; Node tests 91/91. Not verified on GPU or on a physical camera.
>
> **On a generated theft, it found the thief.** A 40-second gate-area theft made with Veo: the thief is the only top-severity item in the queue, with the right bag and the right owner group. See [The first footage that is not a dataset](EVALUATION_HISTORY.md#the-first-footage-that-is-not-a-dataset).
>
> **On real staged thefts, it missed all four.** MEVA has four annotated bag thefts on real cameras, and the detector never saw any of the four bags at rest — so no custody ever existed to lose. False accusations on the same footage went to zero. These MEVA figures have no versioned result file and cannot be reproduced from a clone. See [Real footage](EVALUATION_HISTORY.md#real-footage-meva-and-ucf-crime).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/camera-wall-dark.jpg">
  <img src="assets/screenshots/camera-wall-light.jpg" alt="Multi-camera replay lab: two synthetic cameras side by side with a person and a bag outlined, a synchronized timeline above, and a floor plan on the right.">
</picture>

*The multi-camera replay lab on the synthetic two-camera fixture — no weights, video or GPU. Boxes come from the fixture, not from a detector.*

## Quickstart

From a checkout of this repository, with [uv](https://docs.astral.sh/uv/) installed (it provides Python 3.11 or newer). The demo needs no weights, video, dataset or GPU: it replays a synthetic two-camera fixture whose boxes are ground truth, so it shows the interface and the data flow, not detection.

```bash
git clone https://github.com/marcus-vreis/custody-watch.git
cd custody-watch
uv sync
uv run python -m custody_watch demo
```

Then open `http://127.0.0.1:8766` (extra arguments after `demo` pass through to the `lab` command, for example `--port`). `uv sync` installs the project's declared dependencies, including Ultralytics and its PyTorch requirement, so the first install is large even though the demo itself loads no detector. A fresh-clone install has not been re-verified for this README. Other subcommands (`watch`, `serve`, `replay`, `lab`, `evaluate`) are listed in [Running it](#running-it); analysing a real video additionally needs detector weights and a ground-plane calibration.

## What this is

Luggage theft in airport waiting areas is not an identity problem. It is an **object custody** problem. The question is not *"who is this person"* — it is:

> Is the person walking away with the bag the same one who set it down?

That reframing is the whole project. It means the system needs no facial recognition, no identity database, and no biometric storage — only the ability to track which bags belong to which travelling group.

## What this is not

- **Not a face recognition system.** Permanently out of scope, and enforced by a pre-commit hook that rejects `insightface`, `face_recognition`, `deepface`, `facenet`, `dlib` and `mediapipe`.
- **Not a theft detector.** The base rate makes a binary theft alarm mathematically useless — roughly 1 real theft per 30,000 custody events. Even a 0.1% false positive rate yields ~3% precision.
- **Not autonomous.** It ranks clips for a human operator who is already watching the cameras. It never decides, never accuses, never identifies.

The actual goal: **reduce ~600,000 daily custody events to a few hundred ranked clips worth an operator's time.**

## Approach

```
VideoSource ─► Detector ─► GroundPlane ─► Tracking ─► TrackLinker (re-ID)
                                                            │
                                  BagRegistry ◄─────────────┤
                                        │                   ▼
                                        └──► CustodyFSM ◄── PartyManager
                                                   │
                                        FlagEngine ─► AlertQueue ─► clips + review page
```

The seam that matters is in the middle. Everything left of `GroundPlane` speaks pixels; everything right of it speaks metres and seconds. The logic half consumes only `(x, y, t)`, so it cannot tell whether those numbers came from a real camera or a synthetic trajectory — which is what makes the two halves measurable separately, and why the numbers below are reported as two, never one.

Four principles carry the design:

1. **Ownership only flows through strong bonds.** If group membership were granted by proximity alone, a thief would sit next to you for three minutes and become the legitimate owner. Arriving together and walking together count; sitting nearby does not.
2. **A stationary bag is a spatial anchor, not a re-ID problem.** Identical black suitcases defeat appearance matching. Position is identity.
3. **Uncertainty suppresses alerts, never generates them.** There is a first-class `AMBIGUOUS` state.
4. **Flags are relational, never attributive.** "Approached bags from three different groups in eight minutes" is evidence. "Carries no luggage" is profiling — it fires on 20-30% of an airport and systematically marks airport workers.

## Running it

One entry point, `custody-watch` (also `python -m custody_watch`), runs the commands below from the installed package or from a checkout. The code lives in `custody_watch.comandos`; the `scripts/*.py` files named here are thin shims that still work. Arguments pass through untouched, so `serve --help` shows the command's own help. `replay` and `evaluate` refuse an `--output` outside the current working directory:

```powershell
.venv\Scripts\python.exe -m custody_watch demo   # synthetic lab, no weights, video or GPU
```

| Subcommand | Shim in `scripts/` |
| --- | --- |
| `watch` | `scripts/watch_video.py` |
| `serve` | `scripts/serve.py` |
| `replay` | `scripts/replay_multicamera.py` |
| `lab` | `scripts/serve_multicamera.py` |
| `evaluate` | `scripts/evaluate_recorded.py` |
| `demo` | `lab` on the synthetic two-camera fixture (`tests/fixtures/multicamera/two-cameras/registry.json`, shipped inside the wheel as `custody_watch/demo/`) |

The web panel currently handles one source. An offline camera registry and
synchronized prediction replay now provide the first part of a virtual
multi-camera lab, without weights, video downloads or a GPU:

```powershell
.venv\Scripts\python.exe scripts/replay_multicamera.py tests/fixtures/multicamera/two-cameras/registry.json --output outputs/multicamera-demo
```

Use a new output directory. The example exports `summary.json` and
`frames.jsonl` from synthetic observations, with camera/segment-qualified IDs
and explicit timing uncertainty. Open the visual lab with:

```powershell
.venv\Scripts\python.exe scripts/serve_multicamera.py tests/fixtures/multicamera/two-cameras/registry.json
```

Browse to `http://127.0.0.1:8766` (or set `--port`; `--host` changes the listen address, and any non-loopback one requires `CUSTODY_WATCH_TOKEN`, see [Deployment](#deployment)). The server checks the `Host`
header (DNS-rebinding defence) and answers `421` for any name other than
`localhost`, `127.0.0.1` and `[::1]` on its own port; behind a local tunnel or
proxy, add a name with `--allowed-host NAME` (repeatable, name only, no port).
The local-only interface has
a camera mosaic, a floor-plan view, camera selection, playback/pause, shared
seeking and speed controls. Synthetic fixtures render schematic views, clearly
labelled as having no video. Locally available video sources serve decoded JPEG
frames; decoding was tested with generated MJPG footage, without a detector or
GPU. Missing/stale/completed cameras retain explicitly historical images, with
their own timestamps and ages. Cross-camera identity and custody remain planned.
Links can select an instant and camera with `?t=2.5&camera=Camera_0019` on the
NVIDIA sample. The camera's floor is selected and time is clamped to the replay.
See the [multi-camera contract and roadmap](MULTICAMERA.md) for data sources,
coordinate conventions and incremental acceptance criteria.
Public NVIDIA and WILDTRACK clips have now been imported and replayed in oracle
mode. The [validation record](PUBLIC_DATASET_VALIDATION.md) documents a ground
projection failure under occlusion. MTMMC is outside the active personal-project plan.
These runs do not validate detection, cross-camera identity or luggage custody.

No system Python needed; `uv` provides one.

```bash
uv sync --extra dev
uv run pre-commit install --install-hooks
```

Run it on a video file. This is the path where both halves run — detector and logic — and the only one that produces a review page from something other than annotation:

```bash
uv run python scripts/watch_video.py scene.mp4 --calibration ground.json
uv run python scripts/watch_video.py scene.mp4 --metres-per-pixel 0.0085
```

**There is no silent default for the ground plane.** One of the two is required: a measured calibration, refused above 25 cm of residual *on its worst point*, or an explicit scale. Every threshold in this system is in metres, and a guessed plane makes all of them lie without a symptom — nothing breaks, the numbers just start describing a different scene.

A uniform scale now says when it cannot describe the scene. If the people in frame differ in height by more than 2×, the view has perspective, the background is compressed past every distance threshold, and the run warns with the measured ratio. Both scenes this project has seen fail that test: CAVIAR at 3.3×, the gate clip at 11.3×.

Or watch it live. `watch_video.py` shows nothing until the file ends, and a camera has no end; this serves the annotated video, the operator's queue and the custody events to a browser while the scene is still happening:

```bash
uv run python scripts/serve.py scene.mp4 --metres-per-pixel 0.006 --passo 2
uv run python scripts/serve.py 0 --calibration ground.json
uv run python scripts/serve.py rtsp://camera/stream --calibration ground.json
```

and open `http://localhost:8765`. A file is processed without loss, on its own clock — `--passo N` skips frames without shrinking time. A camera (index or URL) always hands over the newest frame, timed by the wall clock: processing every frame of a camera faster than the detector would drift further behind for the whole shift. It listens on this machine only. Listening beyond it with `--host` is refused without `--cert` and `--key`: plain HTTP on a network is the camera open to anyone on the same segment, and a warning in the terminal protects no one. The `Host` header is checked too (`421` otherwise): with `--host 0.0.0.0` only IP literals pass, so to reach the screen by a network name add `--allowed-host NAME` (repeatable, name only, no port). On the gate clip, CPU only, `--passo 2` runs at about real time and the thief is the only N3, ranked first, and reaches the screen while the clip is still playing — not after it ends.

`GET /healthz` is a liveness probe for monitoring: it answers `200` with `{"status":"ok"}` when the process is serving, passes the same `Host` check as the other routes, and exposes no video, people, bags, configuration or source state (use `/estado` for the source). The replay laboratory answers the same route.

`GET /metricas` (live screen only, behind the token like `/estado`) returns per-stage latency (detector, session, screen publishing; median, p95, max over the last 300 frames), the effective FPS and the count of frames the camera read but nobody processed (total, and over the last 300 frames), as numbers only. `serve.py --log-json` additionally writes `inicio`, `latencia` and `fim` as JSON lines on stderr (every `--log-cada` seconds, default 30); it is off by default and never writes frames, boxes, IDs or the source URL (`PRIVACY.md`).

The screen separates **server connected** from **receiving images**. Its source
banner distinguishes initialization, fresh reception, no recent frames,
interrupted capture, completed file and requested shutdown. The last image
remains visible with an explicit historical marker after interruption or file
completion. HTTP still answering does not make an old image live.

`--source-timeout` sets the positive, finite number of seconds without a local
capture before the source is marked stale (default 5 s, an operational setting,
not a universal camera requirement). Source age is recomputed on each state
request, including while a capture read is blocked. A camera receiving new,
visually identical frames stays healthy. The screen also shows the age of the
capture used for the displayed image, so fresh reception cannot hide slow
processing. These are local monotonic measurements; they do not measure delay
upstream of the capture backend. Source health never creates custody flags.
Application URL source labels omit credentials, the URL path and query strings.

Reconnection is opt-in and requires the incremental journal and an existing local
weights file (no automatic download during a retry):

```powershell
.venv\Scripts\python.exe scripts/serve.py 0 --calibration ground.json --weights C:/models/yolo26n.pt --journal-dir outputs/journal --reconnect-attempts 3
```

`--reconnect-backoff` starts the exponential wait (default 1 s), capped by
`--reconnect-max-backoff` (30 s). The retry budget applies to each interruption;
publishing a frame from the new segment renews it. Cancellation interrupts capture
waiting and backoff. `--capture-timeout` (10 s) caps how long OpenCV/FFmpeg may
spend opening and reading a network source, on the first open and on every
reconnection (`CAP_PROP_OPEN_TIMEOUT_MSEC` and
`CAP_PROP_READ_TIMEOUT_MSEC`); it does not apply to a local camera index or a
video file. Without it, opening an unreachable source took 89.9 s and a stalled
stream 30 s (cv2 5.0.0 on Windows). Raise it for slow links; a very low value can
cut healthy streams with long keyframe gaps. `--reconnect-close-timeout` bounds
waiting for the old capture thread to release its resource; its default is
`2 x --capture-timeout + 10 s` (30 s), because a stuck native open or read returns
within the capture timeout. With the capture stuck, Ctrl+C or a stop request waits
up to that long for the release; pass a smaller value to trade reconnection for
faster shutdown. If native open/read/release is still
blocked, the supervisor fails visibly and opens no replacement. It cannot forcibly
cancel native backend calls. Exhaustion, permanent errors declared by the factory,
processing failures and journal failures remain visible. OpenCV authentication
failures are not classified as permanent automatically; they consume the bounded
retry budget. Finite files are never reopened.

A reception gap longer than the source timeout ends the association, even if the
same connection resumes. Each recovered segment creates a new detector/tracker
and `LiveSession`; raw IDs, groups and ownership do not cross the gap. A new bag
observation needs new ownership evidence. The old segment stays in the journal,
with its reason, local monotonic timestamp and observed gap bounds. Event times
are local to their segment. No event is inferred inside the unobserved interval.
Tracker reconstruction is sequential: the installed Ultralytics 8.4.126 source
uses a global tracker ID counter, so concurrent reset is unsafe. Backend load time
is reported as `recovery.detector_load_s`; it has not been measured with real
weights here. This source inspection and synthetic CPU tests do not establish
physical RTSP or GPU behavior.

The recovery screen uses a JPEG qualified by segment at each state refresh
(about 2 Hz), so a click cannot adopt metadata from a different MJPEG connection.
Pointing requests include that segment ID and are refused after a segment change
or while the image is historical. The server continues serving the final state
after retries fail; Ctrl+C closes it.

**The operator can point at what the detector cannot see.** On the live screen, *Apontar bagagem* turns a click into an anchor at that spot, and *Apontar dono* attaches an owner to it; both are recorded in the event log as `origem: operador`, so a human assertion is never confused with a detection. This exists because of a measurement, not a hunch: across the four MEVA thefts (no versioned result file; not reproducible from a clone), in the 90 s each bag sits still before it is taken, the detector produces **zero** bag boxes over it — and neither a bigger model (`yolo26x`) nor a 4× zoomed crop changes that zero, even at a confidence of 0.05. A pointed anchor is watched by the same rules as any other: it goes unattended when its owner walks away, and a stranger who touches it is ranked. It buys nothing it cannot see, though — with no bag detections there is no removal to observe, so theft of an invisible bag stays out of reach.

Fetch the dataset (~192 MB) and measure:

```bash
uv run python scripts/download_caviar.py
uv run python scripts/run_caviar.py
```

Measure the detector against the same ground truth — this is the number that governs everything else:

```bash
uv run python scripts/detector_baseline.py
```

Derive event annotations from the CAVIAR XML, then score against them:

```bash
uv run python scripts/annotate_caviar.py
uv run python scripts/evaluate.py
```

`evaluate.py` exits non-zero and refuses to print a `P_miss` when no annotated positive is measurable at the configured threshold — see [Evaluation](EVALUATION_HISTORY.md#evaluation). To score at a threshold this dataset can actually express:

```bash
uv run python scripts/evaluate.py --config config/caviar.json
```

Sweep how good perception has to be, one noise axis at a time:

```bash
uv run python scripts/envelope.py
```

`--seeds` sets the seeds explicitly and `--output` writes a JSON with commit, seeds, runs and noise parameters (it refuses to overwrite). The recorded run is [`validation/envelope-ruido-2026-12-01.json`](validation/envelope-ruido-2026-12-01.json): annotated CAVIAR with synthetic noise, seeds 1-8; it does not validate a detector.

Build the operator's review page, with annotated clips:

```bash
uv run python scripts/build_report.py
```

The review HTML has a total default budget of **15,000,000 UTF-8 bytes**, shared
by all sessions. Configure it with `--report-max-bytes` in `build_report.py` or
`watch_video.py`, or `max_bytes` in `render_report`/`write_report`. The budget
includes text, styles and the base64 expansion of embedded GIFs.

When clips do not fit, lower-priority clips are omitted first: smaller ranks
take precedence, with input session/item order breaking ties. Media forms a
priority prefix; if the first clip is too large, no lower-ranked clip replaces
it. All queue entries, timestamps, scores and explanations stay in the HTML,
with explicit placeholders and a notice about omitted media. Source GIFs are
not modified or deleted. A small report embeds all clips as before.

Only selected GIFs are read, with bounded reads and a size-change check. If
text and placeholders alone cannot fit, report generation refuses rather than
truncating decisions. Validation happens before writing the destination, so
a budget refusal preserves a previous report. This is a page-size budget,
not a budget for video processing, clip generation or peak Python memory.

### Replaying recorded predictions in CPU

`evaluate_recorded.py` runs the logic over a frozen detection/tracking cache.
It does not instantiate a detector, decode video, download weights or use a GPU.
The bundled example is an original synthetic trajectory fixture under CC0-1.0;
it is a software check, not a result on real footage:

```powershell
.venv\Scripts\python.exe scripts/evaluate_recorded.py tests/fixtures/recorded/synthetic-deposit/manifest.json --output outputs/replay-synthetic-01
```

The output directory must be new. It contains `summary.json`, `events.jsonl`
and `metrics.csv`; earlier evaluations are never overwritten. Exit codes are
`0` when at least one requested class has a measurable operating point, `1` for
invalid inputs or an I/O failure, and `2` when no requested class can be scored
(no measurable positives, or unresolved predictions under censored annotation).
The last case still exports the counts and false alarms, with `P_miss` absent
and a refusal reason. A negative control cannot establish a miss probability.

`evaluate_sampling.py` replays the same cache under frame-dropping policies
(`uniform:N`, `window:START:END` in seconds, `burst:LEN:PROB:SEED`) next to a
`full` baseline, one sequence per report. A dropped frame becomes a missing
frame: the original clock is kept, no box is repeated and absence is never
turned into an empty detection. `detector_calls_avoided_proxy` counts observed
frames the policy would not hand to a detector; it is a cost proxy, not a
speedup. A frozen-detection replay cannot show how a detector or tracker would
behave at another input rate. The bundled fixture exercises the harness only;
no policy comparison on real footage is claimed.

```powershell
.venv\Scripts\python.exe scripts/evaluate_sampling.py tests/fixtures/recorded/synthetic-deposit/manifest.json --policy uniform:5 --policy window:4:12 --output outputs/sampling-synthetic-01
```

Start with the example manifest when preparing a real sequence. Schema version 1
requires all of the following:

| Field | Contract |
|---|---|
| `sequence_id`, `mode` | Annotation `session` must equal the sequence ID. `mode` is `predictions` or `oracle`. |
| `source` | `kind` (`video` or `synthetic`), origin, redistribution conditions and source file identity. |
| `predictions` | Cache file identity and `provenance`: `detector` for real predictions, `synthetic` for synthetic traces, `ground_truth` only in `oracle` mode. |
| `annotations`, `config` | File identities for event annotations and the existing config JSON. |
| `geometry` | `uniform_scale` with explicit `metres_per_pixel` and a written limitation, or `calibration` with a measured calibration file identity. The existing residual check still applies. |
| `clock` | Original `fps`, observation bounds `start_s`/`end_s`, and total source `frame_count`, before any skipping. Timestamps use the same seconds as annotations. |
| `classes` | Unique subset of `person`, `suitcase`, `backpack`, `handbag`; every cached detection must belong to it. |
| `producer` | Code revision, detector and tracker names **with versions**, weights SHA-256 (or null when not applicable), environment versions, original command as an argument list, and named integer seeds (empty if deterministic). |
| `evaluation` | Explicit event `kinds`, `lag_window_s`, `slack_before_s`, and per-class false-alarm budget `target_rfa` in events/minute. |

A file identity is `{ "path": "relative/file.json", "size_bytes": 123,
"sha256": "64 lowercase hexadecimal digits" }`. Paths are relative to the
manifest and must stay inside the manifest's directory, on every platform:
absolute paths (including a leading `/` or `\`, a drive such as `C:` and UNC
paths) and paths that resolve outside that directory (`..`, or a symlink out of
it) are rejected. Earlier code accepted `..`, and on Windows a leading `/`;
this tightens the `schema_version` 1 contract on purpose (#177). The source
video's `path` may be null for offline replay; its size and
hash remain required metadata, and the report then says that the source file
was **not verified**. Every other referenced file is required and verified
before the logic runs. Hashes identify bytes, not the accuracy of annotations
or the truthfulness of a declared provenance.

Each line of the UTF-8 cache is one frame record:

```json
{"schema_version":1,"frame_index":0,"t":0.0,"status":"observed","detections":[{"track_id":9,"cls":"suitcase","bbox":[210,150,250,200],"touches_bottom":false}]}
```

Boxes use image pixels in `xyxy` order; projection happens during replay.
Optional `appearance` is the existing session-scoped HSV signature as a flat
list, not a new embedding format. Preserve it, along with `touches_bottom`,
when the original run used it: omitting it changes the inputs to re-ID.
Caches containing real appearance signatures belong in private local research
storage with an explicit retention policy, never in the public fixture.

An observed frame with `detections: []` means the detector found nothing.
`status: "missing"` requires an empty list and means no frame was observed.
Missing frame indices are also counted against `frame_count`. Neither is
filled with repeated boxes or ground truth. Only observed frames feed the
session; their original timestamps are retained. Replay freezes tracker output:
it does not simulate rerunning the tracker at a different input frame rate.

Use the existing event-annotation format (`session`, `events`) with original
timestamps. `bag_unattended` positives are eligible only after the configured
duration; short completed states and censored states are counted separately.
Unmatched predictions in an unresolved censored interval are reported as
unscored, not asserted to be false. When such predictions exist, the class's
false-alarm rate and operating point are refused: dropping unknown predictions
must not manufacture a zero false-alarm result. Positive eligibility never
depends on whether the detector managed to see the object.

The summary preserves input identities, resolved configuration, producer
metadata, evaluator revision/dirty state when available, a fingerprint of the
logic source, runtime versions, emitted events and annotations. It reports
per-class matches, misses, spurious events, delays and the full declared
observation duration, including missing frames. No wall-clock run time is used
as the false-alarm denominator.

**Protocol limits:** matching currently uses event kind and the declared
asymmetric time window; annotation `bag`/`subject` IDs are not an identity
accuracy metric. Events have binary score 1, so this evaluator measures event
presence at an all-or-none threshold, not the ranked operator queue. Equal
scores enter a threshold together. Oracle traces are labelled in both console
and exports and must be reported separately from detector results.

Real MEVA/UCF comparisons are not bundled or claimed reproduced here. Obtain
footage and annotations through the [MEVA](https://mevadata.org/) and
[UCF-Crime](https://www.crcv.ucf.edu/projects/real-world/) providers under their
applicable terms, generate tracked predictions separately, and record that
producer's actual versions, parameters, weights hash and command. Keep videos,
real caches, credentials and personal paths out of Git. The CPU evaluator does
not acquire those inputs or infer missing provenance.

## Deployment

A CPU-only image is built from the [`Dockerfile`](Dockerfile). PyTorch comes from the CPU wheel index, so there are no CUDA libraries. Measured on 2026-12-04 on `python:3.12-slim`, linux/amd64, torch 2.13.0+cpu: 2641 MB on disk (`docker image inspect`, 2.46 GiB) and about 600 MB of compressed content (the `CONTENT SIZE` column of `docker image ls`; the CI job, which runs the containerd image store, reports 599 MB there). The CI job prints `docker image ls` in its summary at every run. It is not published to any registry: build it yourself.

Every third-party package is installed with `pip install --require-hashes --no-deps` from files generated out of [`uv.lock`](uv.lock), so the image gets the versions the test suite runs against and a tampered or substituted wheel fails the build: [`docker/requirements.txt`](docker/requirements.txt) (the runtime closure, PyPI hashes), [`docker/requirements-torch-cpu.txt`](docker/requirements-torch-cpu.txt) (torch and torchvision `+cpu`, hashes from the PyTorch CPU index) and [`docker/requirements-build.txt`](docker/requirements-build.txt) (the build backend of the wheel stage, refreshed by hand). The hashes are for CPython 3.12 on x86_64; an arm64 build fails closed rather than installing something unhashed. After changing a dependency in `pyproject.toml` and `uv.lock`, refresh the first two with `python scripts/gen_docker_requirements.py` (it runs `uv export --locked`, so it refuses a stale lock); `tests/test_docker_deps.py` fails if the files drift from the lock or the Dockerfile installs something without a hash. The base image tag and `pip` itself are not pinned by digest. The workflow [`docker.yml`](.github/workflows/docker.yml) builds the image and checks the `demo` healthcheck on pushes to `main` and on pull requests that touch the Dockerfile, `docker/`, `pyproject.toml` or `uv.lock`.

```sh
docker build -t custody-watch:cpu .
docker run --rm custody-watch:cpu            # default command: `demo`, the synthetic lab
```

- **User and volume.** The process runs as the unprivileged user `custody` (uid 10001). `/data` is the working directory and the only writable volume: put `--journal-dir`, the terminal archive and `replay`/`evaluate` outputs under it (those two commands refuse an `--output` outside the working directory). With a bind mount instead of a named volume, make the directory writable by uid 10001.
- **Health.** `HEALTHCHECK` probes `GET /healthz` (see [`SECURITY.md`](SECURITY.md)). The default URL is the demo lab, `http://127.0.0.1:8766/healthz`. For `serve`, set `CUSTODY_WATCH_HEALTH_URL`, for example `https://127.0.0.1:8765/healthz`: off loopback the panel requires TLS, and the probe does not verify the certificate because it only talks to its own container.
- **Network exposure.** `lab` and `demo` bind `127.0.0.1` unless `--host` says otherwise, and inside a container that address is unreachable through `-p`. To publish the demo, pass `--host 0.0.0.0` **and** the access token: any non-loopback `--host` is refused without `CUSTODY_WATCH_TOKEN` (same variable and mechanism as `serve`: `Authorization: Bearer` or a session cookie on every route except `/healthz`). The lab has no TLS, so off the machine the token and the session cookie cross the network in clear text: publish the port only on loopback (`-p 127.0.0.1:8766:8766`) or behind a TLS proxy you control. `serve` is the server meant for a real deployment and also requires `--cert` and `--key` off loopback.
- **Secrets.** `CUSTODY_WATCH_TOKEN` and the webhook secret are passed at run time (`-e`, `--env-file`); nothing secret is baked into the image, and `.dockerignore` keeps `.env`, data, weights and outputs out of the build context.
- **Weights and calibration** are not in the image. Mount them read-only and point to them.

Publishing the demo (token generated on the spot, never written to a file; `-e NAME` forwards the variable without putting its value on the command line):

```sh
export CUSTODY_WATCH_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
docker run -d --name cw-demo -p 127.0.0.1:8766:8766 -e CUSTODY_WATCH_TOKEN custody-watch:cpu demo --host 0.0.0.0
curl http://127.0.0.1:8766/healthz                                              # open: {"status": "ok"}
curl -H "Authorization: Bearer $CUSTODY_WATCH_TOKEN" http://127.0.0.1:8766/api/config   # needs the token
```

In a browser, open `http://127.0.0.1:8766`: the page asks for the token once and keeps a session cookie. Keep the same port number on both sides of `-p`: the `Host` check compares the port, so `-p 18766:8766` answers `421` (or add the name with `--allowed-host`, which does not change the port rule).

An example for a live source (the `serve` invocation below is not verified end to end: it needs weights, a calibration and a camera):

```sh
docker run -d --name custody-watch -p 8765:8765   -e CUSTODY_WATCH_TOKEN -e CUSTODY_WATCH_HEALTH_URL=https://127.0.0.1:8765/healthz   -v custody-data:/data -v "$PWD/site":/site:ro   custody-watch:cpu serve rtsp://camera/stream --calibration /site/ground.json   --weights /site/yolo26n.pt --host 0.0.0.0 --cert /site/cert.pem --key /site/key.pem   --journal-dir journal --archive-terminal-bags --reconnect-attempts 3
```

**Licence of the image.** The image bundles Ultralytics, which is AGPL-3.0, and this project is AGPL-3.0 for that reason (see [Licence](#licence)). Offering the service to users over a network, or handing the image to someone else, carries the AGPL obligation to provide the corresponding source of the version you run, including your modifications. Check the terms with legal counsel before a commercial deployment; this is not legal advice. Replacing the detector with a permissively licensed model is the way out, and it is not done yet.

## Modules

| Module | Responsibility |
|---|---|
| `types.py` | Shared vocabulary. All positions in ground-plane metres, never pixels |
| `config.py` | Thresholds from JSON, each dangerous one fenced with a written reason |
| `ground_plane.py` | Homography; projects the *base* of a box, where the object meets the floor |
| `calibration.py` | Ground calibration from a file; refuses a fit whose worst point misses by more than 25 cm |
| `detectors/` | Swappable `Detector` protocol; YOLO26 adapter |
| `video.py` | Decodes a file once and yields frame, timestamp and tracks together |
| `tracking.py` | Tracks to observations; reads real fps rather than assuming one |
| `reid.py` | Relinks fragmented tracks by ephemeral appearance, session-scoped |
| `party.py` | Group formation, strong vs weak bonds |
| `bag_registry.py` | Spatial anchors, `AMBIGUOUS` state |
| `custody.py` | Attendance and removal state machine |
| `flags.py` | Relational flags, exponential decay |
| `alerts.py` | Ranked queue, clip window, explanation |
| `events.py` | Events as serialisable intervals, JSONL |
| `event_journal.py` | Incremental journal, exclusive rotation, segment lifecycle and write acknowledgements |
| `journal_reader.py` | Streaming validation and explicit recovery of an interrupted journal tail |
| `journal_retention.py` | Optional purge of closed journal parts and closed-segment terminal archives (`custody-watch purge`) |
| `orchestrator.py` | Wires it together; consumes frames, emits a queue — in batch or one frame at a time |
| `aovivo.py` | The live loop: file on its own clock, camera always on its newest frame |
| `source_health.py` | Bounded source health, local capture age and displayed-image age, independent of custody |
| `painel.py` | What the live screen shows: queue, custody events, annotated frame, pointed anchors |
| `servidor.py` | Standard-library HTTP: the page, MJPEG video, state as JSON |
| `clips.py` | Annotated GIF cut around the gravest signal |
| `report.py` | The operator's review page |
| `review.py` | Queue, clip and page composed — including the identity translation between them |
| `noise.py` | Detector noise model: drop bursts, position error, ID switches |
| `metrics.py` | P_miss @ RFA |
| `annotations.py` | Ground truth as events, and asymmetric matching against what was emitted |
| `recorded_predictions.py` | Validated, versioned manifests and tracked-prediction caches for CPU replay |
| `recorded_evaluation.py` | Reproducible event evaluation with input provenance and explicit scoring refusals |
| `caviar.py` | Dataset reader |

## Auditability

### CPU duration and state budgets

The CI smoke in `tests/test_session_lifecycle.py` exercises deterministic ID
turnover, repeated occlusions, frame discard, quiet intervals, interrupted and
blocked capture, recovery and exhausted retries. It instantiates no detector,
camera, network source or GPU. It checks structure and lifecycle, never a host's
FPS or memory tolerance. For a separate opt-in benchmark:

```powershell
.venv\Scripts\python.exe scripts/soak_session.py --frames 12800 --sample-every 400 --seed 7 --profile-memory --output outputs/soak-prefixes
.venv\Scripts\python.exe scripts/soak_session.py --wall-seconds 30 --sample-every 4000 --seed 7 --profile-memory --output outputs/soak-wall
```

The second command targets 30 seconds of actual CPU exercise, stopping after a
frame and then finalizing logs/fault cases. Neither command is a real camera
soak. Outputs must be new directories. `summary.json` records revision, dirty
state, source hashes, environment, command, seed and configuration. Streaming
`snapshots.jsonl` and `curves.csv` expose component counts, cumulative inclusive
stage timings, frame counters, thread counts, heap and process-memory samples.
Ctrl+C closes the journal and writes an interrupted summary referring to the
last complete checkpoint; the journal can contain additional completed records.

`SessionProbe.RETENTION` describes every measured collection and the references
that prevent blind expiration. No retention policy is changed by this harness.
The default threshold of 64 identities is a diagnostic stress budget for a scene
with at most three tracks per frame, not an approved deployment capacity. History
and pending-sample budgets allow their configured windows; events have an explicit
64-item tail. Optional `--max-rss-mib` and `--max-feed-ms` are host-specific
budgets; unavailable RSS cannot silently pass a requested RSS budget. Exit 2
means an exceeded/unverified budget or failed fault check; results remain saved.

Observed Windows CPU results (one run per mode, seed 7, traced allocations on):

| Mode | Available / processed / discarded frames | Simulated seconds | Actual seconds | Result |
|---|---|---:|---:|---|
| Fixed prefix | 12,800 / 12,359 / 441 | 2,559.8 | 1.645 | diagnostic budgets exceeded |
| Actual-duration run | 92,026 / 88,853 / 3,173 | 18,405.0 | 30.208 | diagnostic budgets exceeded |

Sources: [prefix results](benchmarks/cpu-synthetic-2026-11-04/prefixes/summary.json),
[duration results](benchmarks/cpu-synthetic-2026-11-04/wall-30s/summary.json), with
raw snapshots and curves beside each summary. These were measured in a dirty
working tree based on `38832f8`; source hashes qualify the exact harness version.
The actual-duration run ended with 920 bag records, 921 person histories and
889 incomplete re-ID candidates, while only 64 of 3,679 emitted events remained
in the RAM tail. All synthetic captures were released; Python thread count
returned from 1 to 1. The blocked fake correctly failed recovery before the
harness explicitly unblocked it for cleanup. These observations identify work
for #30 and related identity/history retention; they establish no production
availability, detector quality, RTSP reliability or universal throughput.

The first #30 optimization keeps a separate nonterminal index for per-frame
relational flags, removal checks and the panel's anchor list. Terminal entries
leave that index on the next query, while `all()`, ownership, track aliases and
tombstones remain available for audit. Ambiguous bags stay indexed. The
[same-prefix result after indexing](benchmarks/cpu-synthetic-2026-11-04/after-index/summary.json)
ends with 27 indexed references and all 128 historical records retained. A
structural test forbids scanning the historical dictionary in those hot paths;
another compares events, bag states, queue and ownership against full scanning.
This reduces that scan's scope without establishing a total state bound.
Registry retention, incomplete re-ID, inactive histories, flags and groups still
require separate lifecycle policies. #30 remains partially addressed.

#### Opt-in terminal bag archive

The CPU harness can move terminal bag objects and their aliases to a new local
SQLite file, while keeping active and ambiguous custody in RAM:

```powershell
.venv\Scripts\python.exe scripts/soak_session.py --output outputs/archive-new --frames 8000 --seed 7 --archive-terminal-bags
```

`terminal-bags.sqlite` is created exclusively in the new output directory.
`BagRegistry` and `LiveSession` also accept a `terminal_archive=TerminalBagArchive(path)`
keyword; the path must be new and its parent must exist. Each archive belongs
to one registry/association segment. Existing files are never reopened as new
custody, and a different file/version/namespace fails instead of borrowing IDs.
The server also accepts `--archive-terminal-bags`, requiring `--journal-dir`.
For example, using an existing calibration and local weights:

```powershell
.venv\Scripts\python.exe scripts/serve.py 0 --calibration ground.json --weights C:/models/yolo26n.pt --journal-dir outputs/journal --archive-terminal-bags --reconnect-attempts 3
```

The default stays in RAM. The server creates `terminal-SEGMENT_ID.sqlite` inside
the new journal session directory. With reconnection, archive creation is deferred
until an actual capture segment starts; the provisional session does not occupy
that filename. Each subsequent segment gets a new empty file. Old files remain
historical and never restore identity, ownership or ambiguity into the new segment.

The panel reports resident bags and terminal records with confirmed writes.
Telemetry uses an immutable snapshot from the last feed/manual bag insertion,
not a disk scan or a wait on the feed's IO lock. Alias counts are also available
in `/estado` under `journal.bag_retention`. These are confirmed counts from this
registry, not a continuous filesystem availability probe or a total memory bound.
Archive failures become a visible failed status; another feed in that session is
blocked even if the disk becomes available again. Reconnection does not hide
storage/initialization failures: it stops with `archive_failed`, releases capture
and preserves the interrupted journal. Correct the storage problem and explicitly
start a new session; there is no implicit restore or retry of custody.

Only terminal snapshots are persisted, with aliases in the same transaction.
With the archive enabled, a track alias of a bag that is still open also leaves
RAM once that track has not been observed for `alias_idle_s` seconds of session
time (default 60; `serve.py --alias-idle-s`, `LiveSession(alias_idle_s=...)`).
It goes to the same SQLite file, still resolves to the same bag through
`get_by_track`/`links`, and becomes a tombstone when that bag reaches a terminal
state. Aliases observed within the window stay in RAM. Without the archive no
alias expires: there is nowhere to recover the identity from (#30).
Objects leave RAM after commit succeeds; write failure propagates and retains
the affected objects and aliases. A missing/unreadable file is an error, never
an unknown bag. Old IDs/aliases cannot be redirected to a new custody.
The journal remains the full event history and is not replaced by SQLite.

The same opt-in also drops, from RAM only, person-side state that no decision
reads again (#192): absence counters and contact deduplication of bags whose
custody can no longer change (terminal or ambiguous), and the position history
of people out of view for longer than `history_window_s` and `party.max_gap_s`.
Nothing of this goes to disk. Without the archive the session keeps everything.
A group that owns no open bag and whose members have all been out of view for
`alias_idle_s` goes to the same SQLite file (group ID, member IDs and bonds) and
comes back, with the same ID and bonds, when a member reappears or a deposit
needs that person's group; `LiveSession.party_of` reads it from disk.
Likewise, the speed plausibility gate's last observation of a track unseen for
`alias_idle_s` (class, ground position, timestamp) goes to that file and comes
back on the track's next observation, before the check runs.
So does the re-ID window of a person track unseen for `alias_idle_s` when it
holds no appearance sample (timestamps, last ground position, creation order):
such a window never scores in a match, so re-ID decisions do not change.
Appearance signatures never go to disk. A window that holds them leaves RAM once
it is idle for `alias_idle_s` and no track can reconnect to it any more
(`reid.max_gap_s`): the signatures are discarded and the rest goes to the file.
A track that vanished before completing its profile is forgotten. This changes
one case: a tracker ID that reappears after that keeps its identity but restarts
its appearance profile, and one that had no complete profile starts as a new track.

The operator queue has a time limit under the same opt-in. Without the archive
a person with an N2 or N3 flag stays in the queue until the session ends, with a
decayed score. With it, a person out of view leaves the queue `queue_max_age_s`
seconds after their latest flag (default: four times the score decay constant
`flags.tau_s` of the loaded config, 3600 with the stock 900;
`serve.py --queue-max-age-s`), flags and all; a person still in view stays.
Nothing about it goes to disk: an N3 remains in the journal as its removal
event, while N1 and N2 flags never produced an event. If that person comes back
and touches a bag that is still open, that is a new flag.

`get`, `get_by_track`, `links` and `all` retain access to archived records.
Archived bags are **detached historical snapshots**: terminal state, owner,
anchor and timestamps are frozen at archival, and modifying a returned copy
does not update the archive. Observing that ID again cannot emit `BAG_APPEARED`
or reopen ownership. A genuinely new ID at that location remains a new question.
`all()` and unfiltered historical links can materialize history; use `resident()`
or point lookups in instrumentation/hot paths. Explicit historical enumeration
is not a bounded-memory API.

The harness reports resident objects in `counts` and disk rows separately in
`archived_terminal`. It opens/closes SQLite connections per operation, requesting
a 256 KiB page-cache target; this is not a bound on total process/OS memory or disk use.
Disk history grows unless the optional purge below is run. Remaining histories,
groups, recently used aliases and ambiguous custody can still exceed diagnostic
budgets: the option does not make the whole #30 soak pass or define a production SLA.

Paired synthetic result: [terminal retention, 2026-11-15](validation/terminal-retention-final-2026-11-15.json).
One run per mode, same revision/configuration/seed 7 and 8000 input frames:
80 resident bags without the archive versus 17 resident and 63 archived with it;
17 nonterminal bags (including 15 ambiguous) and all 318 event payloads matched.
Both modes still returned `budget_exceeded` for other retained state. In this
single measurement, total instrumented time was 0.43302380001114216 s versus
3.807727099992917 s and RSS was 55873536 versus 56983552 bytes: fewer resident
bag objects did **not** establish lower process memory or a performance gain.
The result identifies the clean code revision, source/output hashes and limits.
Reproduce the command above with and without `--archive-terminal-bags`, using
different new output directories; compare journal records with `kind=event`
by `payload`, excluding per-run segment/session IDs and wall-clock metadata.

`tracemalloc` measures allocations traced after its start, not every native
allocation or VRAM. On Windows, process memory uses
[GetProcessMemoryInfo](https://learn.microsoft.com/en-us/windows/win32/psapi/process-memory-usage-information)
working set, including shared and private pages; Linux uses `/proc/self/statm`.
Other platforms can report unavailable RSS. Different scopes must not be added
together or interpreted as evidence of GPU memory usage.

### Incremental journal and retention

The live command retains at most `--event-tail 1000` recent events in RAM by
default and says when disk recording is disabled. This is an event-count bound,
not a byte budget or a bound on other session structures. Batch `run_session`
and the legacy `EventLog` default still retain full history. To persist events:

```powershell
.venv\Scripts\python.exe scripts/serve.py scene.mp4 --metres-per-pixel 0.006 --journal-dir outputs/journal --journal-part-records 10000
```

Each run creates a fresh opaque session directory with exclusive numbered
parts (`000000.jsonl`, etc.). Existing sessions are never overwritten or
automatically deleted. Rotation counts all records, including lifecycle
records; it continues the same association segment and sequence. This command
prunes no footage, events or checkpoints; disk retention is unlimited unless the
separate purge runs with an explicit policy:

```powershell
.venv\Scripts\python.exe -m custody_watch purge outputs/journal --max-age-days 30 --dry-run
```

It removes only closed parts, as a contiguous prefix of each session (the
highest-numbered part always stays), and whole `terminal-SEGMENT.sqlite` files
of segments that are no longer open. It writes `retention.json` in the session
before deleting, and `iter_journal` resumes from it; each run appends counts and
ranges, without event content, to `retention-log.jsonl`. Without a policy it
refuses. Guarantees and limits are in [PRIVACY.md](PRIVACY.md#retention).

The version 1 envelope has `session_id`, `segment_id`, contiguous `sequence`,
`kind` and `payload`. Segment start, interruption and end are explicit. Event
payloads retain `Event.to_dict`, including negative bag IDs and human
`origem: operador`. The journal adds no frames, appearance descriptors, camera
URLs or personal paths. Source/storage failures never become custody flags.
Lifecycle payloads optionally carry `local_monotonic_s`, `gap_start_s` and
`gap_end_s`; the reader still accepts older version 1 payloads containing only
`reason`. These clocks are local to this process and are not UTC timestamps.

| Confirmation | Meaning |
|---|---|
| `pending_records` | A write/synchronization is in progress; no new acknowledgement is implied. |
| `last_written_sequence`, `written_events` | A complete line was written and flushed out of the Python buffer; it is readable before normal shutdown. |
| `synced_through` | Last sequence for which an explicit OS synchronization request returned successfully. |
| `unconfirmed_events` | Recording was not confirmed under the selected policy. The event may still exist on disk; this does not prove loss. |

Every record is flushed. `--journal-fsync` additionally requests synchronization
for each record, at a potential throughput cost. Without it, confirmed writes
can still be lost on OS/power failure; that loss window has not been measured.
An OS acknowledgement does not establish hardware power-loss immunity, and
JSONL does not make an audit log tamper-proof.

The first write/serialization/synchronization failure stops further journal
writes and appears in the state and screen. Recent events remain in the bounded
RAM tail; unconfirmed events are counted separately. Storage-health queries do
not wait on the disk-writing lock. Historical images cannot accept new
pointing requests after source interruption or completion.

Read this format explicitly and incrementally:

```python
from custody_watch.journal_reader import iter_journal

diagnostics = []
for record in iter_journal("outputs/journal/SESSION_ID", diagnostics=diagnostics):
    print(record["sequence"], record["kind"])
print(diagnostics)
```

Only the final line without LF in the final part can be skipped as a fragment,
with a diagnostic (a warning if no collector is supplied). Strict callers can
set `recover_truncated_tail=False`. Earlier corruption, unknown versions,
duplicate/missing sequences, incompatible segments and invalid part names are
errors. An open segment at EOF is reported as incomplete when diagnostics are
requested. The reader stores part names, seen segment IDs and one decoded
record; metadata memory grows with parts/segments rather than all event content.

Legacy JSONL remains readable through `EventLog.from_jsonl`, separately from
this envelope. Exporting a bounded `EventLog` exports only its retained tail.
Journal replay inspects decisions; it never restores a tracker, person identity,
bag ownership or visual state after restart.

Every decision emits an event carrying the numbers that produced it. Those decisions can be inspected from the log without the video:

```json
{"kind":"bag_owned","t_start":10.0,"bag":100,"party":1,"evidence":{"party":1}}
{"kind":"bag_unattended","t_start":50.0,"bag":100,"party":1,"evidence":{"distance_m":20.0,"elapsed_s":30.0}}
{"kind":"bag_removed_by_stranger","t_start":58.0,"subject":99,"bag":100,"party":1,"evidence":{"carrier":99,"owner_party":1}}
```

This is why thresholds live in `config.py` behind declared safe ranges: making them tunable reopens every attack three rounds of adversarial review closed, so a value outside its range is rejected with the reason it exists.

### Optional webhook export

A separate process can forward journal events to a VMS or operations centre.
It only reads the session directory, so a slow or failing destination never
delays the pipeline, and the journal is the durable queue:

```powershell
$env:CUSTODY_WATCH_WEBHOOK_SECRET = "<at least 32 bytes>"
.venv\Scripts\python.exe scripts/export_webhook.py outputs/journal/SESSION_ID --url https://vms.example.org/hook --cursor outputs/SESSION_ID.webhook-cursor.json
```

- The cursor file must live under the directory the exporter is started from;
  a path that resolves outside it is refused.
- Only complete lines (ending in LF) are sent; the final fragment never is.
  Lines above `--max-line-bytes`, malformed JSON, invalid envelopes and
  replayed sequences are skipped and counted as `invalid_records`.
- Delivery is at least once. The cursor (atomic write) advances only after a
  2xx or a counted discard; a restart may resend the last event. Each body has a
  stable `id` (`<session_id>:<sequence>`, also in `X-Custody-Event-Id`) for
  deduplication.
- Timeouts, connection errors, 5xx, 408 and 429 are retried with capped
  exponential backoff and jitter. When attempts run out, the exporter stops
  without advancing and retries later: nothing is dropped because the
  destination is down. Redirects are not followed and, like 401/403/404/405/
  407/410/421, stop without advancing, because they mean misconfiguration.
  Other 4xx responses discard the event and count it in `discarded`.
- The URL must be http(s), https outside loopback, with no credentials, query
  string or fragment. The secret comes only from `CUSTODY_WATCH_WEBHOOK_SECRET`.
- `X-Custody-Signature: sha256=<hex>` is HMAC-SHA256 over
  `<X-Custody-Timestamp>.<body>`. Receivers should check it in constant time and
  reject stale timestamps (`custody_watch.webhook_export.verify_signature`).
- The body carries only relational fields: event kind, times, track, bag and
  group IDs, and allow-listed evidence numbers. Unknown fields, images and paths
  are never sent. Lifecycle records are not forwarded.
- Counters (`sent`, `discarded`, `attempts`, `retries`, `invalid_records`,
  `stalled`, delivery latency, `backlog_bytes`) are printed as one JSON line on
  exit or every `--stats-every` seconds; they hold no event content.

One exporter follows one session; start another for the next run.

## Results so far

The full record of perception measurements, the generated-footage run, the real-footage runs and the evaluation harness is in [EVALUATION_HISTORY.md](EVALUATION_HISTORY.md), moved there unchanged. In short, with every number cited to its source in that file:

- **Perception limits the system.** On CAVIAR at 384×288 the detector found 1 of 1,686 annotated suitcases; at 720p on the generated gate clip the same weights track the suitcase.
- **Generated gate theft:** the thief is the only top-severity item in the queue. One generated clip is one sample, not evidence about real thefts.
- **Real staged thefts (MEVA):** 4 of 4 missed, because the detector never saw the bag at rest. False top-severity accusations on the same footage went from five to zero. No result file is versioned, so this cannot be reproduced from a clone (see [EVALUATION_HISTORY.md](EVALUATION_HISTORY.md#real-footage-meva-and-ucf-crime)).
- **P_miss for theft has no measured value**, because no dataset available to the project contains a measurable positive of that class.

Oracle replays (boxes and IDs from annotation) do not validate a detector, computed association or custody; see [PUBLIC_DATASET_VALIDATION.md](PUBLIC_DATASET_VALIDATION.md) for the multi-camera public-dataset limits.

### Synthetic scenario benchmark

`scripts/benchmark_scenarios.py` runs the custody logic on generated scenarios whose correct answer is known by construction (modules `src/custody_watch/scenario*.py`). It has 11 scenarios, each run at 3, 10 and 25 fps: 33 runs per system, without noise and without a seed. As of 2026-11-25 the system is right in 33 of 33 runs; a naive distance baseline is right in 24 of 33.

This measures the logic on positions the generator produces. It does not demonstrate a detector, computed association or real video, and these counts are not a performance claim for real footage.

In `sit_beside_then_take` the owner sits within reach of the bag while it is taken. The removal rule keeps custody while a strong member of the owning party is within `owner_search_radius_m` of the bag's current position, so the accusation deadline for this scenario follows from that rule and the scene geometry: the time for the bag to leave the owner's reach and move one `moved_threshold_m` step, plus `carry_confirm_s`, plus two frames at the minimum frame rate (4.08 s with the default config). The other accusation deadlines are unchanged.

The output JSON goes to `outputs/`, which is gitignored, so no result file is linked. To reproduce, from a checkout (the output path must be new; the script never overwrites):

```powershell
.venv\Scripts\python.exe scripts/benchmark_scenarios.py --output outputs/scenario-benchmark.json
```

`--fps` (default 3, 10 and 25), `--scenarios` (a subset by name), `--noise`, `--seeds` and `--noise-levels` are optional; the counts above come from the default invocation without `--noise`.

The animation at the top of this README comes from `scripts/render_demo.py`: it feeds one of these scenarios (default `companion_takes`, 10 fps, no noise) frame by frame to the system and to the naive baseline and draws only what each has emitted by that frame. `--scenario` picks another scenario, `--seed` applies the `leve` noise with that seed, and `--mp4` also writes a video through OpenCV:

```powershell
.venv\Scripts\python.exe scripts/render_demo.py --gif assets/demo/companion_takes.gif
```

With seeded noise (schema 2) the script reports, per variant, principle, fps and noise level, the mean hit rate over seeds and a 95% Student-t interval over seeds (clipped to [0, 1]; no interval with one seed). One run, `outputs/custody-scenarios-seeds-ic-2026-11-25.json` (not versioned, `outputs/` is gitignored): synthetic mode, 11 scenarios, seeds 0-9, commit `9dd9c70`, 1 run per seed, with `--fps 3 10 25 --noise --seeds 0 1 2 3 4 5 6 7 8 9 --noise-levels leve moderado forte`. Mean hit rate of the system, aggregated over principles (interval over 10 seeds):

| fps | none | `leve` | `moderado` | `forte` |
|---|---|---|---|---|
| 3 | 1.000 | 0.991 [0.970; 1.000] | 0.927 [0.900; 0.955] | 0.609 [0.503; 0.716] |
| 10 | 1.000 | 0.955 [0.909; 1.000] | 0.945 [0.912; 0.979] | 0.573 [0.471; 0.675] |
| 25 | 1.000 | 0.973 [0.941; 1.000] | 0.873 [0.827; 0.918] | 0.573 [0.504; 0.642] |

The naive baseline falls to 0.064-0.155 at `forte`. The `moderado` and `forte` levels were set by judgement, not calibrated against a real detector, and the interval covers only the variation of the seeded noise over this fixed set of scenarios.

#### Second baseline: owner by smallest mean distance

`src/custody_watch/scenario_baseline_mean.py` adds a second reference (`baseline_dist_media` in the JSON). It changes one rule of the naive baseline: the owner is the person with the smallest mean distance to the bag over the 2 s window that ends when the bag stops, instead of the person nearest at that instant. Abandonment, removal and thresholds are the naive baseline's, taken from the same `Config`. It uses only positions and time, no internal state of the system. The 2 s window is the one in Yang et al., arXiv 1810.11348 (section II-C, checked against the paper's PDF); it was not tuned on the scenarios. This is not a reproduction of that method: there is no re-ID or event classifier, and the abandonment thresholds are the project's (3 m, 25 s), not the paper's (3 m, 30 s).

Result: [`validation/cenarios-baseline-dist-media-2026-12-01.json`](validation/cenarios-baseline-dist-media-2026-12-01.json), schema 3, synthetic mode, 11 scenarios, seeds 0-9 (10 seeds per noisy cell, 1 run without noise), commit `5c8b97f`, produced by `.venv\Scripts\python.exe scripts/benchmark_scenarios.py --sem-execucoes --output validation/cenarios-baseline-dist-media-2026-12-01.json --fps 3 10 25 --noise --seeds 0 1 2 3 4 5 6 7 8 9 --noise-levels leve moderado forte` (about 1.5 minutes on CPU). `--sem-execucoes` drops the per-run detail so the file stays under the 1 MB hook limit (about 250 KB); without it the same command writes the full 2.9 MB JSON, and the aggregates are identical (checked). Mean hit rate aggregated over principles, 95% Student-t interval over seeds; the three variants see the same frames:

| fps | noise | naive baseline | mean-distance baseline | system |
|---|---|---|---|---|
| any | none | 0.727 | 0.727 | 1.000 |
| 3 | `leve` | 0.727 [0.727; 0.727] | 0.727 [0.727; 0.727] | 0.991 [0.970; 1.000] |
| 10 | `leve` | 0.718 [0.698; 0.739] | 0.727 [0.727; 0.727] | 0.955 [0.909; 1.000] |
| 25 | `leve` | 0.709 [0.658; 0.760] | 0.736 [0.716; 0.757] | 0.973 [0.941; 1.000] |
| 3 | `moderado` | 0.600 [0.493; 0.707] | 0.709 [0.629; 0.789] | 0.927 [0.900; 0.955] |
| 10 | `moderado` | 0.682 [0.636; 0.728] | 0.718 [0.681; 0.755] | 0.945 [0.912; 0.979] |
| 25 | `moderado` | 0.736 [0.699; 0.773] | 0.736 [0.716; 0.757] | 0.873 [0.827; 0.918] |
| 3 | `forte` | 0.118 [0.031; 0.205] | 0.282 [0.178; 0.386] | 0.609 [0.503; 0.716] |
| 10 | `forte` | 0.155 [0.044; 0.265] | 0.418 [0.284; 0.553] | 0.573 [0.471; 0.675] |
| 25 | `forte` | 0.064 [0.020; 0.108] | 0.264 [0.192; 0.335] | 0.573 [0.504; 0.642] |

What the data show: without noise the mean-distance baseline is right in 24 of 33 runs, the same count as the naive one; the system is right in 33 of 33. Under `leve` and `moderado` noise the two baselines are close: their intervals overlap in every cell (the largest mean difference is 0.109, at 3 fps `moderado`). Under `forte` noise the mean-distance baseline has the higher mean at all three fps; its interval is disjoint from the naive one at 10 and 25 fps and overlaps it at 3 fps ([0.178; 0.386] against [0.031; 0.205]). It stays below the system, but at 10 fps its interval [0.284; 0.553] overlaps the system's [0.471; 0.675]. The system columns reproduce the table above. The noise levels are declared, not calibrated, and the intervals cover only the variation of the seeded noise over these 11 fixed scenarios.

#### Ablation by principle

Each variant switches off exactly one rule, only inside the benchmark (`src/custody_watch/ablation.py`, keyword argument `ablations` of `run_session`; there is no `config/*.json` key and no `serve`/`watch` option, and a test enforces it): `sem_p1` lets prolonged static proximity grant a strong bond (default: weak); `sem_p2` stops using position to resolve bag identity (no re-adoption of a new track over an occluded anchor, no id swap by position), so the track id decides; `sem_p3_no_raio` (called "sem P3" in the table) makes the system pick a candidate (nearest anchor or person; lowest id at the occlusion timeout) where it would declare `AMBIGUA` and stay silent, but only among candidates the full system would also recognise; with no candidate at all, including a bag that moves with nobody within `owner_search_radius_m` (3 m), the abstention stays. The earlier variant `sem_p3` (the one in the 2026-12-02 file) differs in that case alone: it accuses the nearest person wherever they are. The variants are scored like the system (all categories) on the same frame streams as the full system and the baselines.

Result: [`validation/cenarios-ablacao-2026-12-03.json`](validation/cenarios-ablacao-2026-12-03.json), schema 4, synthetic mode, 11 scenarios, seeds 0-9 (10 seeds per noisy cell, 1 run without noise), commit `2273923`, produced by `.venv\Scripts\python.exe scripts/benchmark_scenarios.py --sem-execucoes --output validation/cenarios-ablacao-2026-12-03.json --fps 3 10 25 --noise --seeds 0 1 2 3 4 5 6 7 8 9 --noise-levels leve moderado forte --ablacao` (a few minutes on CPU). Compared with the 2026-12-02 file, it adds three variants of the P3 switch (`sem_p3_menor_id`, `sem_p3_maior_id`, `sem_p3_no_raio`); the 432 per-seed cells of the earlier file, including `sem_p3`, are identical in this one. Drop = system hit rate minus variant hit rate, per seed, mean with a 95% Student-t interval over the 10 paired differences (aggregates `agregados.ablacao`). Table at 10 fps; 3 and 25 fps are in the file. "P1/P2/P3" is the scenario bucket of the switched-off principle (3, 2 and 2 scenarios; small counts), "total" is all 11 scenarios.

| Variant (off) | Bucket | Noise | System | Variant | Drop, 95% CI (paired) |
|---|---|---|---|---|---|
| `sem_p1` | P1 | sem_ruido | 1.000 | 0.333 | +0.667 no CI (1 run) |
| `sem_p1` | P1 | leve | 0.867 | 0.333 | +0.533 [+0.410, +0.656] |
| `sem_p1` | P1 | moderado | 0.933 | 0.800 | +0.133 [-0.068, +0.334] |
| `sem_p1` | P1 | forte | 0.533 | 0.533 | +0.000 [+0.000, +0.000] |
| `sem_p1` | total | sem_ruido | 1.000 | 0.818 | +0.182 no CI (1 run) |
| `sem_p1` | total | leve | 0.955 | 0.809 | +0.145 [+0.112, +0.179] |
| `sem_p1` | total | moderado | 0.945 | 0.909 | +0.036 [-0.018, +0.091] |
| `sem_p1` | total | forte | 0.573 | 0.573 | +0.000 [+0.000, +0.000] |
| `sem_p2` | P2 | sem_ruido | 1.000 | 0.500 | +0.500 no CI (1 run) |
| `sem_p2` | P2 | leve | 1.000 | 0.500 | +0.500 [+0.500, +0.500] |
| `sem_p2` | P2 | moderado | 1.000 | 0.350 | +0.650 [+0.477, +0.823] |
| `sem_p2` | P2 | forte | 0.650 | 0.100 | +0.550 [+0.237, +0.863] |
| `sem_p2` | total | sem_ruido | 1.000 | 0.818 | +0.182 no CI (1 run) |
| `sem_p2` | total | leve | 0.955 | 0.773 | +0.182 [+0.182, +0.182] |
| `sem_p2` | total | moderado | 0.945 | 0.764 | +0.182 [+0.138, +0.225] |
| `sem_p2` | total | forte | 0.573 | 0.436 | +0.136 [+0.066, +0.207] |
| `sem_p3_no_raio` | P3 | sem_ruido | 1.000 | 0.500 | +0.500 no CI (1 run) |
| `sem_p3_no_raio` | P3 | leve | 1.000 | 0.500 | +0.500 [+0.500, +0.500] |
| `sem_p3_no_raio` | P3 | moderado | 0.850 | 0.600 | +0.250 [+0.061, +0.439] |
| `sem_p3_no_raio` | P3 | forte | 0.650 | 0.650 | +0.000 [+0.000, +0.000] |
| `sem_p3_no_raio` | total | sem_ruido | 1.000 | 0.909 | +0.091 no CI (1 run) |
| `sem_p3_no_raio` | total | leve | 0.955 | 0.864 | +0.091 [+0.091, +0.091] |
| `sem_p3_no_raio` | total | moderado | 0.945 | 0.900 | +0.045 [+0.011, +0.080] |
| `sem_p3_no_raio` | total | forte | 0.573 | 0.573 | +0.000 [+0.000, +0.000] |

What the data show (10 fps unless stated; same file): without noise, switching off any principle changes the verdict of 2 scenarios for `sem_p1` and `sem_p2` and 1 for `sem_p3_no_raio` (total 0.818, 0.818, 0.909 against 1.000; single run, no interval). Under `leve` noise the intervals of the drop exclude zero for all three variants, in the principle's own bucket and in the total. Under `moderado` noise `sem_p1` does not separate from the full system (drop +0.133 [-0.068; +0.334] in P1, +0.036 [-0.018; +0.091] in total), while `sem_p2` and `sem_p3_no_raio` still do. Under `forte` noise `sem_p1` has drop exactly 0 in every seed at the three frame rates: with this noise the system and the variant score identically on these scenarios, so the data neither support nor refute P1 there. `sem_p3_no_raio` also has drop exactly 0 in every seed at 10 and 25 fps under `forte`, in the P3 bucket and in total; at 3 fps its interval contains zero (total +0.027 [-0.004; +0.059], P3 bucket +0.150 [-0.023; +0.323]). `sem_p2` at 25 fps `forte` in the P2 bucket has an interval that contains zero ([-0.050; +0.450]); at 3 and 10 fps it does not. The P1/P2/P3 buckets hold 2 or 3 scenarios each, so a per-principle rate moves in steps of a third or a half; the interval covers seed noise over this fixed scenario set, not other scenarios. `sem_p2` also changes `new_track_between_occluded`, a P3-bucket scenario, so principles do not act on disjoint scenarios. The drop was not tested with other noise models, and positions are synthetic: this does not show detector or tracker behaviour.

Which P3 variant counts as "sem P3" changes the result under noise. `sem_p3` total drop at 10 fps under `forte` is +0.109 [+0.049; +0.169], against +0.000 [+0.000; +0.000] for `sem_p3_no_raio`; choosing between candidates by lowest or highest id instead of by distance changes none of the 72 cells. The explanation of this and of two other results that looked wrong at first (the exact 0 of `sem_p1` under `forte`, and the coupling of P2 and P3 in one scenario), with the tests that fix them, is in [EVALUATION_HISTORY.md](EVALUATION_HISTORY.md#ablation-by-principle-three-findings).

## Stack

Python ≥3.11 · [uv](https://docs.astral.sh/uv/) · YOLO26 behind a swappable `Detector` interface · OpenCV · Pillow

## Licence

[AGPL-3.0](LICENSE), inherited from Ultralytics. The `Detector` interface exists partly so that swapping to an Apache-2.0 model (RF-DETR, D-FINE) stays a contained change.

See [SECURITY.md](SECURITY.md) for vulnerability reporting and the HTTP servers' threat model,
[PRIVACY.md](PRIVACY.md) for what the software processes and stores, and
[CITATION.cff](CITATION.cff) for how to cite it.
