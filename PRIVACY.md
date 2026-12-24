# Privacy

This document describes what the software does with data. It is not legal
advice and does not establish or guarantee compliance with LGPD, GDPR or any
other law for a given deployment. Lawfulness, notices, retention periods and
access control are decisions for whoever deploys it.

## Purpose

custody-watch ranks luggage custody changes in surveillance video for a human
operator. The question it asks is whether the person leaving with a bag is
from the group that set it down, not who a person is.

## What it does not do

- No face recognition, no biometrics, no identity database. A pre-commit hook
  (`sem-reconhecimento-facial` in `.pre-commit-config.yaml`) rejects imports of
  `insightface`, `face_recognition`, `deepface`, `facenet`, `dlib` and
  `mediapipe` under `src/`. This is a static import check, not a runtime
  guarantee about what a deployer adds.
- No automated accusation. The output is a ranked queue for a human; the
  project's stated scope excludes automated decisions without human review
  (`CONTRIBUTING.md`).
- Flags describe relations between people and bags, not personal attributes.

## Appearance matching (re-ID)

To reconnect a track that fragments during one run, `src/custody_watch/reid.py`
computes a 48-dimension colour histogram (HSV, upper and lower body halves) per
person crop. It is not a face or body-shape embedding. Its docstrings state
that it is scoped to a session and discarded when processing ends. The
signatures are held in process memory by `TrackLinker`, and the event journal
does not write them (README, "Incremental journal and retention").

By default they stay in memory until the session ends. With
`--archive-terminal-bags` they are dropped earlier, once a person track has
been out of view for `--alias-idle-s` seconds (default 60) and is past the
reach of a reconnection (`reid.max_gap_s`, default 30): the signature is
discarded, not written anywhere, and only the rest of the window (timestamps,
last ground position, creation order) goes to the archive. A track that
vanished before completing its profile is forgotten the same way, with nothing
written. A signature therefore outlives the person's last sighting by at most
`--alias-idle-s` + `reid.max_gap_s` + `reid.max_settle_s` (90.5 s by default)
of session time, while frames keep arriving.

## What goes to disk

| Data | When | Notes |
|---|---|---|
| Event journal (`.jsonl` parts) | Only with `--journal-dir` | Event records: numeric track and bag IDs, timestamps, evidence numbers, operator-pointing marks. No frames, appearance descriptors, camera URLs or personal paths. Clocks are local, not UTC. |
| Terminal bag archive (SQLite) | Only with `--archive-terminal-bags`, which requires `--journal-dir` | Snapshots of bags in a terminal state, plus track aliases (including aliases of open bags not observed for `--alias-idle-s` seconds, default 60), plus groups that own no open bag and whose members were all out of view for that window: group ID, member track IDs and bond strength (strong/weak), removed from the file when a member reappears; plus, for tracks not observed for that window, the last accepted observation used by the speed plausibility check (track ID, class, ground position in metres and timestamp), removed when that track reappears; plus, for person tracks not observed for that window, their re-ID window's first and last timestamps, last ground position in metres and creation order, removed when that track reappears (its appearance signature is discarded first, never written, and the archive refuses a window that still holds one); one new file per segment. No appearance descriptors. |
| Purge marker and log (`retention.json`, `retention-log.jsonl`) | Only when the optional purge runs | Where each session resumes after removed parts; counts, ranges, bytes and session IDs per run. No event content, track, bag or segment IDs. |
| Operational log (JSON lines on stderr) | Only with `serve.py --log-json` | Events `inicio`, `latencia`, `fim`. Numbers only: per-stage latency, effective FPS, dropped-frame counts, window sizes, booleans. Source URL, paths, frames, boxes, track/bag/person IDs and free text are never written; the formatter drops any non-numeric field and any event outside that list (`src/custody_watch/log_estruturado.py`, `tests/test_log_estruturado.py`). Where stderr goes is the deployer's decision. |
| Annotated GIF clips | When `review.py` / `build_report.py` run | Written under a `clipes/` folder. They are cut from the video, so they contain whatever the footage shows. |
| Review page (HTML) | When the report scripts run | Embeds the selected clips as base64. Size budget defaults to 15,000,000 bytes. |

Without `--journal-dir`, live events stay in RAM, limited to the most recent
`--event-tail` events (default 1000); the live command says that disk
recording is disabled.

## Retention

By default the software deletes nothing. The live command never purges: journal
sessions are never overwritten or pruned and terminal archives only grow.
Rotation only splits the journal into parts (`--journal-part-records`, default
10000 records); it is not a retention limit. Source footage, clips and reports
are yours to protect and delete; nothing below touches them.

The operator queue lives only in memory. By default a flagged person stays in it
until the session ends. With `--archive-terminal-bags`, a person out of view is
dropped from it one hour after their latest flag. That default is four times
`flags.tau_s`, so a config that raises the decay constant also lengthens it (up
to 8 hours at the 7200 s limit); `--queue-max-age-s` sets it explicitly.

An optional purge runs as a separate command, and only with a policy the
deployer chooses. There is no default period; picking one is the deployer's
decision:

```powershell
.venv\Scripts\python.exe -m custody_watch purge outputs/journal --max-age-days 30 --max-bytes 5000000000 --dry-run
```

What it does (`src/custody_watch/journal_retention.py`, tested in
`tests/test_journal_retention.py` with an injected clock):

- Without `--max-age-days` and `--max-bytes` it refuses and removes nothing; the
  library call with an empty policy reads and writes nothing.
- Age is file modification time against the system clock. Size counts journal
  parts and `terminal-*.sqlite` files (with SQLite side files) under the
  journal directory, not `retention.json` or the purge log. Over the size
  limit, the oldest eligible files go first until the total fits.
- Journal parts leave only as a contiguous prefix of a session, and only if
  closed: the highest-numbered part of every session is always kept, because
  the writer may still hold it open. A part that closes while a purge runs is
  not removed by that run.
- A `terminal-SEGMENT.sqlite` file leaves whole, only when its segment is not
  open at the end of that session's journal. The archive of a segment still in
  progress, with its tombstones and track aliases, is never touched, even when
  the journal parts that recorded those bags were removed. Rows inside an
  archive are never deleted. Moving idle track aliases from RAM into the
  archive of the open segment is a separate, in-process step; the purge does
  not touch it.
- Before deleting, it writes `retention.json` in the session (where the journal
  resumes) and validates the remaining parts with it. The journal reader honours
  that marker. If a run is interrupted, the next run removes the parts the
  marker already declared and nothing else.
- Each run appends to `retention-log.jsonl` in the journal directory a `planned` line before
  deleting and a `completed` line after: counts, part and sequence ranges,
  modification-time ranges and bytes, per session ID. It does not write event
  content, track, bag, person or segment IDs.
- If the system clock is behind the newest file, age is ignored for that run
  (`clock_behind` in the log). A clock set forward is not detected and makes
  files look older.

What it does not do: it does not erase the bytes on the storage medium
(deletion is a filesystem unlink), touch backups or copies, read webhook export
cursors (export before the purge removes a part, or a cursor pointing at a
removed part stops advancing), purge a session whose journal fails validation,
remove the last part of a session that crashed without closing, or change what
the live process holds in memory. The resident objects reported by the live
command (`journal.bag_retention`) and the disk totals in the purge log are
separate measurements. Purging is one process at a time; running two at once is
not supported.

## Latency metrics

The live screen keeps, in memory, the durations of the last 300 frames per processing stage (detector, session, screen publishing), the times when frames finished, and how many frames the camera dropped because the detector was busy (a count). `GET /metricas` serves their summary (median, p95, max, effective FPS) as numbers only. It sits behind the access token like `/estado`; `/healthz` stays minimal. Nothing is written to disk by this feature; the optional log above is the only way it leaves the process.

## Network exposure

The live screen streams annotated video. See `SECURITY.md`: without the
`CUSTODY_WATCH_TOKEN` access token it has no authentication, and it refuses to
listen off loopback without that token and TLS.
