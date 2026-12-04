# Evaluation history

Perception measurements, generated-footage and real-footage runs, and the evaluation harness record, moved verbatim from the [README](README.md), plus the explanation of the per-principle ablation findings (last section). Numbers, caveats and source citations are unchanged. For the current status and a short summary, see the README; for multi-camera public-dataset evidence, see [PUBLIC_DATASET_VALIDATION.md](PUBLIC_DATASET_VALIDATION.md).

## Perception: measured, and not where we thought

`YoloDetector` existed, was tested against a fake, and had never once been instantiated. Every result this project produced came from ground-truth boxes. Running it changed what the project thinks it is — twice.

### On CAVIAR, at 384×288

```
             annotated   found   recall
person            5493    1677    30.5%
suitcase          1686       1     0.1%
```

**One hit in 1,686.** At 384×288 the detector is effectively blind to luggage, and loses 70% of the people too.

The useful part is that recall tracks box height, cleanly:

| clip | box height | person recall |
|---|---|---|
| LeftBag_PickedUp | 39 px | **63.8%** |
| LeftBag | 33 px | 25.7% |
| LeftBox | 27 px | 15.8% |
| LeftBag_AtChair | 26 px | 23.6% |

Luggage sits between 9 and 22 px and returns 0% in three of the four clips.

That confirms by measurement a requirement that had only been derived geometrically: a 55 cm suitcase needs about 40 px, which works out to 73 px/m. Measured, 39 px gives 64% and anything under 33 px falls below 26%. Two independent routes, same number.

On this data, perception dominates everything downstream, and none of the numbers below say anything about whether the system can see.

### At 720p, the same weights

On the 40-second gate clip, the same weights file finds the suitcase in **1,223 frames** with a median box height of **166 px**, and holds it through two ID switches while it is being carried away.

The 0.1% is a property of a 2004 dataset at 384×288, not of the detector. Which means the sentence this README led with — *the detector cannot see luggage* — was true about the material and false about the tool.

### Which axis actually breaks the logic

"How good does perception have to be" is not answered by measuring the detector. It is answered by degrading the input and watching the logic fail, one axis at a time, with the other axis clean — the measured person noise alone destroys the pipeline, so sweeping both at once measures nothing.

The column that decides is **retained**: how many of the true events of a clean run survive. Under noise the system does not cry wolf, it **goes mute**, and a false-alarm rate of zero produced by silence reads exactly like success.

> **Reproducibility.** Source: [`validation/envelope-ruido-2026-12-01.json`](validation/envelope-ruido-2026-12-01.json), produced by `scripts/envelope.py --seeds 1 2 3 4 5 6 7 8 --data <CAVIAR baixado> --output validation/envelope-ruido-2026-12-01.json` at commit `b9850cf` (clean tree). Mode: annotated CAVIAR (ground-truth boxes) with declared synthetic noise, 4 clips, seeds 1-8, 8 runs per point, 12-frame drop bursts, one axis swept with the other clean. It says nothing about a detector, tracker or computed association. The figures from before #134 (person 80%: 0.8 ownerships, 17% retained; bag 40%: 75%) had no recorded seed, commit or output; the sweep was not run at the original commit and the new figures do not reproduce them, so the old figures are **not reproduced** and are replaced below. The same sweep at commit `7201d3b` (`outputs/envelope-ruido-2026-11-25.json`, not versioned) gives identical per-point results.

| person detections lost | ownerships (of 4) | events retained | |
|---|---|---|---|
| 0% – 40% | 3.9 – 4.0 | 96 – 100% | operates |
| 80% | 2.6 | 58% | operates |

| bag detections lost | ownerships | events retained | |
|---|---|---|---|
| 0% – 20% | 4.0 | 100% | operates |
| 40% | 4.0 | 96% | operates |
| 80% | 2.2 | 33% | mute |

Position error is survivable to 8 px on either axis: 96% retained for people, 79% for bags. False alarms per minute are 0 at every point.

**The two axes do not break in the same place.** In this sweep, losing 80% of person detections keeps 58% of the true events (above the 50% line the script uses for "mute"), while losing 80% of bag detections keeps 33%. Where each axis crosses the line between 40% and 80% was not measured; no intermediate point exists. An earlier version of this text said both halves break around 40% of detections lost; the data above does not support that. What the data does show about the older version of this system is unchanged in kind but also unverified here: it was reported to break at **5% of person detections lost**, losing 40% of ownership with it, because ownership hung on the single frame in which a bag was first seen (see [Defects no dataset could expose](#defects-no-dataset-could-expose)).

That is not the same as "the logic half is fine" — it had four serious defects that no dataset could have shown, and a fifth that only a full-length scene could. See [Defects no dataset could expose](#defects-no-dataset-could-expose).

## The first footage that is not a dataset

Forty seconds of a boarding gate, generated with Veo: a couple arrives with a suitcase, stops, looks at their phones. A man in black enters from the right and walks off with the bag while they keep looking down.

It is not real footage, and it is not evidence about real thefts. It is the first time both halves of this system ran together on something nobody annotated by hand.

**The first run put the owner at the top of the queue,** accused of stealing his own suitcase two seconds after walking into frame, with a random traveller second and the thief eighth. Every traveller who enters pulling a bag was that case — in an airport, nearly everyone.

The cause was one line. Ownership was decided in the single frame where a bag first appeared; people only exist for the logic after their re-ID settles; so the bag was born orphan, and an orphan bag that moves resolves as removal by a stranger.

The fix changed what the registry *is*. It is now **a registry of anchors**: a bag enters only after it has stayed put, because rule P2 says position is identity *precisely because a stationary bag does not teleport*, and a bag in transit has no such property. And ownership is now **the deposit** — whoever was within reach when the bag arrived at the place where it came to rest.

| | before | after |
|---|---|---|
| `bag_appeared` | 20 | **6** |
| `bag_ambiguous` | 3 | **0** |
| the owner | **1st in the queue, N3** | not in the queue at all |
| the thief | 8th, N2 "touched a bag" | **N3, named, with the right bag and the right owner group** |
| review page | 142 MB | 22.6 MB |

The theft comes out as one line of log:

```
34.67  bag_removed_by_stranger  bag=12  subj=533  party=2
```

Two seconds after the bag started moving, across two tracker ID switches that anchor re-adoption recovered at 2 cm and 35 cm.

**What it does not prove.** One staged clip is one sample, and a generated one: no real sensor noise, no compression artefacts, no crowd. The false alarms that remain in that run are all bags in the *background*, which a uniform scale reads as standing still — a calibration failure, not a logic one, and the reason the tool now refuses to stay quiet about it. The theft survives a 5× range of scale error. The noise does not.

> **Reproducibility.** No result file for this generated-gate clip is versioned in the repository; the figures above cannot be reproduced from a clone.

## Real footage: MEVA and UCF-Crime

[MEVA](https://mevadata.org/) is the dataset behind the NIST ActEV challenge — the same programme whose `P_miss @ RFA` metric this project uses. It is staged by actors, on real cameras, CC BY 4.0. Of its 2,212 annotated clips, **four contain a bag being stolen and one a bag being abandoned**. [UCF-Crime](https://www.crcv.ucf.edu/projects/real-world/) is 1,900 unfiltered surveillance videos; searching all 23,542 sentences of its [UCA](https://github.com/Xuange923/Surveillance-Video-Understanding) descriptions, one involves a suitcase.

> **Reproducibility.** No result file for the MEVA runs below is versioned in the repository (`validation/` holds only the multi-camera and contact records); the figures cannot be reproduced from a clone.

| clip | what happens | did the detector see the bag? | result |
|---|---|---|---|
| UCF-Crime `Stealing057` | someone rifles through a suitcase left in a waiting hall | yes | right owner, unattended at the right time; the man rifling through it gets no flag (#49) |
| MEVA bus 13:15 | bag theft | **no** — cut off by the bottom of the frame | missed |
| MEVA school G421 | bag theft | **no** — dark, against the light | missed |
| MEVA bus 14:55 | bag theft | **no** — dark bag on a dark bench | missed |
| MEVA bus 15:10 | bag theft | **no** | missed |
| MEVA bus 15:15 | abandonment | yes | not recognised as abandonment; the person who left it gets a contact flag at the right moment |

**`P_miss` on real bag thefts: 4 of 4.** Not one of them reached the logic. At minimum confidence, YOLO does see *something* where each bag sits — at 1–9%, confused with a chair, a bench, a laptop. Lowering the threshold would make the chairs luggage too.

### The false accusations were the logic's, and are gone

The same footage produced five false top-severity accusations, and all five were bags passing the rest test without having been put down:

- **cut off by the frame border** — the foot of the box becomes the edge of the image, so the projection never moves. One of these made the thief the owner of the bag he was carrying.
- **too small** — below 40 px a bag's position on the floor is detector noise
- **carried** — a backpack on someone standing still stands still too. Stopping is not depositing.

Each is now a veto on becoming an anchor, answered in pixels before projection (#48). **Five false accusations became zero**, and on the generated clip the thief became the only top-severity item at the scale used all along.

### A better detector sees the bags, and still does not catch the thefts

On the 32 frames before the four thefts, at a matched level of extra detections:

| detector | bag found | thefts where the bag is seen | CPU time per frame |
|---|---|---|---|
| YOLO26s (current) | 1/32 | 1/4 | 0.09 s |
| YOLO26x | up to 11/32 | 2/4 | 0.46 s |
| OWLv2, open vocabulary | 19/32 | 4/4 | 4.30 s |

OWLv2 sees the bags. Plugged into the pipeline it still catches none of the thefts, and adds false accusations — sampled every 2 s it fabricates stillness between samples, and even at 5 frames a second the bag flickers around threshold at rest, vanishes at the moment it is picked up, and jumps too far between frames once carried for anything to connect it back to its anchor. The measurements are in #51.

On this footage the gap is not one component. It is the handover between *seeing a bag sit* and *seeing the same bag leave*, and that handover is where the next work is.

## Evaluation

Not mAP. **P_miss @ RFA** (miss probability at a given false-alarm rate per minute), the NIST ActEV standard for this problem family, plus ranking quality — where the true event lands in the queue.

**P_miss for theft has no measured value, because no positive event of that class exists to miss.**

PETS2007 was the intended benchmark: it had a labelled attended-luggage-removal scenario and shipped camera calibration. As of August 2026 every host is gone — `cvg.reading.ac.uk` does not resolve, the Reading FTP mirrors refuse connection, `pets2006.net` and `pets2007.net` are dead, and the Wayback snapshot only archives the HTML, not the `ftp://` payloads.

[CAVIAR](https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/) is what remains, and it annotates the bag as its own tracked object. It contains **no theft**: in every clip the person who retrieves the bag is the one who left it, with the track fragmenting in between. It also has no camera calibration, and the standard pedestrian-height fit does not converge on that wide-angle overhead lens — so distances come from a single global scale and carry roughly 30% error.

What that does allow measuring is how often the system invents a theft where none happened. Over 3.2 minutes with zero real thefts:

```
false alarms:  0 without re-ID  ->  0 with re-ID
per minute:    0.00             ->  0.00
```

That was `0.63 → 0.31` before the occlusion work, and the improvement is real — but **the zero is not as good as it looks, and the caveat is the point.** The legitimate `bag_removed_by_owner` events stopped firing too, because both clips that had one end inside the 30 s occlusion timeout. Part of that zero is correct suppression; part of it is material too short to resolve anything. Reported together, or not at all.

### The benchmark cannot express the protocol

The 3 m / 25 s thresholds come from the PETS2007 protocol. Derived from CAVIAR's own XML, the longest abandonment in the entire dataset lasts **13.3 seconds**:

```
LeftBag            39.2s -> 52.5s  (13.3s, someone came back)
LeftBag_AtChair    21.5s -> 33.2s  (11.7s, someone came back)
LeftBag_PickedUp   27.4s -> 38.5s  (11.1s, someone came back)
LeftBox            29.8s -> 34.5s  ( 4.6s, annotation ends)
```

None of the four is an instance of the event at 25 s. Emitting nothing is the **correct** behaviour, and a `P_miss` computed there would measure clip length, not the system. So `evaluate.py` refuses:

```
RECUSANDO calcular P_miss: nenhum dos anotados e medivel a 25.0s.
O maior abandono anotado dura 13.3s.
```

Exits 1. The refusal *is* the result — it is the measure of how far this dataset is from the question.

Whether a dataset can express a protocol's positive class is itself a function of the protocol's parameters, and nobody reports it.

### What the harness does prove

At 10 s, a threshold CAVIAR can express:

```
clipe                  anotados  medivel  curto  incerto  acertos  perdidos  espurios   atraso
LeftBag                       1        1      0        0        1         0         0   +10.6s
LeftBag_AtChair               1        1      0        0        1         0         0   +10.0s
LeftBag_PickedUp              1        1      0        0        1         0         0   +10.0s
LeftBox                       1        0      0        1        0         0         0

P_miss @ RFA 0.5/min : 0.00      positivos medidos: 3      falsos alarmes: 0
```

(Tooling speaks Portuguese; the README does not. `medivel` / `curto` / `incerto` are the three verdicts on an annotated positive — measurable, too short to be an instance at this threshold, or cut off before it could be judged. That third one is the one that matters: without it, "we cannot tell" is silently counted as "the system missed it", which is the easiest way to manufacture a bad `P_miss` out of short material.)

Three positives carry a confidence interval of roughly ±40 pp, so `0.00` is not a claim about the system. What it proves is that the harness runs end to end on real annotation.

The lag column earns its own note: **+10.0 and +10.6 — the threshold in use, plus the time it takes to confirm the bag is at rest**, because the event fires when the state *completes* its duration. A symmetric ±2 s matching window would mark all three as missed *and* spurious at once, producing `P_miss = 1.0` with no relation to the system. That was an argument in the spec; now it is a measurement.

`LeftBag` is the one that carries the extra 0.6 s: it is the only clip where the bag is *placed* on camera rather than already sitting there, so the two seconds the registry spends confirming it is at rest land inside the measured lag. The spurious column is empty for the first time — the one entry it used to carry was a bag that had left the scene with its owner being reported as unattended, which is now suppressed as uncertainty rather than counted as evidence.

### Defects no dataset could expose

The logic half was carrying four chained defects that CAVIAR cannot show, because in none of its clips does anyone stand in front of a stationary bag for long enough.

A passer-by occluding a bag for 0.2 s produced a top-severity theft accusation against them; the bag then died, erasing the genuine abandonment; and a theft committed in plain sight emitted nothing at all, because removal was only ever detected by *disappearance*. The ranked queue — the system's entire output — listed the innocent bystander and never mentioned the thief.

All four were found by a twelve-line synthetic scenario run against `run_session`, and are fixed.

### And a fifth that only a full-length scene could

The four above are about what happens *around* a bag that is already established. The fifth was about how a bag becomes established at all, and neither a synthetic scenario nor an annotated dataset could show it, because both hand the system a bag that is simply there.

Ownership was decided in the single frame where a bag first appeared. The noise sweep found the size of it — **5% person detection failure cost 40% of ownership**, because a 12-frame failure burst means the owner is absent in 39% of frames and that one frame of decision is a coin toss. The generated clip then showed what it costs at the other end: with no owner, an orphan bag that moves is a removal by a stranger, so the man who walked in pulling his own suitcase was the top of the queue.

Both ends come from the same assumption, and fixing it meant stating what the registry is for: **it holds anchors, and ownership is the deposit.** A bag enters after it stays put; whoever was within reach when it arrived owns it. Chasing the owner afterwards would have reopened the attack rule P1 exists to close — a thief who walks up to an unclaimed bag becoming its legitimate owner — so the window that lets the system keep asking is bounded, and the answer it keeps is the one from the moment the bag arrived.

**Real footage with thefts in it now exists in the loop**, and it moved the blocker. Four staged thefts on real cameras were all lost before the logic saw them — see [Real footage](#real-footage-meva-and-ucf-crime).

One requirement for that footage came out of the measurement, and would not have been guessed: the camera has to keep rolling for `max_occlusion_s` **after the bag leaves frame** — 30 s by default — and not merely for `unattended_time_s` after the abandonment. A scene that ends when the bag does produces an unresolvable event rather than a measurable one.

## Ablation by principle: three findings

The per-principle ablation (#159; `src/custody_watch/ablation.py`, `scripts/benchmark_scenarios.py --ablacao`) produced three results that looked wrong at first. None was a defect in the switches. The README holds the table; this section explains the three results and names the test that fixes each one. Tests: `tests/test_ablacao_achados.py`, `tests/test_ablation.py`, and `tests/test_readme_ablacao.py`, which recomputes the numbers below and in the README from the result file.

All numbers come from `validation/cenarios-ablacao-2026-12-03.json`: schema 4, synthetic mode, 11 scenarios, fps 3, 10 and 25, seeds 0-9 at each noise level and 1 run without noise, commit `2273923`. Compared with the 2026-12-02 file it adds `sem_p3_menor_id`, `sem_p3_maior_id` and `sem_p3_no_raio`; the 432 per-seed cells of the earlier file are identical in the later one.

### 1. `sem_p1` under `forte` noise drops exactly 0

In the file, the drop of `sem_p1` under `forte` is 0.0 in all 10 seeds, in the P1 bucket and in total, at 3, 10 and 25 fps. The switch works; under `forte` it has nothing to switch off, so the variant and the full system run the same path.

`NO_P1` changes one thing: in `_maybe_weak_bond` (`src/custody_watch/orchestrator.py`), the bond granted for prolonged static proximity becomes strong instead of weak. That point is reached only after `party.weak_bond_s` (60 s) of continuous proximity within `party.proximity_m` (2.0 m). In the two scenarios that depend on it (`sit_beside_then_take`, `owner_leaves_weak_stays`) the stranger sits at 0.8 x `proximity_m` = 1.6 m from the owner (`SIT_BESIDE_FRACTION` in `src/custody_watch/scenarios_groups.py`), a slack of 0.4 m. `forte` noise has a position sigma of 0.30 per person and axis (`NOISE_LEVELS` in `scripts/benchmark_scenarios.py`; the scenarios use an identity ground plane, so 1 px is 1 m). A frame measured beyond 2.0 m restarts the 60 s count, the weak bond never forms, and the two sessions are equal.

Tests in `tests/test_ablacao_achados.py`:

- under `forte`, at 3, 10 and 25 fps, seeds 0-9, the full system never emits `PARTY_JOINED_WEAK` in those two scenarios and `sem_p1` produces the same event log as the system;
- positive control: under `leve` at 10 fps the weak bond forms in all 10 seeds and the variant diverges, so the test above is not vacuous;
- at 25 fps in `sit_beside_then_take`, with position jitter alone the bond forms in 0 of 10 seeds, and with detection failures alone it forms in 10 of 10.

Reading: this does not show that P1 is irrelevant under `forte`. It shows that the comparison is empty there, because of the 0.4 m slack of these scenarios against the declared noise.

### 2. The result of `sem_p3` depends on one choice, and it is not the tie-break

Switching off P3 forces a choice where the full system abstains, and the rule for that choice does not exist in the full system. The 2026-12-02 variant `sem_p3` chose by: nearest anchor among occluded anchors in re-adoption range; first person in the frame list among those tied at the smallest distance; lowest track id at the occlusion timeout; and, for a bag that moves with nobody within `owner_search_radius_m` (3 m), the nearest person wherever they are (the full system marks `AMBIGUA` with an empty candidate list there). Three variants isolate the rules:

- `sem_p3_menor_id` and `sem_p3_maior_id`: always the lowest or the highest id among candidates;
- `sem_p3_no_raio`: as `sem_p3`, but with nobody within `owner_search_radius_m` it stays `AMBIGUA`, as the full system does.

Data, in `agregados.por_seed` and `agregados.ablacao`:

- the two id variants have the same per-seed rate as `sem_p3` in all 72 cells (6 buckets x 3 fps x 4 noise conditions): on these 11 scenarios the tie-break changes no verdict;
- `sem_p3_no_raio` differs from `sem_p3` in 21 of the 72 cells, all with noise;
- without noise the four variants give the same total, 0.909 against 1.000, at 3, 10 and 25 fps.

Drop at 10 fps (mean over 10 seeds, 95% Student-t interval over the paired differences; 3 and 25 fps are in the file):

| Bucket | Noise | `sem_p3_no_raio` | `sem_p3` (and the id variants) |
|---|---|---|---|
| P3 | sem_ruido | +0.500 no CI (1 run) | +0.500 no CI (1 run) |
| P3 | leve | +0.500 [+0.500, +0.500] | +0.500 [+0.500, +0.500] |
| P3 | moderado | +0.250 [+0.061, +0.439] | +0.350 [+0.177, +0.523] |
| P3 | forte | +0.000 [+0.000, +0.000] | +0.200 [+0.015, +0.385] |
| total | sem_ruido | +0.091 no CI (1 run) | +0.091 no CI (1 run) |
| total | leve | +0.091 [+0.091, +0.091] | +0.091 [+0.091, +0.091] |
| total | moderado | +0.045 [+0.011, +0.080] | +0.073 [+0.032, +0.114] |
| total | forte | +0.000 [+0.000, +0.000] | +0.109 [+0.049, +0.169] |

The README table uses `sem_p3_no_raio` as "sem P3", because the description of the principle says that with no candidate the abstention stays, and `sem_p3` breaks that in the case above. `sem_p3` stays in the file.

Tests in `tests/test_ablacao_achados.py` and `tests/test_ablation.py`:

- two choice rules in one run raise `ValueError`;
- in `new_track_between_occluded` the middle track is at the same geometric distance from both anchors; in floating point the anchor 102 comes out about 1e-16 m nearer, which is what decides `sem_p3`. `sem_p3_menor_id` picks 101 and `sem_p3_maior_id` picks 102;
- a bag that moves alone with the only person at 6 m: the system and `sem_p3_no_raio` mark `AMBIGUA`; `sem_p3` and `sem_p3_menor_id` accuse that person;
- at the occlusion timeout with candidates {3, 7}, `sem_p3_maior_id` accuses 7 and the other variants accuse 3;
- without noise at 3 fps, the four P3 variants change the verdict of `new_track_between_occluded` only.

### 3. `sem_p2` changes a scenario in the P3 bucket

The coupling is real; it is not a classification error. In `new_track_between_occluded`, bags 101 and 102 are left, their owners go, an employee (track 5) stops in front of both, the bags disappear and a new track (120) returns between them.

- Full system: the new track asks which occluded anchor it is (`adopt_occluded`, the P2 rule: position is identity). Two anchors are in range, so both bags become `AMBIGUA` (P3, `mark_ambiguous_candidates`). Nobody is accused.
- `sem_p2`: `adopt_occluded` returns `None` before asking. Track 120 becomes a new bag, 101 and 102 stay occluded until `custody.max_occlusion_s` (30 s), and at the timeout each has a single candidate, the employee, who is accused for both. P3 abstains only when there are several candidates.

The abstention of the system in this scenario lives inside the P2 branch. Switching P2 off removes the question and with it the chance for P3 to act. Calling the scenario P2 would not be exact either: the behaviour it checks (silence with two candidates) is P3, and `sem_p3` also changes its verdict. The scenario uses both principles, in series.

Data: without noise, `sem_p2` changes `twin_bags_swapped_ids` (P2) and `new_track_between_occluded` (P3) to `acusacao_indevida` (`tests/test_ablation.py`). In the P3 bucket the drop of `sem_p2` is +0.500 without noise and under `leve` at 3, 10 and 25 fps.

Tests in `tests/test_ablacao_achados.py` (3, 10 and 25 fps):

- in the system, 101 and 102 become `AMBIGUA` through re-adoption (evidence carries `radius_m`) and the verdict is `mudo_correto`; under `sem_p2` there is no `BAG_AMBIGUOUS`, 120 appears as a new bag, 101 and 102 are removed by carrier 5, and the verdict is `acusacao_indevida`;
- the `sem_p2` removals happen after the occlusion plus `max_occlusion_s`, that is, from the occlusion timeout and not from `carry_away`.

### What this does not show

The scenarios are 11, synthetic, with generated positions and no detector. The P1, P2 and P3 buckets hold 3, 2 and 2 scenarios. The noise levels are declared, not calibrated, and the interval covers only the seed variation over this fixed set of scenarios. The P3 choice rules are the four listed, not every possible rule.
