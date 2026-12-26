# CUG-JEPA

**Continual Test-Time Adaptation of Latent World Models under Visual Condition Shifts**

Siyu He, Zonghui Wang, Jinming Pan & Yefeng Yang<br>
Zhejiang University

![PushObj under changing visual conditions](docs/assets/figures/cover.png)

[Manuscript (PDF)](paper/CUG-JEPA.pdf) · [Manuscript notes](paper/README.md) · [Project page](https://agriagi-research.github.io/CUG-JEPA/) · [Project page source](docs/index.html) · [Evaluation guide](software/README.md) · [Paired statistics](software/results/README.md)

A world model can learn from its own prediction errors during planning. What happens when the camera conditions change again? CUG-JEPA keeps adaptation across episodes, weights replay segments by prediction uncertainty and regularizes updates with an online Fisher estimate. A drift detector can restore the encoder head under severe shifts.

## Explore the evidence

Open `docs/index.html` in a browser to view the annotated rollouts, step through an MPC decision and inspect the results. The page works from a local copy. To serve it on the loopback interface, run the following command from this directory and visit [the local preview](http://127.0.0.1:8000/).

```sh
python -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Rebuild the matched PushObj table and paired tests with Python 3.10 or later. The default command uses only the standard library.

```sh
python software/scripts/summarize.py
python -m unittest discover -s software/tests
```

## Matched PushObj results

Each row aggregates 15 streams over three object shapes and five seeds, with 30 episodes per stream. An episode succeeds if the planner reaches the goal within 30 MPC decisions.

| Method | Successes | SR@30 |
| --- | ---: | ---: |
| Frozen | 128 / 450 | 28.4% |
| Episode-reset AdaJEPA | 197 / 450 | 43.8% |
| Naive persistent AdaJEPA | 168 / 450 | 37.3% |
| **CUG-JEPA** | **193 / 450** | **42.9%** |
| CoTTA-style world model | 126 / 450 | 28.0% |

CUG-JEPA gained 5.56 percentage points over naive persistence in the matched evaluation. The paired 95% bootstrap interval was [1.33, 10.00] points and the Holm-adjusted two-sided sign-flip p-value was 0.09570. Episode reset scored 0.89 points higher than CUG-JEPA. The CoTTA-style baseline uses a world-model objective.

## How the task batches overlap

The [batch comparison](docs/assets/data/results-batches.csv) in Figure 3(c) and Section 5 uses the original PushObj runs. We identify a task by object shape and the exact physical start and goal states. The primary batch covered 423 distinct tasks in 450 episodes per method. The additional batch excluded tasks sampled with seeds 100 and 200, then reused evaluation seed 100. **Six of its 90 tasks also appeared in the five-seed primary batch**, two per shape. The other 84 were new.

| Original evaluation | Distinct tasks | CUG-JEPA | Naive persistent AdaJEPA | Difference (pp) |
| --- | ---: | ---: | ---: | ---: |
| Primary | 423 | 193 / 450 | 168 / 450 | +5.56 |
| Additional | 90 | 37 / 90 | 46 / 90 | −10.00 |
| Combined | 507 | 230 / 540 | 214 / 540 | +2.96 |

The ranking reversed on the additional batch. The two batches share tasks and the evaluation seed, so we do not treat this as an independent replication. The combined rates count each run once and retain all 540 episodes per core method, including repeated tasks. The seed 100 subset in the CSV is already part of the primary row. Across 18 paired streams, the 95% interval for the difference was [−2.04, +7.78] points, with Holm-adjusted p = 0.8833 for three contrasts. The matched five-method table above uses a separate analysis.

## Contents and status

- [IR-v2 manuscript](paper/README.md) · [PDF](paper/CUG-JEPA.pdf) · [LaTeX source](paper/source/main.tex) · [Overleaf ZIP](paper/CUG-JEPA_IR-v2_Overleaf.zip). See the [r3 verification record](paper/QA/verification.json) and [Chinese audit notes](paper/RECORD_zh.md) for historical checks.
- [`docs/`](docs/index.html) is the self-contained project page with figures, video, captions, scripts and [downloadable result tables](docs/assets/data/results.zip).
- [`software/`](software/README.md) contains the main evaluation code, configurations, launch scripts, archived counts and offline tests. The model and target segments are [external inputs](software/ENVIRONMENT.md).

This is an initial public snapshot. The evaluation scope is the matched five-method PushObj comparison. Additional studies on the page have separate protocols. The [third-party notices](software/THIRD_PARTY.md) identify upstream material. The authors have yet to select terms for their own code, manuscript and media.
