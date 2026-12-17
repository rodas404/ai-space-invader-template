# <img src="assets/logo.svg" alt="logo" width="128" height="128" align="middle"> Project 2: Derivative-Free Policy Optimization for Space Invaders

## 1. Identification

| Item | Value |
|:--|:--|
| Group | G07 |
| Students | Rodrigo Bernarda (138336, `rodrigo.bernarda@ua.pt`), Ricardo Fonseca (115776, `ric.fon@ua.pt`) |
| Course | Fundamentos de Aprendizagem Automática (FAA, 41010), MSc in Informatics Engineering (1st year), Universidade de Aveiro, 2026/2027 |
| Date | 2026-12-17 |
| Topic and project | Space Invaders (fork of `detiuaveiro/ai-space-invader-template`): 4-weight linear utility agent optimized via derivative-free policy search across 2-minute and 10-minute training horizons |

### How to run

1. **Create the environment** (Python 3.11+ required by `numpy>=2.4.6` in `pyproject.toml`; documented and verified under WSL with Python 3.14, NumPy 2.5, `ai-game-framework` 1.3.1, `websockets`, and Matplotlib 3.11):

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   python3 -m pip install -e ".[plots]"
   ```

2. **Run the test suite** (83 unit and regression tests, including offline-vs-server state parity at 1× and 4× speed):

   ```bash
   python3 -m unittest discover -s tests
   ```

3. **Watch the trained agent live** in two terminals, then open `http://localhost:8765/`:

   ```bash
   python3 -m server.server --seed 42 --speed 4
   python3 -m agents.weighted_agent --weights results/training_long/random/17/weights.json
   ```

   - `server.server` accepts `--host` (`0.0.0.0`), `--port` (`8765`), `--seed` (`None`), `--fps` (`30`), and `--speed` (`1`, `2`, `4`, or `8`; default `1`); the web viewer also provides a live `Speed` toggle (`1×`, `2×`, `4×`, `8×`) and elapsed timer.
   - `agents.dummy_agent`, `agents.scripted_agent`, and `agents.weighted_agent` accept `--uri` / `-u` (`ws://localhost:8765/ws`); `agents.weighted_agent` also accepts `--weights`.

4. **Reproduce single episodes, summaries, figures, full evaluations, and training** (write outputs to a temporary directory so committed results stay intact):

   ```bash
   # Single offline episodes
   python3 -m experiments.episode --agent dummy --game-seed 42 --agent-seed 7
   python3 -m experiments.episode --agent weighted --game-seed 42 --weights results/training_long/random/17/weights.json

   # Fast verification of saved summaries and all 7 report figures (seconds)
   out="$(mktemp -d)"
   python3 -m experiments.survival --from-csv results/survival_holdout/survival.csv --output-dir "$out/survival_holdout"
   python3 -m experiments.random_replication --from-csv-dir results/random_replication/evaluation --output-dir "$out/rep1"
   python3 -m experiments.random_replication --extended --from-csv-dir results/random_replication_extended/evaluation --output-dir "$out/rep2"
   python3 -m experiments.plots --output-dir "$out/figures"
   ```

   The first five commands rerun the evaluations using the saved weights. The last two retrain one Random Search pair. Use the same `$out` directory as above.

   ```bash
   python3 -m experiments.evaluate --workers 8 --output-dir "$out/evaluation"
   python3 -m experiments.evaluate --long-training-dir results/training_long --workers 8 --output-dir "$out/evaluation_long"
   python3 -m experiments.survival --workers 8 --output-dir "$out/survival_holdout_full"
   python3 -m experiments.random_replication --workers 8 --output-dir "$out/rep1_full"
   python3 -m experiments.random_replication --extended --prior-evaluation-dir "$out/rep1_full" --workers 8 --output-dir "$out/rep2_full"
   python3 -m experiments.train --method random --search-seed 7 --samples 32 --max-steps 3600 --workers 4 --output-dir "$out/train_2m"
   python3 -m experiments.train --method random --search-seed 7 --samples 32 --max-steps 18000 --workers 4 --output-dir "$out/train_10m"
   ```

   Note that `experiments/random_replication.py` in `--extended` mode reads `results/random_replication/evaluation/{test,survival}.csv` by default (`--prior-evaluation-dir` overrides this) and reads `training_short/` / `training_long/` weights under `--root` / `--extended-root`.

5. **Run the interactive analysis notebook** (`project2.ipynb`) top-to-bottom to reproduce the offline baseline demonstration, training curves, held-out summaries, survival holdout, random-search replication, weight analysis, and template issue reproductions without modifying `results/`. Because `jupyter` and `ipykernel` are not declared in `pyproject.toml`, install Jupyter first when running the notebook interactively or headlessly (all Python experiment and test scripts run directly from `.[plots]`):

   ```bash
   python3 -m pip install jupyterlab        # or: python3 -m pip install ipykernel nbclient
   jupyter lab project2.ipynb               # or: jupyter execute project2.ipynb
   ```

### Repository layout

* `project2.ipynb`: reproducible Jupyter notebook covering the full G07 study, inline plots, hypothesis verdicts, and template issue reproductions.
* `agents/`: base, manual, dummy, scripted, and weighted agents (`base_agent.py`, `manual_agent.py`, `dummy_agent.py`, `scripted_agent.py`, `weighted_agent.py`).
* `server/`: unmodified game engine (`logic.py`), WebSocket/HTTP server (`server.py`), and Canvas viewer (`viewer/`).
* `experiments/`: shared helpers (`common.py`), offline simulator (`episode.py`), optimizers (`train.py`), evaluators (`evaluate.py`, `survival.py`, `random_replication.py`), and plotting (`plots.py`).
* `results/`: frozen weights and `training.csv` logs (`training/`, `training_long/`, `random_replication/`, `random_replication_extended/`), held-out CSVs/JSONs (`evaluation/`, `evaluation_long/`, `survival_holdout/`), and SVG figures (`figures/`).
* `tests/`: unit and parity tests (`test_logic.py`, `test_server.py`, `test_episode.py`, `test_agents.py`, `test_experiments.py`, `test_plots.py`).

---

## 2. Problem

### 2.1 Game rules and observations

Space Invaders runs on an `11 × 11` continuous-coordinate grid stepped at 30 FPS (`dt = 1/30` s):

* **Actions:** choose `move WEST` or `move EAST` by `1.0` cell within `[0, 10]`, `shoot` a laser (0.5 s cooldown), or do nothing (`None`).
* **Scoring and checkpoints:** destroying an alien awards `+10` points. Clearing a wave awards `+100` points and updates `checkpoint_score`. Losing a life resets `score` to `checkpoint_score`, resets the ship to the center, and aborts active dives. A diving alien reaching `y <= 0` deducts `10` points (floored at `checkpoint_score`).
* **Termination:** Game Over on the third life lost, or truncation when the evaluator hits `max_steps`.
* **Difficulty scaling:** dive speed rises from `8.0` to `14.0` (`+0.5` per wave, `+0.01` per point), dive cooldown drops from `3.0` s to `1.0` s (`-0.2` s per wave, `-0.005` s per point), the cap on simultaneous divers rises from `1` to `3` (`min(3, 1 + (wave - 1) // 2)`), and wave 3+ adds a third row (15 aliens instead of 10).
* **Partial observability and state fields:** the agent observes `width`, `height`, `player_x`, `player_y`, `aliens` (`index`, `x`, `y`, `is_diving`, `active`), `lasers`, `valid_actions`, `wave`, `lives`, `score`, `high_score`, and `game_over`. Each diver homes toward `player_x` while `y > 3.0` and locks its hidden target `target_x` at `y <= 3.0`.

### 2.2 Goal and topic justification

We chose Space Invaders because the agent must decide when to shoot and when to dodge without observing the diver’s locked target. The seeded offline simulator lets us compare policies on the same game seeds within a laptop compute budget. We use the Class 02 route, combining a hand-designed controller with derivative-free policy search. We ask two questions.

1. **Optimization over hand-tuned weights:** Does derivative-free optimization (Class 02) over a 2-minute training horizon improve held-out performance relative to hand-tuned weights?
2. **Training horizon and survival:** When short-trained policies fail early in long games, does extending the training horizon from 2 to 10 minutes under the same score objective recover 1-hour survival?

The four weights in `WeightedAgent` make the trade-offs between actions easy to inspect. We compare Random Search, Local Search, and Differential Evolution at a fixed proposal count. Longer episodes also cost more simulated frames (Section 3.5), so this comparison does not establish which approach works best at equal compute.

### 2.3 Hypotheses

* **H1:** The weighted linear policy (even with manual weights) clearly beats both the `Dummy` and `Scripted` baselines in 2-minute score, waves cleared, and lives lost.
* **H2:** Derivative-free optimization over 2-minute episodes (`3,600` frames) produces a clear held-out score gain over the manual weights.
* **H3:** Extending the training horizon from 2 to 10 minutes (`18,000` frames) with the same score objective improves restricted 1-hour survival across all three search methods.
* **H4:** For Random Search (where both horizons score the exact same candidate sequence per search seed), the survival gain of 10-minute training generalizes to unseen search seeds.

### 2.4 Game behaviour and development evolution

Calling `server.logic.SpaceInvaders` directly in `experiments/episode.py` enabled thousands of offline simulations without WebSocket overhead. During development:

1. An initial `DummyAgent` check (`game_seed=42`, `agent_seed=7`) scored `330` points across `2` waves and ended in Game Over at step `880`.
2. The first scripted policy (commit `fa0f648`) suffered oscillations and moved back into active dive columns (`120` points on seed `42`, `345.7` mean on the 21 development seeds). Adding target hysteresis (`0.25`) and blocking moves into low-diver columns raised `ScriptedAgent` to `2,119.5` mean score on the 21 training seeds (`0–19, 42`).
3. The hand-tuned `WeightedAgent` outperformed the scripted baseline in pilot runs, motivating automated optimization via Random Search, Local Search, and Differential Evolution.
4. Once policies easily survived 2-minute games, 1-hour diagnostics (`108,000` frames) exposed a sharp survival drop in 2-minute-trained weights (Figure 1), leading directly to the 10-minute training comparison.

![Long-game lives trajectories](results/figures/survival.svg)

*Figure 1. Remaining lives over 1-hour diagnostic games (`108,000` frames) on game seeds `2100–2102` for manual weights and search seed `7` of each 2-minute trained optimizer.*

Figure 1 shows that manual weights survive the full hour on all three seeds, whereas the 2-minute trained policies from seed `7` hit Game Over before 108,000 frames in 7 of 9 games (`random` on 2100, `local` and `de` on all three seeds), the earliest after 14.8 minutes (`de` on 2101). *Decision:* evaluate both short score (`3,600` frames) and restricted 1-hour survival (`108,000` frames), and test whether 10-minute training recovers survival.

---

## 3. Approach (Agent Architecture)

### 3.1 Overview and baselines

`WeightedAgent` is a **model-based utility agent**: it is model-based because it maintains episode-scoped dive-target memory (`dive_targets`) to infer the landing column of partially observable divers once `y <= 3`, and utility-based because it scores every legal action with a linear utility function `U(a)`. The table below summarizes all baseline and trained agents in the study:

| Agent | Module | Role in study |
|:--|:--|:--|
| `DummyAgent` | `agents/dummy_agent.py` | Trivial template baseline; samples uniformly from `[*valid_actions, None]` (`agent_seed=7` in tests). |
| `ScriptedAgent` | `agents/scripted_agent.py` | Dodges the lowest threat (`y <= 3`, `abs(dx) <= 1`) when it can move farther away. Otherwise it tracks a target with `0.25` hysteresis, fires within `0.5` when ready, and avoids moving toward a target if the next column is within one cell of a low diver. |
| `WeightedAgent` (manual) | `agents/weighted_agent.py` | Utility-based agent with partial dive-target memory and hand-tuned weights `(8.0, 2.0, 1.0, 0.35)`. Direct benchmark for whether search adds value. |
| `WeightedAgent` (trained) | `agents/weighted_agent.py` | Same policy architecture loading frozen `weights.json` selected by Random Search, Local Search, or DE. |

### 3.2 Perception and derived features

The weighted agent uses `player_x`, `aliens` (`index`, `x`, `y`, `is_diving`), `valid_actions`, and `game_over` (ignoring `lasers`). To cope with partial observability of dive targets, it stores `dive_targets[index] = player_x` when a diving alien is first seen with `y <= 3`, retaining that estimate until the diver clears or the episode resets.

For every candidate action `a` in `[None, *valid_actions]` (with `step = -1` for `WEST`, `+1` for `EAST`, `0` for `shoot` or `None`, and `next_x = player_x + step`), let `current_distance = min_k |player_x - alien_k.x|` and `next_distance = min_k |next_x - alien_k.x|`. The four features are:

* **Danger:** `max_{alien in divers(y<=3)} max(0, 1 - min(|next_x - target_x|, |next_x - alien.x|) / 1.5) / (1 + alien.y)`, measuring worst-case proximity to low divers amplified as height drops toward `0`.
* **Shoot opportunity:** `max(0, 1 - current_distance / 0.8)` when `a["action"] == "shoot"`, and `0` otherwise.
* **Alignment gain:** `0` when `step == 0`, else `current_distance - next_distance`.
* **Movement cost:** `|step|` (`1` for horizontal movement, `0` for shooting or waiting).

### 3.3 Decision making and actions

Each candidate action receives the linear utility score:

$$U(a) = -w_d \cdot \text{danger}(a) + w_t \cdot \text{shoot\_opportunity}(a) + w_a \cdot \text{alignment}(a) - w_m \cdot \text{movement\_cost}(a)$$

The agent chooses the first action with maximum utility in `[None, *valid_actions]`. It waits if `None` shares the maximum. Otherwise, ties follow the game’s action order (`WEST`, `EAST`, `shoot`). A dodge wins when the reduction in weighted danger outweighs the movement cost and any lost shooting or alignment benefit. The policy can still choose to wait in danger, as the replay in Section 5.5 shows. Diagram 1 summarizes the decision.

```mermaid
flowchart LR
    S["Game state"] --> A["Legal actions + wait"]
    S --> T["Track estimated landing column of low divers (y <= 3)"]
    A --> F["Compute danger, shoot, alignment, movement cost"]
    T --> F
    F --> W["Evaluate linear utility U(a)"]
    W --> M["Choose first maximum (wait considered first)"]
    M --> S
```

*Diagram 1. Per-frame perception-to-action loop of `WeightedAgent`. Low-dive target memory persists across frames within an episode and clears on reset or Game Over.*

### 3.4 Weight optimization methods and search space

All three derivative-free optimizers (Class 02) share the same policy class, objective (mean final score over the 21 training seeds `0–19, 42`), proposal budget (`--samples 32` proposals + candidate `0` manual weights = `33` candidates), validation finalist count (`top_k = 5` training proposals + candidate `0` on seeds `1000–1009`), and training horizons (`max_steps = 3600` for 2 minutes vs `18000` for 10 minutes at `30` FPS). Initial runs use `--search-seed` in `{7, 17, 27}` across all three optimizers, and Random Search replication adds `--search-seed` `37–97` and `107–227` (step `10`). Fixing `alignment = 1.0` removes scale invariance because multiplying all weights by a positive scalar leaves action rankings unchanged.

| Parameter | Search bounds | Manual value (candidate 0) |
|:--|:--:|--:|
| `danger` | `[2.0, 24.0]` | `8.0` |
| `shoot_opportunity` | `[0.5, 6.0]` | `2.0` |
| `alignment` | fixed `1.0` | `1.0` |
| `movement_cost` | `[0.05, 0.85]` | `0.35` |

* **Random Search (`--method random`):** samples uniformly within bounds. Because proposals ignore prior scores, a given `search_seed` generates the exact same 32 candidates in both 2-minute (`3,600` steps) and 10-minute (`18,000` steps) training.
* **Local Search / Hill Climbing (`--method local`):** initializes center at manual weights, samples uniformly within `±10%` of each parameter's range width clipped to bounds, and shifts the center only on strict training-mean improvement.
* **Differential Evolution (`--method de`, `DE/best/1/bin`):** evaluates 8 initial random vectors (`DE_POPULATION_SIZE = 8`), then runs 3 generations of 8 trials using the population best plus two distinct non-best/non-target donors (`F = 0.6`, `CR = 0.8`, ≥1 forced mutated coordinate, strict parent replacement).

After training, the top 5 training proposals plus candidate 0 (manual) are evaluated on the 10 validation seeds (`1000–1009`) at the same horizon (`3,600` or `18,000` frames). Highest validation mean wins, breaking ties in favor of candidate 0.

### 3.5 Training cost (simulated frames)

| Experiment block | 2-min training + val frames | 10-min training + val frames | Ratio |
|:--|--:|--:|--:|
| Original 9 runs per horizon (3 methods × 3 seeds) | `22,420,723` | `105,673,829` | `4.71×` |
| Random replication block 1 (7 new pairs) | `17,570,416` | `80,474,568` | `4.58×` |
| Random replication block 2 (13 new pairs) | `33,181,184` | `154,321,164` | `4.65×` |

Although every run evaluates 33 training candidates and 6 validation finalists (with identical candidate sequences across both horizons in Random Search), 10-minute training simulates roughly `4.6–4.7×` as many frames because surviving candidates run up to `5×` longer.

---

## 4. Methodology

### 4.1 Experimental pipeline

```mermaid
flowchart LR
    TR["Train on seeds 0-19, 42<br/>(32 proposals + manual)"] --> TOP["Top 5 training + manual"]
    TOP --> VAL["Select winner on validation seeds 1000-1009"]
    VAL --> FRZ["Freeze weights.json"]
    FRZ --> E1["Short 2-min evaluation<br/>(2100-2129, 2200-2229)"]
    FRZ --> E2["1-hour survival holdout<br/>(2300-2329)"]
    FRZ --> E3["Random-search replication<br/>(2400-2429, 2m & 1h)"]
```

*Diagram 2. Training, validation selection, freezing, and held-out evaluation workflow.*

Diagram 2 outlines the full train–validate–freeze–evaluate workflow. All experiments use the offline stepper in `experiments/episode.py` (`fps = 30`). `tests/test_episode.py` verifies frame-by-frame state parity between the offline simulator and `SpaceInvadersGameServer` at `1×` and `4×` speed on seeds `0`, `7`, and `42` (live WebSocket latency can still shift which frame receives an action).

### 4.2 Seed partitions

| Seed partition | Count | Role |
|:--|--:|:--|
| Game seeds `0–19` and `42` | 21 | Training objective (`train.py`) and scripted baseline iteration. |
| Game seeds `1000–1009` | 10 | Validation selection among top-5 training finalists + manual weights. |
| Game seeds `2000–2029` | 30 | Exploratory preliminary evaluation while building `evaluate.py` (no committed CSVs). |
| Game seeds `2100–2129` | 30 | Primary 2-minute evaluation (`360` games) + 1-hour diagnostic on `2100–2102` (`36` games). |
| Game seeds `2200–2229` | 30 | 2-minute comparison of 2m vs 10m trained weights (`630` games) + 1-hour diagnostic on `2200–2202` (`63` games). |
| Game seeds `2300–2329` | 30 | Confirmatory 1-hour survival holdout across all three methods (`570` games across 19 policy entries, 18 distinct weight vectors because `local/17` at 2 minutes selected manual weights). |
| Game seeds `2400–2429` | 30 | Random-search replication (both 2-minute and 1-hour evaluations). |
| Search seeds `7, 17, 27` | 3 | Initial runs for Random, Local, and DE at both horizons (excluded from the 20-pair replication aggregate). |
| Search seeds `37–97` (step 10) | 7 | Random-search replication Block 1 (`results/random_replication/`). |
| Search seeds `107–227` (step 10) | 13 | Random-search replication Block 2 (`results/random_replication_extended/`). |

### 4.3 Metrics, preprocessing, censoring, and statistical inference

* **State preprocessing and feature extraction:** raw JSON states are mapped deterministically per frame into the four features of Section 3.2 (bounded proximity/shoot ratios, horizontal alignment delta, and binary step cost); only `dive_targets` persists within an episode and resets on every new episode or Game Over, with no scalers or statistics fitted on held-out seeds.
* **Short evaluation (`3,600` frames / 2 min):** final score measures the training objective, waves cleared measure progress, and lives lost reveal the cost of achieving that score.
* **Long survival (`108,000` frames / 60 min):** **restricted mean survival time** `mean(min(time_to_game_over, 60 min))`, supported by limit-reach proportion (`stop_reason == "max_steps"`) and restricted time to first life loss. Episodes still running at `108,000` frames are right-censored at 60 minutes.
* **Single-axis paired block bootstrap (`2100`, `2200`, `2300`):** within each game seed, results from the 3 search runs (`7, 17, 27`) are averaged first so the game seed remains the independent resampling unit (10,000 bootstrap replicates, RNG seed `2026`). Bonferroni intervals adjust across each contrast family (`5` contrasts in `2100`; `6` in `2200` and `2300`). Note that `std_across_game_seeds` reflects dispersion of the 3-run mean per seed, which is smaller than single-run `std_score_by_search_run` (also saved in `summary.json`).
* **Two-way paired bootstrap (`2400` replication):** search-seed pairs and game seeds are resampled independently (10,000 replicates, RNG seed `2026`), propagating both game-seed and search-seed variance for fixed training/validation partitions.

### 4.4 Leakage prevention and decision chronology

Training (`0–19, 42`) and validation (`1000–1009`) seeds are strictly disjoint from every held-out range (`2100+`), and weights are frozen prior to evaluation. Following the actual study chronology:

1. `2000–2029` served as an exploratory check during evaluator setup.
2. The `2100–2102` diagnostics motivated 10-minute training. We compared both horizons on `2200–2229`, then used `2300–2329` for the one-hour holdout.
3. Because Random Search showed the largest gain with wide variation across the initial 3 seeds, we ran 7 new pairs (`37–97`) on `2400–2429`; after observing an inconclusive CI (`[-8.0, +28.5]` min), we added 13 more pairs (`107–227`) on the same 30 game seeds. Both blocks are reported separately alongside the 20-pair aggregate.

---

## 5. Evaluation and Conclusion

### 5.1 Short-horizon evaluation (`2100–2129`, 2 minutes)

Table 1 summarizes `results/evaluation/summary.json` (mean ± std across the 30 held-out game seeds after averaging the 3 search runs per seed).

| Policy | Score | Waves cleared | Lives lost |
|:--|--:|--:|--:|
| `Dummy` | `172.7 ± 105.8` | `1.13 ± 0.57` | `3.00 ± 0.00` |
| `Scripted` | `1894.7 ± 522.1` | `9.43 ± 2.34` | `1.93 ± 0.91` |
| `Weighted (manual)` | `2362.3 ± 114.8` | `11.27 ± 0.45` | `0.10 ± 0.31` |
| `Random (2m)` | `2393.8 ± 91.7` | `11.36 ± 0.36` | `0.39 ± 0.34` |
| `Local (2m)` | `2369.0 ± 73.8` | `11.21 ± 0.25` | `0.14 ± 0.23` |
| `DE (2m)` | `2352.6 ± 65.8` | `11.18 ± 0.24` | `0.12 ± 0.16` |

All weighted policies outperform `Dummy` by over `2,170` points and `Scripted` by roughly `460–500` points while cutting average lives lost from `3.00` (`Dummy`) and `1.93` (`Scripted`) down to `0.10–0.39`. For exact per-seed reproducibility (`max_steps = 3600`, `python3 -m experiments.episode --agent <dummy|scripted|weighted> --game-seed <seed> [--agent-seed 7 | --weights results/training_long/random/17/weights.json]`), Table 1b spot-checks four individual game seeds (`score / waves cleared / lives lost`):

| Game seed | `Dummy (seed=7)` | `Scripted` | `Weighted (manual)` | `Random (10m, seed=17)` |
|:--|:--:|:--:|:--:|:--:|
| `42` | `330 / 2 / 3` | `2330 / 11 / 1` | `2580 / 12 / 0` | `2540 / 12 / 0` |
| `2100` | `140 / 1 / 3` | `1150 / 6 / 3` | `2340 / 11 / 0` | `2440 / 11 / 0` |
| `2101` | `120 / 1 / 3` | `2120 / 10 / 1` | `2490 / 12 / 0` | `2300 / 11 / 0` |
| `2102` | `120 / 1 / 3` | `1560 / 8 / 3` | `2240 / 11 / 1` | `2070 / 10 / 0` |

However, differences *among* the weighted policies are small and uncertain (Table 2; note `local/17` selected the exact manual weights):

| Contrast | Mean score diff | 95% CI | Bonferroni 95% CI | Higher / tied / lower seeds |
|:--|--:|--:|--:|--:|
| `Random (2m) − Manual` | `+31.4` | `[-17.8, +80.8]` | `[-34.1, +97.0]` | `17 / 0 / 13` |
| `Local (2m) − Manual` | `+6.7` | `[-39.1, +50.4]` | `[-53.9, +64.7]` | `16 / 1 / 13` |
| `DE (2m) − Manual` | `-9.8` | `[-54.9, +33.3]` | `[-68.3, +45.4]` | `17 / 1 / 12` |
| `Local (2m) − Random (2m)` | `-24.8` | `[-64.7, +13.6]` | `[-77.7, +24.6]` | `14 / 2 / 14` |
| `DE (2m) − Random (2m)` | `-41.2` | `[-77.8, -2.0]` | `[-87.7, +11.7]` | `7 / 0 / 23` |

![Evaluation distributions](results/figures/evaluation.svg)

*Figure 2. Held-out 2-minute distributions on seeds `2100–2129` for final score, waves cleared, and lives lost (30 game-seed observations per policy).*

Figure 2 shows that the weighted agents cluster tightly near `2,350–2,400` points and `11` waves with low spread relative to `Scripted`, whereas `Random (2m)` trades slightly higher mean score for noticeably more lives lost (`0.39` vs `0.10` for manual).

![Paired score differences](results/figures/paired_scores.svg)

*Figure 3. Paired 2-minute score differences on `2100–2129` with unadjusted 95% bootstrap intervals (thick bars) and Bonferroni-adjusted 95% intervals (thin capped bars).*

As shown in Figure 3, all three comparisons against `Manual` cross zero cleanly. Although `DE (2m) − Random (2m)` excludes zero on the unadjusted interval (`[-77.8, -2.0]`), the Bonferroni interval spans `[-87.7, +11.7]`, so the data do not establish a reliable ranking among the three 2-minute optimizers.

### 5.2 Training curves and 2-minute vs 10-minute diagnostic (`2100–2102`, `2200–2229`)

![Training progress](results/figures/training.svg)

*Figure 4. Best-so-far mean training score across 32 proposals in 2-minute training (`3,600` frames; solid line = mean across search seeds `7, 17, 27`, shaded band = min–max range; candidate `0` = manual weights).*

In Figure 4, the best training score for each method rises above the manual baseline (`2,342.4`). The selected policies also average more than manual on validation (`2,356.0` for manual, `2,417.7` for Random, `2,375.7` for Local and `2,420.7` for DE). These seeds helped select the winners, so Table 2 provides the independent check. None of the three held-out gains over manual is clear.

More importantly, the 1-hour diagnostic on `2100–2102` (`36` games) revealed fragile long-run survival: `Manual` reached the 60-minute cap in `3/3` games, versus `2/9` for `Random (2m)` and `3/9` each for `Local (2m)` and `DE (2m)`. Evaluating the 2m-selected weights on the 10-minute validation seeds (`18,000` frames) reached the time limit in `80/90` games, whereas 10-minute training reached `90/90` saturation.

On `2200–2229` (`results/evaluation_long/summary.json`), re-evaluating both horizons at 2 minutes showed small, uncertain short-score differences (all 6 Bonferroni CIs cross zero; e.g., `Random (10m) − Random (2m)` is `+45.4`, Bonferroni `[-31.5, +132.7]`), while the 1-hour diagnostic on `2200–2202` jumped from `9/27` limit reaches (2m) to `17/27` (10m: Random `1/9 → 7/9`, Local `3/9 → 3/9`, DE `5/9 → 7/9`, Manual `3/3`). Because the 27 episodes per horizon shared only 3 game seeds, we evaluated all 19 policy entries across 30 fresh game seeds (`2300–2329`).

### 5.3 Main survival holdout (`2300–2329`, 1 hour, 570 games)

Table 3 and Table 4 summarize `results/survival_holdout/summary.json` (`108,000` frames = 60 min limit), with Table 3 adding `± std` across the 30 held-out game seeds (computed on the per-seed 3-run mean, matching Table 1).

| Policy | Games | Restricted mean survival (min) | Reached 60m limit | Restricted mean first loss (min) |
|:--|--:|--:|--:|--:|
| `Weighted (manual)` | 30 | `54.74 ± 12.92` | `23 / 30` | `24.32 ± 20.62` |
| `Random (2m)` | 90 | `24.14 ± 5.52` | `19 / 90` | `11.75 ± 7.79` |
| `Random (10m)` | 90 | `54.08 ± 5.74` | `54 / 90` | `28.47 ± 11.97` |
| `Local (2m)` | 90 | `34.52 ± 6.73` | `23 / 90` | `13.25 ± 8.52` |
| `Local (10m)` | 90 | `44.55 ± 10.14` | `39 / 90` | `23.05 ± 11.49` |
| `DE (2m)` | 90 | `45.61 ± 8.13` | `46 / 90` | `26.40 ± 5.26` |
| `DE (10m)` | 90 | `54.79 ± 7.28` | `68 / 90` | `24.80 ± 11.32` |

| Contrast | Mean diff (min) | 95% CI | Bonferroni 95% CI |
|:--|--:|--:|--:|
| `Random (10m) − Random (2m)` | `+29.9` | `[+27.5, +32.2]` | `[+26.6, +33.0]` |
| `Random (10m) − Manual` | `-0.7` | `[-5.1, +4.7]` | `[-6.5, +6.9]` |
| `Local (10m) − Local (2m)` | `+10.0` | `[+5.8, +14.3]` | `[+4.4, +15.8]` |
| `Local (10m) − Manual` | `-10.2` | `[-15.3, -4.1]` | `[-16.9, -1.6]` |
| `DE (10m) − DE (2m)` | `+9.2` | `[+5.8, +12.8]` | `[+4.7, +14.1]` |
| `DE (10m) − Manual` | `+0.1` | `[-5.0, +5.9]` | `[-6.5, +8.2]` |

![Held-out 60-minute survival](results/figures/survival_holdout.svg)

*Figure 5. Held-out 60-minute survival on `2300–2329` (`570` games). Left: restricted mean survival with limit-reach counts. Right: paired game-seed contrasts with unadjusted and Bonferroni 95% bootstrap intervals.*

Figure 5 shows that all three adjusted intervals for **10-minute versus 2-minute training** lie above zero. The comparisons with manual weights give a different result. The adjusted intervals for Random and DE include zero, while Local trails manual by `10.2` minutes (Bonferroni `[-16.9, -1.6]`). The 60-minute ceiling limits what we can tell about longer survival because `Manual` reaches it in `23/30` games and `DE (10m)` in `68/90`.

### 5.4 Focused replication on Random Search (`2400–2429`)

Random Search isolates the training-horizon effect cleanly because both horizons evaluate the exact same 32 candidate weight vectors per search seed—so only the training ranking (top-5 finalists) and validation selection change. Table 5 reports both blocks and the combined 20-pair summary (`results/random_replication/evaluation/summary.json`, `results/random_replication_extended/evaluation/summary.json`, with `± std` across search seeds in each block), keeping the initial 3 exploratory seeds (`7, 17, 27`) outside the 20-pair aggregate.

| Block (search seeds) | 2m survival | 10m survival | Reached 60m (2m → 10m) | Mean diff [two-way 95% CI] | Wins / ties / losses | 2m score diff |
|:--|:--:|:--:|:--:|--:|--:|--:|
| Block 1 (`37–97`, 7 pairs) | `41.5 ± 20.6m` | `50.9 ± 8.9m` | `99/210 → 127/210` | `+9.5m [-8.0, +28.5]` | `3 / 1 / 3` | `+4.8` |
| Block 2 (`107–227`, 13 pairs) | `30.3 ± 19.6m` | `51.0 ± 10.4m` | `104/390 → 258/390` | `+20.7m [+9.3, +32.2]` | `7 / 5 / 1` | `-5.4` |
| Combined (`37–227`, 20 pairs) | `34.2 ± 20.1m` | `51.0 ± 9.6m` | `203/600 → 385/600` | `+16.8m [+6.8, +27.2]` | `10 / 6 / 4` | `-1.8` |

As a descriptive reference on `2400–2429`, `Manual` averaged `53.8m` (`23/30` limit reaches) and `2,327` points at 2 minutes. Extended CSVs in `results/random_replication_extended/evaluation/` hold `1,230` rows (`780` new runs merged with `450` prior rows from Block 1 and `Manual`).

![Random-search replication per search seed](results/figures/random_replication.svg)

*Figure 6. Per-search-seed paired survival difference (`10m − 2m`) on `2400–2429` across Block 1 (`37–97`) and the Block 2 confirmation (`107–227`). Open circles indicate identical weights selected at both horizons.*

Figure 6 breaks down the paired difference per search seed: in the 13-pair confirmation block (`Block 2`), 10-minute training adds `+20.7m` (`95% CI [+9.3, +32.2]`), with 7 search seeds improving (`+27.1m` to `+52.0m`), 5 selecting the exact same `weights.json` (`0.0m` tie, verified across seeds `117, 127, 157, 187, 207`), and 1 declining (`seed 167`, `-6.1m`). Across all 20 pairs, 10-minute training also cuts search-seed survival dispersion roughly in half (`20.1m` down to `9.6m`), while the initial 7-pair block includes both large gains (`seed 47`, `+54.8m`) and losses (`seed 87`, `-21.9m`), showing substantial seed-to-seed variance alongside the positive average shift.

### 5.5 Failure and weight analysis

Losing a life resets the score to the last wave checkpoint. The immediate penalty depends on points earned since that checkpoint, and the score gives no separate bonus for remaining lives. A longer episode gives an early Game Over more time to affect the ranking as surviving agents continue scoring.

* **A missed dodge on game seed `2300`.** After two minutes, the 2m and 10m `random/27` policies had cleared 11 waves each and scored `2,360` and `2,380` points, respectively. The first had one life left and the second still had three. At frame `13,288`, the 2m policy waited and lost its last life. Replaying that frame with either legal move avoided the hit. The 10m policy reached the full hour. Notebook Section 6.2 reproduces the decision, and `results/survival_holdout/search_seed_analysis.csv` reports all nine pairs.
* **Largest recoveries vs regressions:** `random/27` at 2 minutes (`danger=6.25, shoot=5.99, movement_cost=0.67`) averaged `7.1m` on `2300–2329`, while 10-minute `random/27` (`danger=18.23, shoot=5.20, movement_cost=0.08`) survived `58.8m` (`+51.7m`, `30/30` wins). Across all three initial Random seeds, 10-minute training selected very low movement penalties (`movement_cost = 0.06–0.09`). Conversely, `de/17` already hit `60.0m` (`30/30`) at 2 minutes (`danger=17.03`), dropping slightly to `55.6m` at 10 minutes (`-4.4m`), and `local/17` fell from `54.7m` (manual weights) to `40.2m` (`-14.5m`).
* **Confounding caveat:** because multiple weights co-vary in every selected candidate, attributing survival specifically to lower `movement_cost` or higher `danger` remains a hypothesis rather than a controlled ablation.

### 5.6 Answers to the hypotheses and conclusion

* **H1 (Confirmed):** `Weighted (manual)` beats `Dummy` (`2,362.3` vs `172.7`) and `Scripted` (`1,894.7`) cleanly on 2-minute score, waves cleared, and lives lost.
* **H2 (Inconclusive):** On `2100–2129`, all three adjusted score intervals against manual weights include zero. The data establish neither a reliable gain nor equivalence.
* **H3 (Supported for the three search seeds tested):** On `2300–2329`, 10-minute training raised restricted mean survival by `29.9` minutes for Random, `10.0` for Local and `9.2` for DE. All three adjusted intervals for these gains exclude zero.
* **H4 (Supported on average):** On `2400–2429`, Random Search reproduced the 10-minute survival advantage in the 13 new search-seed pairs (`+20.7m`, 95% CI `[+9.3, +32.2]`) and 20-pair aggregate (`+16.8m`, `[+6.8, +27.2]`), with notable variance across search seeds (`10` wins, `6` ties, `4` losses).

**Conclusion.** Increasing the training horizon from 2 to 10 minutes improved restricted 1-hour mean survival of the optimized weights across all three optimizers. For Random Search, the gain reappeared in replication with unseen search seeds, though magnitude varied by seed; short 2-minute score evaluations showed only small, uncertain differences.

### 5.7 Limits

1. Only one 4-feature linear policy, fixed bounds, 32-proposal budget, and fixed train/validation seed sets were tested.
2. Local Search and DE were run with 3 search seeds each—too few to establish a general optimizer ranking; only Random Search was replicated to 20 pairs.
3. The 60-minute horizon truncates top policies (`Manual` reaches the cap in `23/30` games), creating a ceiling effect.
4. `WeightedAgent` scores instant horizontal alignment without predicting alien motion during laser flight, and we did not run single-feature ablations.
5. We added the 13 search seeds in Block 2 after seeing Block 1. Both blocks used the same 30 game seeds, so Block 2 tests new searches on familiar games. The 20-pair estimate pools both stages.
6. Episode replay parity is offline; live WebSocket transport jitter can shift which frame receives an action.

### 5.8 Next steps

1. Replicate Local Search and DE across more search seeds and compare optimizers under equal simulated-frame budgets (not just equal proposal counts).
2. Add projectile-lead alignment prediction and run single-feature ablations on `danger` and `movement_cost`.
3. Extend the evaluation cap beyond 60 minutes (or measure uncensored hazard rates) to separate near-ceiling policies.

---

## 6. Issues (Space Invaders)

Upstream files `server/logic.py`, `agents/manual_agent.py`, and `agents/base_agent.py` are preserved unmodified in this fork so the template issues below remain directly reproducible.

### 6.1 Diving alien tunnels through the ship at low FPS (`server/logic.py`)

**Description.** `SpaceInvaders.update()` checks alien-to-player collision (`dists < 0.8`) only at the final coordinates of each step (`server/logic.py:268-269`), with no swept segment-to-circle test. When a diving alien's vertical displacement per frame (`dive_speed / fps`) exceeds the vertical collision diameter `1.6` (which occurs at max dive speed `14.0` whenever `fps <= 8`), the alien can step past the ship between frames without costing a life.

**Reproduction.** Run this snippet from the repository root. It advances the game with the ship stationary.

```python
from server.logic import SpaceInvaders

game = SpaceInvaders(seed=42, fps=4)
for step in range(1, 30):
    game.update(1 / game.fps)
    if step in (28, 29):
        alien = game.aliens[7]
        print(step, f"({alien.x:.3f}, {alien.y:.3f})", "lives =", game.lives)
```

Observed output:
* Frame 28: `(5.200, 1.105) lives = 2`
* Frame 29: `(4.838, -0.895) lives = 2`

Figure 7 illustrates this missed collision: the trajectory between frames 28 and 29 passes straight through the stationary ship at `(5.000, 0.000)`, yet `lives` remains `2`. In controlled max-speed tests (`dive_speed = 14.0`, `alien.x = 5.0`, `alien.y = 0.85`), collisions are missed at `4`, `5`, `6`, and `8` FPS (`step >= 1.750`) and detected at `9`, `10`, and `30` FPS (`step <= 1.556`). All project evaluations use `30` FPS.

![Missed low-FPS collision](results/figures/collision.svg)

*Figure 7. Trajectory of diving alien `7` between frames 28 and 29 at `fps = 4` (`seed = 42`), crossing inside the ship's `0.8` collision radius without triggering a hit.*

### 6.2 Manual agent cannot shoot on native Windows (`agents/manual_agent.py`)

**Description.** When `termios` is unavailable (native Windows terminals; WSL uses the POSIX `termios` branch), `send_loop()` reads `line = sys.stdin.readline().strip().lower()` (`agents/manual_agent.py:78`) and then tests `elif line == " ":` (`agents/manual_agent.py:83`). Because `.strip()` removes spaces and newlines, pressing Space + Enter yields `""`, making the shoot action unreachable.

**Reproduction.** Run `agents/manual_agent.py` without `termios` (native Windows, or patching `manual_agent.has_termios = False`) and supply inputs `"a"`, `" "`, `"q"`:

```python
import asyncio
import io
import json
import sys
from unittest.mock import patch
import agents.manual_agent as manual_agent


class MockWS:
    def __init__(self):
        self.sent = []

    async def send(self, msg):
        self.sent.append(json.loads(msg))


ws = MockWS()
with patch.object(manual_agent, "has_termios", False), patch.object(sys, "stdin", io.StringIO("a\n \nq\n")):
    asyncio.run(manual_agent.send_loop(ws))
print(ws.sent)
```

Observed output: `Exiting Manual Agent...` followed by `[{'action': 'move', 'direction': 'WEST'}]`. Only `{"action": "move", "direction": "WEST"}` is transmitted; `{"action": "shoot"}` is never sent.

### 6.3 Minor template defects

* **Python version mismatch.** The original `pyproject.toml` (commit `e332975`) permits Python 3.10. In a Python 3.10 environment, `python3 -m pip install --dry-run "numpy>=2.4.6"` cannot resolve that dependency. This fork requires Python 3.11 or newer.
* **Alien counter.** Play to the start of wave 3 with `python3 -m agents.manual_agent`. The display reads `15 / 10` because `agents/manual_agent.py:54` fixes the denominator at 10.
* **Logging on import.** In a fresh interpreter, run `python3 -c "import logging, agents.base_agent; print(logging.getLogger().level)"`. The root level changes from the default `WARNING` (30) to `INFO` (20) because `agents/base_agent.py:12` calls `basicConfig` when the root logger has no handlers.
* **Restart after Game Over (`upstream server/server.py`).** In upstream `server/server.py` (commit `a3cf53e`, lines `57–64` and `89–94`), Game Over returns the server to `LOBBY` with `game.game_over = True` and `player_id` still set, while `on_start_sim()` sets `state = RUNNING` without calling `game.reset_game()`; clicking **Start** immediately triggers Game Over again on the next tick until **Reset** is pressed. This fork fixes `on_start_sim()` in `server/server.py` to reset before restarting.
* **Unhandled reset messages (`agents/base_agent.py`).** `aigf.main.handler` sends `{"type": "reset"}` to connected agents on `RESET`, but `agents/base_agent.py:29-39` only handles `"setup"`, `"state"`, and `"update"`, silently dropping reset notifications so stateful agents receive no reset callback.
