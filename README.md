# <img src="assets/logo.svg" alt="logo" width="128" height="128" align="middle"> Project 2: derivative-free policy optimization for Space Invaders

## 1. Identification

| Item | Value |
|:--|:--|
| Group | G07 |
| Students | Rodrigo Bernarda (138336, `rodrigo.bernarda@ua.pt`), Ricardo Fonseca (115776, `ric.fon@ua.pt`) |
| Course | Fundamentos de Aprendizagem Automática (FAA, 41010), MSc in Informatics Engineering (1st year), Universidade de Aveiro, 2026/2027 |
| Date | 2026-12-18 |
| Topic and project | Space Invaders (fork of `detiuaveiro/ai-space-invader-template`), a linear utility agent with four weights, tuned by derivative-free search on 2-minute and 10-minute games |

### How to run

The project needs Python 3.11 or newer. The notebook uses a Python 3.15.2 kernel. We ran the tests under WSL with Python 3.14, NumPy 2.5, `ai-game-framework` 1.3.1 and Matplotlib 3.11.

1. Create the environment and run the 88 tests:

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   python3 -m pip install -e ".[plots]"
   python3 -m unittest discover -s tests
   ```

2. Watch the trained agent by running these commands in two terminals and opening `http://localhost:8765/`:

   ```bash
   python3 -m server.server --seed 42 --speed 4
   python3 -m agents.weighted_agent --weights results/training_long/random/17/weights.json
   ```

   The `--speed` option accepts `1`, `2`, `4` or `8` and can also be changed in the viewer. Without `--weights`, the agent uses the manual weights.

3. Replay single games, then rebuild the summaries and figures from the saved CSV files. This takes seconds and writes to a temporary directory, so the committed results stay intact.

   ```bash
   python3 -m experiments.episode --agent dummy --game-seed 42 --agent-seed 7
   python3 -m experiments.episode --agent weighted --game-seed 42 --weights results/training_long/random/17/weights.json

   out="$(mktemp -d)"
   python3 -m experiments.survival --from-csv results/survival_holdout/survival.csv --output-dir "$out/survival_holdout"
   python3 -m experiments.random_replication --from-csv-dir results/random_replication/evaluation --output-dir "$out/rep1"
   python3 -m experiments.random_replication --extended --from-csv-dir results/random_replication_extended/evaluation --output-dir "$out/rep2"
   python3 -m experiments.weight_swap --from-csv results/weight_swap/survival.csv --output-dir "$out/weight_swap"
   python3 -m experiments.plots --output-dir "$out/figures"
   ```

4. Rerun the full evaluations from the saved weights (first six commands) and retrain one Random Search pair (last two), using the same `$out` directory:

   ```bash
   python3 -m experiments.evaluate --workers 8 --output-dir "$out/evaluation"
   python3 -m experiments.evaluate --long-training-dir results/training_long --workers 8 --output-dir "$out/evaluation_long"
   python3 -m experiments.survival --workers 8 --output-dir "$out/survival_holdout_full"
   python3 -m experiments.random_replication --workers 8 --output-dir "$out/rep1_full"
   python3 -m experiments.random_replication --extended --prior-evaluation-dir "$out/rep1_full" --workers 8 --output-dir "$out/rep2_full"
   python3 -m experiments.weight_swap --workers 8 --output-dir "$out/weight_swap_full"
   python3 -m experiments.train --method random --search-seed 7 --samples 32 --max-steps 3600 --workers 4 --output-dir "$out/train_2m"
   python3 -m experiments.train --method random --search-seed 7 --samples 32 --max-steps 18000 --workers 4 --output-dir "$out/train_10m"
   ```

5. Open the notebook, which recomputes the analysis from the saved results. Jupyter is not in `pyproject.toml` and has to be installed first.

   ```bash
   python3 -m pip install jupyterlab
   jupyter lab project2.ipynb
   ```

### Repository layout

| Path | Content |
|:--|:--|
| `project2.ipynb` | Notebook with the full analysis |
| `agents/` | Dummy, scripted and weighted agents, plus the template's base and manual agents |
| `server/` | Template game logic (`logic.py`, unmodified), and the server and viewer, to which we added playback speed, an elapsed timer and the restart fix of Section 6.2 |
| `experiments/` | Offline simulator, optimizers, evaluation scripts and plots |
| `results/` | Trained weights, training logs, evaluation CSV and JSON files, and figures |
| `tests/` | Unit and parity tests |

## 2. Problem

### 2.1 Game rules and observations

The game runs on an 11 × 11 grid at 30 frames per second. In each frame the agent can move one cell `WEST` or `EAST`, shoot (with a 0.5 s cooldown) or do nothing.

An alien is worth 10 points and a cleared wave 100, and clearing a wave also saves the score as a checkpoint, to which the score returns when a life is lost. A diving alien that reaches the bottom costs 10 points, but the score never drops below the checkpoint. The game ends when the third life is lost, or when our evaluator reaches its frame limit.

The game gets harder as the waves and the score increase. Dive speed grows from 8 to 14 cells per second, the time between dives falls from 3 s to 1 s, up to three aliens can dive at once, and from wave 3 there are 15 aliens where the first waves have 10.

The state gives the positions of the player, aliens and lasers, the valid actions, and the wave, lives and score. It is partially observable because a diving alien follows the player while `y > 3` and then locks a landing column that the state does not show.

### 2.2 Goal and topic justification

We chose Space Invaders because the agent must decide when to shoot and when to dodge without seeing where a diving alien will land, and because a seeded offline simulator lets us compare policies on the same games with the compute of a laptop. We use derivative-free optimization to tune the weights of a hand-designed controller, using the mean score across simulated games as the objective. The project asks two questions:

1. Does derivative-free search on 2-minute games improve the held-out score over hand-tuned weights?
2. Does training on 10-minute games, with the same score objective, make the agent survive longer in 1-hour games?

### 2.3 Hypotheses

* H1: The weighted policy with manual weights beats the dummy and scripted agents in 2-minute score, waves cleared and lives lost.
* H2: Search on 2-minute games gives a higher held-out score than the manual weights.
* H3: Training on 10-minute games increases survival in 1-hour games for all three search methods.
* H4: For Random Search, the survival gain of 10-minute training also appears with new search seeds.

The early deaths in Figure 1 motivated the longer-horizon evaluation for H3, and the variation across the first three Random Search seeds motivated the replication for H4. Each follow-up used a fresh set of game seeds.

### 2.4 Game behaviour and development

We call the game logic directly in `experiments/episode.py`, which avoids the WebSocket and makes thousands of games affordable. The first scripted agent (commit `fa0f648`) oscillated between targets and moved back under diving aliens, and averaged 345.7 points on the 21 training seeds. Keeping the current target unless another is clearly closer, and blocking moves into the column of a low diver, raised the mean to 2,119.5.

The weighted agent then survived most 2-minute games, so we ran 1-hour games to see how long each policy lasts.

![Long-game lives trajectories](results/figures/survival.svg)

*Figure 1. Remaining lives in 1-hour games (108,000 frames) on game seeds 2100 to 2102, for the manual weights and for search seed 7 of each optimizer trained on 2-minute games.*

In Figure 1 the manual weights survive the full hour on all three seeds, while the trained policies lose all their lives in 7 of 9 games, the earliest after 14.8 minutes. A 2-minute score does not show this difference, so from here on we measure 1-hour survival as well and compare 2-minute with 10-minute training.

## 3. Approach and agent architecture

### 3.1 Agents

| Agent | Module | Description |
|:--|:--|:--|
| Dummy | `agents/dummy_agent.py` | Trivial baseline that picks a random valid action or waits |
| Scripted | `agents/scripted_agent.py` | Simple baseline that dodges the lowest diving alien, otherwise follows a target and shoots when aligned |
| Weighted (manual) | `agents/weighted_agent.py` | Linear utility with hand-tuned weights, which shows whether the search adds anything |
| Weighted (trained) | `agents/weighted_agent.py` | Same policy with the weights selected by Random Search, Local Search or Differential Evolution (DE) |

The weighted agent is a model-based utility agent. It keeps a small memory of where diving aliens will land, gives each action a utility and picks the best one. With only four weights, the trade-offs between actions can be read directly.

### 3.2 Features

When a diving alien is first seen at `y <= 3`, the agent stores the player's current column as the estimated landing column and keeps it until the dive ends. For each action, `next_x` is the player's column after that action, and the features are the following:

| Feature | Definition |
|:--|:--|
| Danger `D` | Largest value, over the diving aliens with `y <= 3`, of `max(0, 1 - d / 1.5) / (1 + y)`, where `d` is the horizontal distance from `next_x` to the alien or to its estimated landing column, whichever is smaller |
| Shoot opportunity `S` | `max(0, 1 - c / 0.8)` when the action is to shoot and 0 otherwise, where `c` is the horizontal distance to the closest alien |
| Alignment `A` | Reduction in the distance to the closest alien after moving, and 0 without movement |
| Movement cost `M` | 1 when moving and 0 otherwise |

### 3.3 Decision

$$U(a) = -w_d D(a) + w_s S(a) + w_a A(a) - w_m M(a)$$

The agent picks the action with the highest utility. Ties go to waiting first, and then follow the game's action order. The agent dodges when the drop in weighted danger is larger than the movement cost plus any shooting or alignment value it gives up, so it can also choose to stay in danger, as happens in Section 5.5.

```mermaid
flowchart LR
    S["Game state"] --> A["Valid actions + wait"]
    S --> T["Estimated landing columns of low divers"]
    A --> F["Danger, shoot, alignment, movement cost"]
    T --> F
    F --> W["Utility U(a)"]
    W --> M["Best action"]
    M --> S
```

*Diagram 1. Decision loop of the weighted agent, repeated every frame. The landing columns are the only memory kept between frames, and they are cleared when a game ends.*

Diagram 1 shows that the search only changes the weights in the utility step, so every weighted policy in this report sees the same features.

### 3.4 Weight optimization and search space

We maximize the mean final score over 21 training seeds. Because the controller picks an action by comparing utilities, a small change to the weights can leave every decision unchanged, but once two actions swap order a single different move can change the rest of the game. This makes the score a poor source of gradients, so we use three search methods that need only the scores returned by the simulator.

Each run evaluates the manual weights plus 32 proposals, then compares the manual weights and the five best proposals on 10 validation seeds. The highest validation mean wins, and a tie with the manual weights keeps the manual weights. Training and validation games last 2 minutes (3,600 frames) or 10 minutes (18,000 frames).

| Weight | Search bounds | Manual value |
|:--|:--:|--:|
| Danger | 2.0 to 24.0 | 8.0 |
| Shoot opportunity | 0.5 to 6.0 | 2.0 |
| Alignment | fixed | 1.0 |
| Movement cost | 0.05 to 0.85 | 0.35 |

Multiplying every weight by the same positive constant preserves the action ranking, so we fix alignment at 1.0 and express the other weights relative to it. A move of one cell can improve alignment by at most 1. Keeping movement cost between 0.05 and 0.85 penalizes oscillation while leaving a full one-cell improvement worthwhile when danger is unchanged. The shooting range spans rewards below and above that unit gain for a perfectly aligned shot. The wider danger range lets the controller favour an evasive move over a well-aligned shot even when height reduces the danger term. These bounds are design choices around the manual policy. They exclude controllers that ignore a feature entirely.

Each method uses the 32 proposals differently.

* Random Search tests how far uniform sampling alone can go in three dimensions. It ignores previous scores, so a search seed produces the same candidates at both training lengths.
* Local Search tests whether small changes to a strong manual policy are enough. It samples within 10% of each range around the best weights so far, clipped to the bounds, and moves only when the training mean improves. This can miss good solutions far from the starting point.
* Differential Evolution tests whether combining changes across weights helps. It starts with 8 random vectors and runs 3 generations of 8 trials (`DE/best/1/bin`, `F = 0.6`, `CR = 0.8`). The population provides several starting points, but the budget allows only three rounds of adaptation.

### 3.5 Training cost

| Runs | Frames with 2-minute games | Frames with 10-minute games | Ratio |
|:--|--:|--:|--:|
| First 9 runs (3 methods × 3 search seeds) | 22,420,723 | 105,673,829 | 4.71 |
| Random Search, block 1 (7 search seeds) | 17,570,416 | 80,474,568 | 4.58 |
| Random Search, block 2 (13 search seeds) | 33,181,184 | 154,321,164 | 4.65 |

The number of candidates is the same for both training lengths, but 10-minute training simulates about 4.6 times as many frames. Our comparison therefore fixes the number of candidates, and the 10-minute runs use more compute.

## 4. Methodology

### 4.1 Pipeline

```mermaid
flowchart LR
    TR["Training seeds 0-19, 42<br/>(manual + 32 proposals)"] --> TOP["Manual + 5 best"]
    TOP --> VAL["Validation seeds 1000-1009"]
    VAL --> FRZ["Frozen weights"]
    FRZ --> E1["2-minute evaluation<br/>(2100-2129, 2200-2229)"]
    FRZ --> E2["1-hour holdout<br/>(2300-2329)"]
    FRZ --> E3["Random Search replication<br/>(2400-2429)"]
```

*Diagram 2. Training, selection and evaluation, with the game seeds used in each step.*

As Diagram 2 shows, the weights are frozen before any evaluation game is played. All experiments use the offline simulator, and the tests check frame by frame that it produces the same states as the game server on seeds 0, 7 and 42.

### 4.2 Seeds

| Game seeds | Use |
|:--|:--|
| 0 to 19 and 42 | Training, and development of the scripted agent |
| 1000 to 1009 | Validation |
| 2000 to 2029 | Exploratory check while writing the evaluator (not reported) |
| 2100 to 2129 | 2-minute evaluation of the 2-minute training (360 games), with 1-hour games on the first three seeds |
| 2200 to 2229 | 2-minute comparison of both training lengths (630 games), with 1-hour games on the first three seeds |
| 2300 to 2329 | 1-hour holdout for the three methods (570 games) |
| 2400 to 2429 | Random Search replication, with 2-minute and 1-hour games |
| 2500 to 2529 | 1-hour games with swapped weights (720 games) |

The search seeds are 7, 17 and 27 for the three methods. The Random Search replication adds seeds 37 to 97 (block 1) and 107 to 227 (block 2), both in steps of 10.

### 4.3 Metrics and statistics

In 2-minute games we report the score, the waves cleared and the lives lost. The score is also the training objective. In 1-hour games we report the restricted mean survival time, which is the mean of the survival time capped at 60 minutes, because many games are still running at the limit. We add the number of games that reach the limit and the mean time to the first lost life, capped in the same way.

We pair policies by game seed. For trained policies we first average the three search runs within each game seed. For each comparison we then resample the 30 paired game seeds 10,000 times (bootstrap seed 2026) and take percentile intervals for the mean difference. These intervals describe variation across games for the fitted policies. In the Random Search replication we resample search seeds and game seeds independently to include both sources of variation.

We apply the Bonferroni correction separately to each family of contrasts. On seeds 2100 to 2129, H1 has six contrasts (two baselines × three metrics), separate from the five score contrasts between weighted policies. The comparison of training lengths on seeds 2200 to 2229 and the survival holdout on seeds 2300 to 2329 each have six main contrasts. The weight swap on seeds 2500 to 2529 has twelve (four effects × three search seeds).

The `±` in Tables 1a and 4 gives the standard deviation across 30 game seeds. Each seed contributes one game for Dummy, Scripted and the manual weights, or the mean of three search runs for each trained policy. Averaging runs can reduce the apparent spread. For the 2-minute evaluations, `std_score_by_search_run` in each `summary.json` reports the score spread of each run separately.

### 4.4 Preprocessing and leakage

The features are computed from each state with fixed formulas, so no scaler or statistic is fitted to data. Training and validation seeds never appear in an evaluation set.

The evaluation sets were used in sequence, and some results led to new experiments. The 1-hour games on seeds 2100 to 2102 led us to try 10-minute training, which we compared on seeds 2200 to 2229 and then tested on 2300 to 2329. Random Search had the largest gain and a wide variation between search seeds, so we trained 7 new pairs and evaluated them on 2400 to 2429. The interval of that block included zero (-8.0 to +28.5 minutes), and we added 13 more pairs on the same game seeds. We report the two blocks separately and together. The weight swap of Section 5.5 came last, to explain the survival differences already seen in the holdout, and uses new game seeds.

## 5. Evaluation and conclusion

### 5.1 2-minute games (seeds 2100 to 2129)

In the tables, 2m and 10m are the length of the training games.

*Table 1a. Mean ± standard deviation on 30 held-out game seeds (`results/evaluation/summary.json`).*

| Policy | Score | Waves cleared | Lives lost |
|:--|--:|--:|--:|
| Dummy | 172.7 ± 105.8 | 1.13 ± 0.57 | 3.00 ± 0.00 |
| Scripted | 1894.7 ± 522.1 | 9.43 ± 2.34 | 1.93 ± 0.91 |
| Weighted (manual) | 2362.3 ± 114.8 | 11.27 ± 0.45 | 0.10 ± 0.31 |
| Random (2m) | 2393.8 ± 91.7 | 11.36 ± 0.36 | 0.39 ± 0.34 |
| Local (2m) | 2369.0 ± 73.8 | 11.21 ± 0.25 | 0.14 ± 0.23 |
| DE (2m) | 2352.6 ± 65.8 | 11.18 ± 0.24 | 0.12 ± 0.16 |

*Table 1b. Weighted (manual) minus each baseline on the same 30 game seeds. A negative difference in lives lost favours the weighted agent.*

| Baseline | Metric | Mean difference | 95% CI | Bonferroni 95% CI |
|:--|:--|--:|--:|--:|
| Dummy | Score | +2189.67 | [+2137.00, +2242.01] | [+2116.22, +2258.89] |
| Dummy | Waves cleared | +10.13 | [+9.90, +10.37] | [+9.83, +10.43] |
| Dummy | Lives lost | -2.90 | [-3.00, -2.80] | [-3.00, -2.73] |
| Scripted | Score | +467.67 | [+291.66, +669.67] | [+238.22, +746.45] |
| Scripted | Waves cleared | +1.83 | [+1.07, +2.73] | [+0.83, +3.07] |
| Scripted | Lives lost | -1.83 | [-2.17, -1.53] | [-2.27, -1.43] |

All six adjusted intervals favour the manual weights. Against the stronger baseline, Scripted, the weighted agent scored higher on 25 of 30 seeds, cleared more waves on 21 and lost fewer lives on 29. The evaluator writes these comparisons to `paired_baseline_differences` in `results/evaluation/summary.json`. Section 4.1 of the notebook recomputes them from the saved games.

Table 2 gives single games that can be replayed with `experiments.episode`, using `--agent-seed 7` for the dummy and `results/training_long/random/17/weights.json` for the trained agent.

*Table 2. Score / waves cleared / lives lost in single 2-minute games.*

| Game seed | Dummy | Scripted | Weighted (manual) | Random (10m, search seed 17) |
|:--|:--:|:--:|:--:|:--:|
| 42 (training) | 330 / 2 / 3 | 2330 / 11 / 1 | 2580 / 12 / 0 | 2540 / 12 / 0 |
| 2100 | 140 / 1 / 3 | 1150 / 6 / 3 | 2340 / 11 / 0 | 2440 / 11 / 0 |
| 2101 | 120 / 1 / 3 | 2120 / 10 / 1 | 2490 / 12 / 0 | 2300 / 11 / 0 |
| 2102 | 120 / 1 / 3 | 1560 / 8 / 3 | 2240 / 11 / 1 | 2070 / 10 / 0 |

![Evaluation distributions](results/figures/evaluation.svg)

*Figure 2. Score, waves cleared and lives lost in 2-minute games on seeds 2100 to 2129, with 30 observations per policy.*

The weighted policies are close together around 11 waves and have much less spread than the scripted agent (Figure 2). Random (2m) has the highest mean score but loses more lives than the manual weights (0.39 against 0.10).

*Table 3. Paired score differences between weighted policies.*

| Contrast | Mean | 95% CI | Bonferroni 95% CI | Higher / tied / lower seeds |
|:--|--:|--:|--:|--:|
| Random (2m) − Manual | +31.4 | [-17.8, +80.8] | [-34.1, +97.0] | 17 / 0 / 13 |
| Local (2m) − Manual | +6.7 | [-39.1, +50.4] | [-53.9, +64.7] | 16 / 1 / 13 |
| DE (2m) − Manual | -9.8 | [-54.9, +33.3] | [-68.3, +45.4] | 17 / 1 / 12 |
| Local (2m) − Random (2m) | -24.8 | [-64.7, +13.6] | [-77.7, +24.6] | 14 / 2 / 14 |
| DE (2m) − Random (2m) | -41.2 | [-77.8, -2.0] | [-87.7, +11.7] | 7 / 0 / 23 |

![Paired score differences](results/figures/paired_scores.svg)

*Figure 3. Paired score differences on seeds 2100 to 2129, with 95% intervals (thick bars) and Bonferroni intervals (thin bars).*

In Figure 3 all the intervals against the manual weights include zero. The unadjusted interval of DE against Random excludes zero, but the Bonferroni interval does not, so we cannot rank the three optimizers from these games.

### 5.2 Training curves and the first comparison of training lengths

![Training progress](results/figures/training.svg)

*Figure 4. Best mean training score so far in 2-minute training. The line is the mean of search seeds 7, 17 and 27, the band is their range, and candidate 0 is the manual weights.*

In Figure 4 the three methods rise above the manual training score of 2,342.4. The selected weights also have a higher validation mean (2,417.7 for Random, 2,375.7 for Local and 2,420.7 for DE, against 2,356.0 for manual), but these seeds were used to choose them, and the gain is not clear on the held-out seeds of Table 3.

On seeds 2200 to 2229, the 2-minute scores of the two training lengths are also close, and all six Bonferroni intervals include zero. The 1-hour games on the first three of those seeds show a larger difference, because 17 of 27 games reach the limit after 10-minute training and 9 of 27 after 2-minute training. Three game seeds are too few to conclude from, so we ran the holdout of the next section.

### 5.3 1-hour survival (seeds 2300 to 2329)

*Table 4. Survival in 1-hour games (`results/survival_holdout/summary.json`), mean ± standard deviation across game seeds.*

| Policy | Survival (min) | Reached 60 min | First life lost (min) |
|:--|--:|--:|--:|
| Weighted (manual) | 54.74 ± 12.92 | 23 / 30 | 24.32 ± 20.62 |
| Random (2m) | 24.14 ± 5.52 | 19 / 90 | 11.75 ± 7.79 |
| Random (10m) | 54.08 ± 5.74 | 54 / 90 | 28.47 ± 11.97 |
| Local (2m) | 34.52 ± 6.73 | 23 / 90 | 13.25 ± 8.52 |
| Local (10m) | 44.55 ± 10.14 | 39 / 90 | 23.05 ± 11.49 |
| DE (2m) | 45.61 ± 8.13 | 46 / 90 | 26.40 ± 5.26 |
| DE (10m) | 54.79 ± 7.28 | 68 / 90 | 24.80 ± 11.32 |

*Table 5. Paired survival differences in minutes.*

| Contrast | Mean | 95% CI | Bonferroni 95% CI |
|:--|--:|--:|--:|
| Random (10m) − Random (2m) | +29.9 | [+27.5, +32.2] | [+26.6, +33.0] |
| Local (10m) − Local (2m) | +10.0 | [+5.8, +14.3] | [+4.4, +15.8] |
| DE (10m) − DE (2m) | +9.2 | [+5.8, +12.8] | [+4.7, +14.1] |
| Random (10m) − Manual | -0.7 | [-5.1, +4.7] | [-6.5, +6.9] |
| Local (10m) − Manual | -10.2 | [-15.3, -4.1] | [-16.9, -1.6] |
| DE (10m) − Manual | +0.1 | [-5.0, +5.9] | [-6.5, +8.2] |

![Held-out 60-minute survival](results/figures/survival_holdout.svg)

*Figure 5. Survival in 1-hour games on seeds 2300 to 2329. Left, mean survival and number of games that reach the limit. Right, paired differences with 95% and Bonferroni intervals.*

For the three methods, the policies trained on 10-minute games survive longer than those trained on 2-minute games, and every adjusted interval for this comparison in Figure 5 is above zero. None of them clearly beats the manual weights, since Random and DE have about the same mean survival and Local survives 10.2 minutes less. The 60-minute limit may hide differences between the best policies, because manual reaches it in 23 of 30 games and DE (10m) in 68 of 90.

### 5.4 Random Search replication (seeds 2400 to 2429)

Random Search gives the cleanest comparison of training lengths, because both lengths evaluate the same 32 candidates for each search seed and only the ranking and the selection change. The three original search seeds are not included in Table 6.

*Table 6. Replication with new search seeds. Survival in minutes, mean ± standard deviation across search seeds.*

| Search seeds | Survival (2m) | Survival (10m) | Reached 60 min (2m, 10m) | Difference [95% CI] | Wins / ties / losses | 2-minute score difference |
|:--|:--:|:--:|:--:|--:|--:|--:|
| Block 1 (37 to 97, 7 pairs) | 41.5 ± 20.6 | 50.9 ± 8.9 | 99/210, 127/210 | +9.5 [-8.0, +28.5] | 3 / 1 / 3 | +4.8 |
| Block 2 (107 to 227, 13 pairs) | 30.3 ± 19.6 | 51.0 ± 10.4 | 104/390, 258/390 | +20.7 [+9.3, +32.2] | 7 / 5 / 1 | -5.4 |
| Both (20 pairs) | 34.2 ± 20.1 | 51.0 ± 9.6 | 203/600, 385/600 | +16.8 [+6.8, +27.2] | 10 / 6 / 4 | -1.8 |

On the same game seeds, the manual weights survive 53.8 minutes on average and reach the limit in 23 of 30 games.

![Random-search replication per search seed](results/figures/random_replication.svg)

*Figure 6. Survival difference between 10-minute and 2-minute training for each search seed. Open circles are pairs where both lengths selected the same weights.*

The gain depends on the search seed, from +54.8 minutes (seed 47) to -21.9 minutes (seed 87), as Figure 6 shows. In 6 of the 20 pairs both lengths selected the same weights, so the difference is zero. The standard deviation across search seeds also falls from 20.1 to 9.6 minutes with longer training.

### 5.5 Failure and weight analysis

A lost life returns the score to the last checkpoint, so it costs only the points earned since then, and the score gives no bonus for the lives that remain. In a 2-minute game a policy can lose two lives and still score well. In a longer game an early Game Over costs more, because the policies that survive keep scoring.

Game seed 2300 shows this with search seed 27 of Random Search. After two minutes both policies have cleared 11 waves, with 2,360 points for the 2-minute training and 2,380 for the 10-minute training, but the first has one life left and the second has three. At frame 13,288 (7.4 minutes) the first policy waits while an alien dives at it and loses its last life, although moving to either side would have avoided the hit. The second policy reaches the full hour. Section 6.2 of the notebook replays this decision.

The results per search seed are in `results/survival_holdout/search_seed_analysis.csv`. The largest gain is Random with seed 27, which goes from 7.1 to 58.8 minutes while danger rises from 6.25 to 18.23 and movement cost falls from 0.67 to 0.08. In the three original Random seeds, 10-minute training selected a movement cost between 0.06 and 0.09. Longer training made two runs worse. Local with seed 17 had kept the manual weights after 2-minute training and fell from 54.7 to 40.2 minutes, and DE with seed 17 fell from 60.0 to 55.6. Several weights change at the same time in every run, so this comparison does not say which one causes the difference in survival.

To find out which weight makes the difference, we took the two agents of each original Random Search seed and swapped their weights. Danger, shoot opportunity and movement cost each take the value from 2-minute or from 10-minute training, which gives eight agents per search seed. Each agent played the same 30 new game seeds (2500 to 2529) for up to one hour, 720 games in total. The effect of a weight is the mean change in survival when only that weight goes from the 2-minute to the 10-minute value, averaged over the four combinations of the other two.

*Table 7. Mean survival in minutes by origin of the danger weight and the movement cost, averaged over the two shoot weights (`results/weight_swap/summary.json`).*

| Search seed | Both from 2m | Only movement cost from 10m | Only danger from 10m | Both from 10m |
|:--|--:|--:|--:|--:|
| 7 | 51.5 | 55.3 | 39.8 | 51.6 |
| 17 | 17.7 | 56.3 | 1.8 | 45.8 |
| 27 | 8.3 | 52.1 | 59.7 | 58.3 |

![Effect of swapping each weight](results/figures/weight_swap.svg)

*Figure 7. Change in mean survival when each weight goes from its 2-minute to its 10-minute training value, with 95% and Bonferroni intervals over 30 game seeds. The last row is the interaction, the effect of movement cost with the 10-minute danger weight minus its effect with the 2-minute one.*

Figure 7 shows that movement cost and danger explain the differences. The lower movement cost increases survival by 41.3 minutes in seed 17 and 21.2 in seed 27. In seed 7, where the cost was already low, the gain is 7.8 minutes and its Bonferroni interval includes zero. The danger weight also matters, and survival follows its direction. Raising it in seed 27 adds 28.8 minutes, while 10-minute training lowered it in seeds 7 and 17, which costs 7.7 and 13.2 minutes. Shoot opportunity has no clear effect in any seed.

The lower movement cost does not need a higher danger weight to help. In seed 27 either change alone takes mean survival from 8.3 to more than 50 minutes, and making both adds little, which is why the interaction is -45.2 minutes. The 60-minute limit may contribute to this interaction because either change alone brings survival close to the limit. In seeds 7 and 17 the interaction intervals include zero.

Under the decision rule in Section 3.3, a lower movement cost makes dodging more attractive for the same reduction in danger. Alignment and shooting opportunity also influence which action wins. Agents whose ratio of movement cost to danger weight is at least 0.08 survive 17.8 minutes or less on average, and those in which it is at most 0.04 survive 38.7 or more. We noticed this pattern after seeing the results, and it covers only these three pairs of agents.

### 5.6 Answers to the hypotheses and conclusion

* H1 is supported by all six adjusted intervals (Table 1b). On average, the manually weighted agent scored more, cleared more waves and lost fewer lives than both baselines.
* H2 remains inconclusive because the interval for each optimizer's score difference against the manual weights includes zero after training on 2-minute games. These results establish neither an improvement nor equivalence.
* H3 holds on average across the three original search seeds, with mean survival gains of 29.9 minutes for Random, 10.0 for Local and 9.2 for DE. All three adjusted intervals exclude zero, although Local and DE each did worse on search seed 17.
* H4 is supported by the 13 new pairs in block 2, which gained an average of 20.7 minutes of survival with longer training. Across both blocks, 10 of 20 pairs improved, 6 tied and 4 got worse.

The clearest benefit of longer training appeared in survival. Across the 20 Random Search pairs, increasing the training horizon from 2 to 10 minutes raised mean survival within the hour by 16.8 minutes (95% CI [6.8, 27.2]), while the mean score at two minutes changed by just −1.8 points. The benefit varied with the search seed. In the three original Random Search pairs, agents survived longer on average with a lower movement cost and with a higher danger weight, while the shoot weight had no clear effect. We found no clear advantage over the manual weights in either score or survival. In survival there was little room for one, since the manual weights already reach the 60-minute limit in 23 of 30 games. Training was still useful to show that the length of the training games changes survival, and that movement cost and danger are the weights that matter most for it.

### 5.7 Limits

1. We tested one linear policy with four features, one set of bounds, 32 proposals per run and fixed training and validation seeds.
2. Local Search and DE have three search seeds each, which is too few to rank the optimizers.
3. The 60-minute limit cuts the survival of the best policies.
4. The agent aligns with the current position of the alien and does not predict where it will be when the laser arrives.
5. We added block 2 after seeing block 1, and both use the same 30 game seeds, so block 2 tests new searches on games already used.
6. Both horizons used 32 proposals, but longer training and validation consumed about 4.6 times as many simulated frames. The comparison cannot separate the benefit of seeing later waves from the effect of spending more compute.
7. All the results are offline. In the live game, network delay can change the frame in which an action is applied.

### 5.8 Next steps

We would replicate Local Search and DE with more search seeds and compare the optimizers with the same number of simulated frames. We would also test the ratio between movement cost and danger on a grid of values chosen in advance, add a prediction of the alien's position to the alignment feature, and raise the 60-minute limit to separate the best policies.

## 6. Issues (Space Invaders)

We did not change `server/logic.py`, `agents/manual_agent.py` or `agents/base_agent.py`, so the issues in those files can be reproduced in this fork.

### 6.1 Diving aliens can cross the ship without a collision (`server/logic.py`)

`SpaceInvaders.update()` checks the collision between an alien and the ship only at the final position of each frame (`server/logic.py:268-269`). An alien that enters and leaves the collision radius of 0.8 within one frame does not cost a life. The size of the error depends on the frame rate. At 8 FPS or less, an alien at the maximum dive speed of 14 moves more than the collision diameter of 1.6 cells and can go straight through the ship. At the default 30 FPS it moves less than that, so only grazing contacts at the edge of the radius are missed.

To reproduce the first case, run this code from the root of the repository, in which the ship does not move:

```python
from server.logic import SpaceInvaders

game = SpaceInvaders(seed=42, fps=4)
for step in range(1, 30):
    game.update(1 / game.fps)
    if step in (28, 29):
        alien = game.aliens[7]
        print(step, f"({alien.x:.3f}, {alien.y:.3f})", "lives =", game.lives)
```

```text
28 (5.200, 1.105) lives = 2
29 (4.838, -0.895) lives = 2
```

![Missed low-FPS collision](results/figures/collision.svg)

*Figure 8. Path of alien 7 between frames 28 and 29 at 4 FPS (seed 42). It crosses the collision radius of the ship and no life is lost.*

In Figure 8 the alien goes through the ship at `(5, 0)` between the two frames. With an alien placed at `(5.0, 0.85)` and diving at speed 14, the collision is missed at 4, 5, 6 and 8 FPS and detected at 9, 10 and 30 FPS.

At the default 30 FPS, seed 2202 reproduces a grazing collision using only legal moves. Starting at frame 1, move west for four frames, move east once at frame 113 and wait on every other frame. The ship is stationary at `(2, 0)` as alien 4 passes it. The code projects the ship's position onto the segment between frames 121 and 122 and clamps the projection to the segment.

```python
import math
from server.logic import SpaceInvaders

game = SpaceInvaders(seed=2202, fps=30)
for frame in range(1, 124):
    if frame <= 4:
        game.move_player("WEST")
    elif frame == 113:
        game.move_player("EAST")
    game.update(1 / game.fps)
    alien = game.aliens[4]
    if frame == 121:
        x0, y0 = alien.x - game.player_x, alien.y - game.player_y
    elif frame == 122:
        x1, y1 = alien.x - game.player_x, alien.y - game.player_y

dx, dy = x1 - x0, y1 - y0
t = max(0.0, min(1.0, -(x0 * dx + y0 * dy) / (dx * dx + dy * dy)))
closest = math.hypot(x0 + t * dx, y0 + t * dy)
print(f"start {math.hypot(x0, y0):.6f}, closest {closest:.6f}, end {math.hypot(x1, y1):.6f}")
print(f"lives after frame 123 = {game.lives}")
```

```text
start 0.802809, closest 0.795265, end 0.814035
lives after frame 123 = 3
```

Both sampled distances exceed 0.8, but the alien passes inside the radius between samples. A continuous collision check would cost the player a life. The current game ends the dive at frame 123 with all three lives intact.

### 6.2 Start does not restart the game after Game Over (`server/server.py`)

In the original server (commit `a3cf53e`), a Game Over returns the server to the lobby but keeps the finished game. `on_start_sim()` then sets the state to running without resetting the game, so pressing **Start** in the viewer ends the game again on the next frame. The player has to press **Reset** first.

To reproduce it, run this code from the root of the original commit (`git worktree add ../template-original a3cf53e`):

```python
import asyncio
from server.server import SpaceInvadersGameServer


async def main():
    server = SpaceInvadersGameServer(seed=42)
    await server.on_player_connect(1)
    while not server.game.game_over:
        await server.tick(1 / 30)
    await server.on_start_sim()
    await server.tick(1 / 30)
    print(server.state.name, "lives =", server.game.lives)


asyncio.run(main())
```

The original server prints `LOBBY lives = 0`. In this fork `on_start_sim()` resets a finished game, and the same code prints `RUNNING lives = 3`.

### 6.3 The manual agent cannot shoot on native Windows (`agents/manual_agent.py`)

The template README does not mention Windows, but the manual agent has a separate branch for systems without `termios`, such as native Windows. In that branch the agent reads a line with `sys.stdin.readline().strip().lower()` (`agents/manual_agent.py:78`) and then compares it with `" "` (`agents/manual_agent.py:83`). The `strip()` call removes the space, so the shoot action can never be reached.

To reproduce it, run the manual agent on native Windows and press Space and Enter, or run Section 7.2 of the notebook, which simulates that branch on any system. The notebook sends the inputs `a`, space and `q`, and only the move is transmitted.
