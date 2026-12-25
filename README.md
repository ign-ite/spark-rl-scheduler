# spark-rl-scheduler

Deep reinforcement learning agents (REINFORCE, DQN, C51, Rainbow-style DQN, QR-style DQN, all on TF-Agents) that place Spark-style job executors onto a small simulated cluster of heterogeneous VMs, compared against classical schedulers (FIFO, FCFS, Fair, Capacity, Round Robin, Min-Min).

**Credit.** This project is built on [RM_DeepRL](https://github.com/tawfiqul-islam/RM_DeepRL) by Tawfiqul Islam. The cluster simulator, the scheduling-as-MDP formulation and the structure of the training scripts derive from that work, and we are grateful for it. What this repository adds is more agents, more metrics, a baseline-scheduler suite, and a set of "Phase 2" experiments (reward-weight search, spot pricing, job batching, transfer learning). Mistakes in those additions are ours.

**Status.** Research prototype. The only committed measurements are one single-seed Phase 2 run, and they were produced with a workload-loading bug that collapses every job to the same trivial shape (see [Results](#results)). Read them as a log of what was run, not as evidence that the extensions work.

## Problem formulation

One episode schedules a fixed list of jobs, in arrival order, onto a fixed cluster (`src/rm_environment.py`, `src/cluster.py`).

- **Cluster:** 9 VMs: 3 x (4 CPU, 12 GB, price 1), 3 x (8 CPU, 24 GB, price 2), 3 x (12 CPU, 36 GB, price 3).
- **Job:** arrival time, type (1-3), CPU and memory per executor, number of executors, duration. Deadline is `arrival + 1.5 x duration`.
- **State:** free CPU and free memory of each VM (18 integers) followed by `(type, cpu, mem, executors still to place)` for the next `job_batch_size` jobs. 22 integers at the default of 1.
- **Action:** one of 10 discrete actions. `0` waits (the clock jumps to the next job completion and frees its resources); `1..9` places one executor of the current job on that VM.
- **Step reward:** `+1` for a valid placement, `-1` for a wait. The episode ends with `-200` on a placement that does not fit, a wait when nothing is running, or a placement that leaves too little total capacity for the job's remaining executors, and with `-50` on a wait in the middle of placing a job.
- **Placement penalty:** when the last executor of a job is placed, its duration grows by `placement_penalty` percent (default 30) if the placement does not suit the job type. In the code, type 3 jobs want all executors on one VM, and types 1 and 2 want every executor on a different VM.
- **Terminal reward:** only if every job was placed: `fixed_episodic_reward x sum(w_i x objective_i)` over five objectives normalised to roughly [0, 1]: VM cost, average job duration, CPU/memory utilisation, throughput, deadline adherence. `w` defaults to throughput only (`[0, 0, 0, 1, 0]`), is resampled from a Dirichlet each episode if `use_dirichlet_weights` is on, or is fixed by the caller (Phase 2).

The `beta` cost/time trade-off inherited from RM_DeepRL is still read from the config but no longer enters the reward; it only appears in output file names.

## What is implemented

| Component | File | Notes |
|---|---|---|
| REINFORCE | `src/REINFORCE_tfagent.py` | TF-Agents `ReinforceAgent`. Writes its returns CSV to a hard-coded Windows path (line 114). |
| DQN | `src/DQN_tfagent.py` | `DqnAgent`; optional recurrent Q-network via `use_recurrent_policy`. |
| C51 | `src/C51_tfagent.py` | `CategoricalDqnAgent`, 51 atoms, 2-step returns. |
| Rainbow-style DQN | `src/R_DQN_tfagent.py` | Dueling head, noisy layers, 2-step returns, on a plain `DqnAgent`. The atom outputs are summed to a scalar Q-value and the replay buffer samples uniformly, so it is not distributional or prioritised in practice. |
| QR-style DQN | `src/QR_DQN_tfagent.py` | Quantile head averaged to scalar Q-values before the loss. |
| Baselines | `src/baseline_schedulers.py` | FIFO, FCFS, Fair, Capacity, Round Robin, Min-Min. They use their own scheduling loop, which treats a job as one unit (executor counts are ignored), and their own cost accounting. |
| Agents vs baselines | `src/comparison.py` | Trains REINFORCE, DQN, C51, Rainbow, runs the baselines, writes plots and a summary CSV to `output/`. |

Phase 2 (`src/phase2/`, all experiments use the Rainbow-style agent):

1. **Reward-weight search** (`run_extension1.py`, `bayesian_simplex_search.py`). Draws 20 weight vectors by Latin Hypercube Sampling normalised onto the simplex, trains a fresh agent for 500 episodes on each, picks the one with the highest mean return, then trains it for 2,000 episodes and compares it with two fixed presets. Despite the name "Bayesian Simplex Search" there is no surrogate model; it is a one-shot LHS search. `dirichlet_weight_optimiser.py` is the earlier projected-gradient attempt, no longer used.
2. **Spot pricing** (`run_extension2.py`, `pricing_model.py`). Per-step Ornstein-Uhlenbeck prices (theta 0.15, sigma 0.20, clipped to 0.1-3x base, reset to base each episode). Trains under static and spot prices and compares with FIFO.
3. **Job batching** (`run_extension3.py`, `batch_scheduler.py`). A wrapper applies up to B actions per decision call and records `decision calls / actions`.
4. **Transfer learning** (`run_extension4.py`, `cluster_env_v2.py`). A 13-VM variant with job demands scaled 1.25x. Compares training from scratch with loading the first two layers of a 9-VM checkpoint (zero-padded where shapes differ), either frozen or fine-tuned at a tenth of the learning rate.

`run_ablation.py` adds five random weight vectors for (1) and a random-init, low-learning-rate run for (4). `run_seeds.py` runs one (extension, seed) pair at a time and saves `metrics.json` and a learning curve under `results/phase2/seeds/`; `aggregate_seeds.py` reports mean +/- std across seeds with Welch and paired t-tests, Cohen's d and a Bonferroni threshold of 0.05/3.

## Results

Full write-up: [PHASE2_RESULTS.md](PHASE2_RESULTS.md). Raw numbers: [results/phase2/phase2_summary.csv](results/phase2/phase2_summary.csv), produced by the run logged in `results/phase2/full_run_v5.log`. One seed, CPU only, Python 3.9. "Return" and "cost" are means over the last 20% of training episodes, not a separate greedy evaluation.

| Experiment | Variant | Mean return | Mean cost | Calls per action |
|---|---|---|---|---|
| 1. Weight search | fixed_cost | 12.21 | 37.96 | |
| | fixed_balanced | 16.79 | 43.78 | |
| | searched w* | 22.75 | 53.38 | |
| 2. Pricing | Rainbow, static | | 43.25 | |
| | Rainbow, spot | | 40.67 | |
| | FIFO, spot | | 95.00 | |
| 3. Batching | B = 1 / 2 / 4 / 8 | | | 1.00 / 0.56 / 0.37 / 0.26 |
| 4. Transfer (13 VMs) | scratch | 22.79 | 55.71 | |
| | transfer, frozen | 12.36 | 32.23 | |
| | transfer, fine-tuned | 13.42 | 35.14 | |
| | FIFO | | 15.00 | |

What these numbers do and do not show:

- **The workload was not the one in `input/jobs.csv`.** `src/workload.py` reads the header-less CSV with `csv.DictReader`, so the first row becomes the header and every remaining job falls back to defaults: arrival 0, type 1, 1 CPU, 1 GB, 1 executor, duration 1. The committed numbers match that workload exactly (FIFO costs 95.0 on 9 VMs and 15.0 on 13 VMs, which is what 49 unit jobs produce). Job types, the placement penalty, arrival times and deadlines therefore played no part.
- **Episodes mostly end in failure.** The agent figures are a per-placement sum of VM prices. Placing all 49 unit jobs that way costs at least 99 on the 9-VM cluster, so mean costs of 32-56 mean a typical episode ended on an invalid move with roughly half the jobs placed. The reward weights only enter the terminal reward of a completed episode, so the weight-search comparison is largely a comparison of training noise. The winning vector changed between the two logged runs (candidate 16 in `full_run_v4.log`, candidate 3 in `full_run_v5.log`), and neither is the vector quoted in PHASE2_RESULTS.md.
- **"Return" is not the environment return.** The Phase 2 training loops step the environment twice per iteration, add up only one of the two rewards, and never add the terminal reward. It is a rough count of placements made.
- **Lower cost here means less work done, not cheaper scheduling.** Cost tracks return in every row above. The transfer agents are "cheaper" than scratch because they place about half as many executors.
- **Agent and FIFO costs are not comparable.** The FIFO figures are VM busy time x price, computed by different code from the agents' per-placement sum, and FIFO finishes every job. The "57% cheaper than FIFO" figure in the write-up, and FIFO's apparent win in experiment 4, are both artefacts of that.
- **Spot vs static** differs by 6% on one run each. Prices are not part of the state, so the agent cannot react to them, and the FIFO baseline ignores spot prices (its cost is constant at 95.0).
- **Batching** reports `calls / actions`, which is about 1/B by construction. No scheduling latency or quality is measured.
- **Deadline adherence** is 0% throughout.
- **Multi-seed results are not in the repository.** The seed runner and aggregation script exist, but `results/phase2/seeds/` was never committed, so no confidence interval or significance test backs any number above.
- No Phase 1 (agent vs baseline) results are committed; `output/` is git-ignored.

## Running it

```bash
git clone https://github.com/ign-ite/spark-rl-scheduler.git
cd spark-rl-scheduler
python3.9 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt scipy scikit-learn tqdm
```

`requirements.txt` is unpinned and omits `scipy`, `scikit-learn` and `tqdm`, which Phase 2 imports. The logged run used Python 3.9 with TensorFlow 2.11.0 and tf-agents 0.16.0; TF-Agents is tied to specific TensorFlow releases, so pin a matching pair rather than taking the latest of each.

Before the first run, edit `settings/config.ini`: `root` is an absolute path from the author's machine and overrides the auto-detected repository root, so set it to your checkout or delete the line. Keys that take effect:

| Key | Section | Effect |
|---|---|---|
| `algo` | `drl` | `reinforce`, `dqn`, `c51`, `rb_dqn`, `qr_dqn` |
| `workload` | `drl` | CSV file under `input/` (`jobs.csv`, `jobs_burst.csv`, `jobs_test.csv`) |
| `iteration` | `drl` | Training iterations for `src/main.py` |
| `fixed_episodic_reward`, `placement_penalty`, `pp_apply` | `drl` | Terminal reward scale; duration penalty in percent and its on/off switch |
| `use_dirichlet_weights` | `reward` | Random objective weights each episode |
| `enable_stochastic_pricing`, `price_variance` | `pricing` | Gaussian noise on VM prices every step |
| `job_batch_size` | `scheduler` | Number of upcoming jobs in the state (changes the observation size, so checkpoints are tied to it) |
| `use_recurrent_policy` | `agent` | Recurrent Q-network, DQN only |
| `trace_type` | `workload` | `synthetic`, `google` or `alibaba` column mapping |

`beta`, `epsilon`, `learning_rate` and `gamma` are parsed but not used by the agents, whose hyperparameters are set in each `*_tfagent.py`. The committed config has the four extension flags switched on and `job_batch_size=4`; the Phase 2 write-up describes a 22-dimensional state, i.e. `job_batch_size=1`.

```bash
python src/main.py                 # train the agent named by `algo`
python src/comparison.py           # four agents + six baselines; prompts for the iteration count
python run_phase2.py --smoke-test  # all four extensions + ablations, 50-100 iterations each
python run_phase2.py               # full run (10,000 / 10,000 / 5,000 / 5,000 iterations), rewrites phase2_summary.csv
python run_seeds.py --experiment all --seeds 0,1,2 --smoke-test
python aggregate_seeds.py          # after the seed runs
```

Run the root-level scripts from the repository root. `run_all_seeds.sh` and `gpu_run.sh` wrap `run_seeds.py` (one process per seed, for memory reasons) but hard-code a conda environment path that you must change. Per-run CSVs, logs and plots go to `output/`; Phase 2 plots and the summary go to `results/phase2/`.

## Repository layout

```
src/
  main.py, utilities.py, constants.py    entry point, config loader, defaults
  definitions.py, cluster.py, workload.py VM/job classes, cluster and state layout, CSV loader
  rm_environment.py                      ClusterEnv (TF-Agents PyEnvironment)
  *_tfagent.py                           REINFORCE, DQN, C51, Rainbow-style (R_DQN), QR-style
  baseline_schedulers.py, comparison.py  classical schedulers; agents-vs-baselines driver
  phase2/                                the four extensions, 13-VM env, ablations
  not complete/, reshape error/, other/  abandoned experiments (Rainbow/QR drafts, PPO, DDPG, IQN, toy envs); not used
run_phase2.py, run_seeds.py, aggregate_seeds.py, run_all_seeds.sh, gpu_run.sh
settings/config.ini                      run configuration
input/                                   jobs.csv (50 rows), jobs_burst.csv (100), jobs_test.csv (5), no header row
results/phase2/                          summary CSV, plots and logs of the committed run
checkpoints/phase1_rainbow/              9-VM Rainbow checkpoint used as the transfer source
PHASE2_RESULTS.md                        Phase 2 write-up
bds_research_paper.txt, final_review_report/  LaTeX drafts of the paper and project report
extras/                                  older copy of comparison.py and a plotting snippet
```

## Limitations

- The workload loader bug above invalidates the committed numbers; it has to be fixed and the experiments re-run before any claim can be made.
- A single 9-VM cluster and a fixed job list of at most 100 jobs, replayed identically every episode. No real trace has been run; the Google/Alibaba parsers only map column names.
- The agent has no action masking, so most of what it must learn is which placements are legal; an invalid action ends the episode.
- Metrics are taken from training episodes under an exploring policy. There is no held-out workload and no greedy evaluation in the Phase 2 runners.
- The agents and the baselines are measured by different code paths with different cost accounting.
- Seeding covers Python, NumPy and TensorFlow but not the pricing model's own generator, and the weight-search candidates use a fixed seed.
- There are no tests.

## License

Apache License 2.0, see [LICENSE](LICENSE).
