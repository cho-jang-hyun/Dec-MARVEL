# Dec-MARVEL: Decentralized Multi-Agent Exploration without Communication under Budget Constraints

[![Project Page](https://img.shields.io/badge/Project-Page-blue.svg)](https://cho-jang-hyun.github.io/dec-marvel/)
[![arXiv](https://img.shields.io/badge/arXiv-2607.09060-b31b1b.svg)](https://arxiv.org/abs/2607.09060)

This repository hosts the code for our paper **[Dec-MARVEL: Decentralized Multi-Agent Exploration without Communication under Budget Constraints](https://arxiv.org/abs/2607.09060)**, accepted to IEEE Robotics and Automation Letters (RA-L). Dec-MARVEL is a decentralized and non-communication extension of [MARVEL](https://arxiv.org/abs/2502.20217) (ICRA 2025).

<!-- Dec-MARVEL targets multi-robot (e.g., multi-UAV) exploration where communication is unreliable, sensing has a constrained field of view (FoV), and each robot has a finite travel budget that must cover its return to base. It is a decentralized, communication-free multi-agent reinforcement learning (MARL) policy: each robot jointly selects its next waypoint and sensing heading from its own belief map, its remaining budget, and opportunistic observations of teammates. Robots **do not communicate**. A teammate is seen only when it falls inside the robot's FoV, and a temporal trajectory encoder turns the recent trajectories of detected teammates into tokens, which are fused into the graph-attention policy. Budget features let the policy trade exploration against the remaining budget. Training follows centralized training with decentralized execution (CTDE): a critic built on the merged belief of all robots, with separate value heads before and after the map is complete, is used only at training time, and a budget curriculum tightens the budget as the success rate rises. -->

## Setup instructions

Use conda to set up your environment:

```bash
conda env create -f dec_marvel.yml
conda activate dec_marvel
```

The environment was built with Python 3.11, PyTorch 2.5.1 (CUDA 12.4) and Ray.

## Evaluation

1. A trained checkpoint is included at `model/dec_marvel_pretrained/latest.pth` and is loaded by default, so you can run the evaluation without training. To evaluate a model you trained yourself, set `LOAD_FOLDER_NAME = 'dec_marvel'` in `test_parameter.py` (the default output folder of `driver.py`).
2. Set the test parameters in `test_parameter.py`, such as the budgets (`TEST_BUDGET_TIMESTEPS_LIST`), the number of episodes (`NUM_TEST`), the number of parallel workers (`NUM_META_AGENT`) and GIF saving (`SAVE_GIFS`). With `START_MODE = 'spawn'` (default), robots start on distinct grid nodes inside the map's spawn region. Their positions and headings are drawn from an RNG seeded by `(START_SEED, episode index)`, so every run of episode *k* starts identically. Each robot then scans 360° in place before exploring. `START_MODE = 'random'` restores the original MARVEL start used in training. A robot stops exploring and heads back to its start when `(1 + RETURN_SAFETY_MARGIN) × distance_to_base ≥ remaining_budget` (default margin 0.1). `LOOP_BREAK = True` (default) keeps a robot from shuttling back and forth between two nodes. `TEAMMATE_YIELD = True` (off by default) makes a robot avoid the node of a teammate it currently sees in its FoV.
3. Adjust the test configurations (number of agents, FoV, sensor range) in `run_test()` of `test_driver.py`. The paper evaluates teams of 2, 4 and 8 robots with travel budgets of 720, 800 and 1024 m, i.e. `TEST_BUDGET_TIMESTEPS_LIST` entries 90, 100 and 128 (1 timestep = 8 m).
4. Run:

```bash
python test_driver.py
```

Summary metrics are appended to `record_10agents.txt`. The `Paper ...` lines are the metrics reported in the paper (`utils/metrics.py`):

| Metric | Definition |
|---|---|
| Success rate | merged map reaches 99% coverage and no robot exceeds the budget |
| Explored rate | final merged-map coverage |
| Travel distance | mean over robots of each robot's travel distance (m) |
| Distance to 0.90 / 0.99 merged | mean robot travel distance when the merged map first reaches 90% / 99% |
| Overlap until 0.90 / 0.99 | of the area the robots' FoVs swept on the ground-truth map until the merged map first reached 90% / 99%, the share swept by two or more robots (whole episode if never reached) |
| Overlap (episode) / (step) | the same over the whole episode / per step, averaged over steps |
| Budget violation, not returned | some robot exceeded the budget / ended farther than one node from its start |

The other `|#...` lines are the metrics of the original MARVEL evaluation code. Per-episode and per-step data are written to `record_*.csv` / `record_*.npy`, together with an explored-rate-vs-budget plot.

## Training

Set the parameters in `parameter.py` and run:

```bash
python driver.py
```

Checkpoints are saved to `model/<FOLDER_NAME>/`, TensorBoard logs to `train/<FOLDER_NAME>/` and episode videos to `gifs/<FOLDER_NAME>/`. Set `USE_WANDB = True` to also log to Weights & Biases. Training uses the maps in `maps_medium/`.

Key options in `parameter.py`:

| Parameter | Description |
|---|---|
| `N_AGENTS` | Number of robots during training |
| `FOV`, `SENSOR_RANGE` | Sensor field of view (deg) and range (m) |
| `BUDGET_START_TIMESTEPS`, `BUDGET_END_TIMESTEPS` | Travel budget at the start and end of the budget curriculum (1 timestep = `BUDGET_TIMESTEP_METERS` m) |
| `TRAIN_ALGO` | Critic type: `0` SAC, `1` MAAC, `2` ground-truth critic, `3` MAAC + ground-truth critic, `4` merged-belief critic (default) |
| `USE_COMMUNICATION` | `False` (default): agents observe teammates only through FoV detection |
| `NUM_META_AGENT` | Number of parallel Ray workers collecting episodes |
| `USE_GPU`, `USE_GPU_GLOBAL` | GPU usage for the workers and for the training process |

## Repository structure

```
├── driver.py              # training entry point (SAC-style learner + Ray workers)
├── parameter.py           # training parameters
├── test_driver.py         # evaluation entry point
├── test_parameter.py      # evaluation parameters
├── dec_marvel.yml         # conda environment
├── maps_medium/           # training maps
├── maps_test/             # test maps
└── utils/
    ├── agent.py                       # per-robot belief, graph and observation
    ├── env.py                         # simulation environment
    ├── model.py                       # policy / critic networks, trajectory encoder
    ├── multi_agent_worker.py          # training episode worker
    ├── test_worker.py                 # evaluation episode worker
    ├── runner.py                      # Ray actor wrapper
    ├── merged_critic_manager.py       # merged-belief critic observations
    ├── ground_truth_node_manager.py   # ground-truth critic observations
    ├── node_manager.py, quads.py      # graph construction
    ├── sensor.py, motion_model.py     # FoV sensor and heading model
    ├── runtime_config.py              # selects parameter.py / test_parameter.py
    └── utils.py
```

## Citation

If you find our work useful, please consider citing our paper:

```bibtex
@article{cho2026dec,
  title={Dec-MARVEL: Decentralized Multi-Agent Exploration without Communication under Budget Constraints},
  author={Cho, Janghyun and Chiun, Jimmy and Sartoretti, Guillaume and Nam, Changjoo},
  journal={arXiv preprint arXiv:2607.09060},
  year={2026}
}
```

This work builds on MARVEL:

```bibtex
@article{chiun2025marvel,
  title={MARVEL: Multi-Agent Reinforcement Learning for constrained field-of-View multi-robot Exploration in Large-scale environments},
  author={Chiun, Jimmy and Zhang, Shizhe and Wang, Yizhuo and Cao, Yuhong and Sartoretti, Guillaume},
  journal={arXiv preprint arXiv:2502.20217},
  year={2025}
}
```

Authors:
[Janghyun Cho](https://cho-jang-hyun.github.io/),
[Jimmy Chiun](https://jimmychiun.me/),
[Guillaume Sartoretti](https://marmotlab.org/bio.html),
[Changjoo Nam](https://sites.google.com/site/changjoonam/)
