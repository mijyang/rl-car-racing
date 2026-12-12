# PPO on CarRacing-v3

Proximal Policy Optimization ([Schulman et al., 2017](https://arxiv.org/abs/1707.06347)),
written from scratch in PyTorch and trained on pixels in Gymnasium's `CarRacing-v3`.

## Results

Best checkpoint, deterministic policy, 100 tracks not used for training or model selection:

| Metric | Score |
|---|---|
| Mean (std) | 734 (173) |
| Median | 815 |
| Min / max | 163 / 897 |
| Average share of track visited | 84% |
| Random actions, mean of 20 tracks | -41 |

The agent learns to drive but does **not** reach the 900 average that counts as solved.

![learning curve](results/learning_curve.png)
![diagnostics](results/diagnostics.png)
![track coverage](results/track_coverage.png)
![a typical test run](results/drive.gif)

## Run it

```bash
pip install -r requirements.txt
python -m pytest tests
python train.py --total-steps 1000000 --out runs/main     # about 80 min on 2 CPU cores
python plot.py runs/main results
python evaluate.py --model model/best.pt --gif results/drive.gif
```

Training can be resumed with `--resume`.

## Files

| File | Contents |
|---|---|
| `ppo.py` | actor-critic network, GAE, clipped-objective update |
| `env.py` | action repeat, grayscale, crop, frame stack |
| `train.py` | parallel environments, rollout collection, logging, checkpoints |
| `evaluate.py` | 100-track test, random baseline, GIF |
| `plot.py` | learning graphs from the CSV logs |
| `runs/main/*.csv` | raw logs of the training run |

## Setup

- **Observation:** 4 stacked 84x84 grayscale frames; each action is repeated 4 times.
- **Action:** steering, plus one throttle value (positive is gas, negative is brake).
- **Network:** 3 convolution layers, a 256-unit layer, policy and value heads.
- **PPO:** 8 environments x 256 steps, 4 epochs, minibatch 256, clip 0.2, gamma 0.99,
  lambda 0.95, value coefficient 0.5, entropy coefficient 0.01, gradient norm 0.5,
  Adam with learning rate 3e-4 decaying linearly to 3e-5.

## Differences from the paper

- Beta policy instead of a Gaussian, because the actions are bounded.
- Rewards are multiplied by 0.1 during training. Reported scores are unscaled.
- Training episodes end after 30 agent steps without reaching a new track tile.
  Evaluation episodes use the standard environment rules.
- Frames the agent never sees are not drawn, for speed. A test checks that
  observations and rewards are unchanged.

## Limitations

One training seed, 1M agent steps, no hyperparameter search.

# Soft Actor-Critic on the same environment

SAC ([Haarnoja et al., 2018](https://arxiv.org/abs/1801.01290), with twin critics and automatic
temperature from [the authors' later paper](https://arxiv.org/abs/1812.05905)), written from scratch in `sac/`.

| 100 test tracks | SAC | PPO |
|---|---|---|
| Training steps | 80k (checkpoint at 60k) | 1M (checkpoint at 860k) |
| Mean score (std) | 610 (148) | 734 (173) |
| Median | 628 | 815 |
| Average share of track visited | 71% | 84% |

![SAC vs PPO](results/sac_learning_curve.png)
![SAC diagnostics](results/sac_diagnostics.png)

```bash
python sac/train_sac.py --steps 250000 --minutes 30
python sac/report.py
```

SAC sees 42x42 frames with random shifts (DrQ), PPO sees 84x84, and the early-stop patience differs
(50 vs 30 steps), so this is not a controlled comparison. One seed each.

