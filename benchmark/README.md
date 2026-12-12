# RL testing framework (Task 9)

One command trains DQN, A2C, PPO and SAC side by side on `CarRacing-v3`, tests them on the
same tracks and writes the graphs.

```bash
pip install -r ppo-carracing/requirements.txt
python benchmark/benchmark.py            # results in benchmark/results/
python benchmark/benchmark.py --quick    # smoke test
python benchmark/benchmark.py --steps 500000 --algos ppo sac   # longer, fewer algorithms
```

## On a Nautilus desktop pod

Run the same commands in the pod's terminal, inside a Python 3.11+ environment
(for example `conda create -n rl python=3.11 -y && conda activate rl`), after cloning this repo.
Not yet tried on Nautilus: the committed results were produced on a 2-core cloud machine.

The networks are small and run on CPU. Each algorithm uses one core, so use at least
4 cores to avoid them slowing each other down. At 500,000 steps the DQN and SAC replay
buffers need about 28 GB of memory each.

## Outputs

`summary.csv`, `rewards.png`, `losses.png`, `scores.png`, `policies.png`, and per-run CSV logs.
