import sys

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

run_dir = sys.argv[1]
tag = sys.argv[2] if len(sys.argv) > 2 else "rollout/ep_rew_mean"

events = EventAccumulator(run_dir, size_guidance={"scalars": 0})
events.Reload()
data = events.Scalars(tag)

plt.plot([e.step for e in data], [e.value for e in data])
plt.xlabel("Environment steps")
plt.ylabel(tag)
plt.title("Reward over training")
plt.grid(True)
plt.savefig("reward.png", dpi=200, bbox_inches="tight")
