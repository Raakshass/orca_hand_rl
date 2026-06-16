"""
Extended PPO training with production reward — 20M steps.
Logs to the same tb_production/ directory for side-by-side TensorBoard comparison.
"""

import sys
sys.path.insert(0, "/Users/siddhantjain/fourVectorintern")

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from orca_sim import OrcaHandRightCubeOrientation
from production_reward import ProductionRewardWrapper


class ProgressLogger(BaseCallback):
    """Prints a one-line summary every N steps."""
    def __init__(self, log_freq=100_000, verbose=0):
        super().__init__(verbose)
        self.log_freq = log_freq

    def _on_step(self):
        if self.n_calls % self.log_freq == 0:
            infos = self.locals.get("infos", [])
            for info in infos:
                if "reward_breakdown" in info:
                    bd = info["reward_breakdown"]
                    parts = " | ".join(f"{k}={v:.2f}" for k, v in bd.items())
                    print(f"  [step {self.num_timesteps:>10,d}] {parts}")
                    break
        return True


def make_production_env():
    base_env = OrcaHandRightCubeOrientation(render_mode=None)
    return ProductionRewardWrapper(base_env)


TOTAL_STEPS = 20_000_000

print("=" * 60)
print("  PRODUCTION REWARD — 20M Step Training")
print(f"  Total steps: {TOTAL_STEPS:,}")
print("  TensorBoard: tensorboard --logdir=./tb_production --port=6006")
print("=" * 60)

env = make_vec_env(make_production_env, n_envs=4)

model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    n_steps=2048,
    batch_size=256,
    n_epochs=10,
    learning_rate=3e-4,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,
    device="cpu",
    tensorboard_log="./tb_production/",
)

# Save checkpoints every 1M steps
checkpoint_cb = CheckpointCallback(
    save_freq=250_000,  # per-env, so 250k * 4 envs = 1M total
    save_path="./checkpoints_20M/",
    name_prefix="ppo_production",
)

model.learn(
    total_timesteps=TOTAL_STEPS,
    callback=[ProgressLogger(log_freq=200_000), checkpoint_cb],
    tb_log_name="PPO_production_20M",
)

print("\nTraining complete.")
model.save("ppo_orca_production_20M")
print("Model saved to ppo_orca_production_20M.zip")

env.close()
