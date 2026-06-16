"""
Render the trained policy SLOWLY in the MuJoCo viewer.
Each step pauses 0.15s so you can clearly see the cube rotating.

Usage:
  source ~/fourVectorintern/orca_env/bin/activate
  mjpython render_policy.py
"""

import sys
import time
sys.path.insert(0, "/Users/siddhantjain/fourVectorintern")

from stable_baselines3 import PPO
from orca_sim import OrcaHandRightCubeOrientation
from production_reward import ProductionRewardWrapper

# Load best available checkpoint
import os
MODEL_PATH = "ppo_orca_production_20M.zip"
if len(sys.argv) > 1:
    MODEL_PATH = sys.argv[1]
elif not os.path.exists(MODEL_PATH):
    # Fallback if they haven't downloaded the 20M one yet
    MODEL_PATH = "/Users/siddhantjain/fourVectorintern/ppo_orca_production_500k.zip"

print(f"Loading model: {MODEL_PATH}")

model = PPO.load(MODEL_PATH)

# Create env WITH rendering
env = ProductionRewardWrapper(
    OrcaHandRightCubeOrientation(render_mode="human")
)

NUM_EPISODES = 5
STEP_DELAY = 0.15  # 150ms per step — slow enough to watch clearly
results = []

print(f"\nRunning {NUM_EPISODES} episodes at {STEP_DELAY}s per step (very slow for visual inspection)")
print("Each episode should take ~3 seconds")
print("Take screenshots with Cmd+Shift+4\n")

for ep in range(NUM_EPISODES):
    obs, info = env.reset()
    total_reward = 0.0

    input(f">>> Press ENTER to start Episode {ep} <<<")
    print(f"  Episode {ep} running... watch the viewer!")

    for step in range(200):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        # Print live progress every 5 steps
        if step % 5 == 0:
            align = info["red_face_up_alignment"]
            angle_deg = info["red_face_up_angle_rad"] * 180 / 3.14159
            print(f"    step {step:3d} | alignment={align:+.3f} | angle_from_goal={angle_deg:.1f}° | reward={reward:.2f}")

        time.sleep(STEP_DELAY)  # SLOW — so you can see it

        if terminated or truncated:
            if info["is_success"]:
                result = "SUCCESS"
            elif info["dropped"]:
                result = "DROPPED"
            else:
                result = "TIMEOUT"

            print(f"  >>> Episode {ep}: {result} at step {step}, total_reward={total_reward:.1f} <<<")
            results.append((result, step, total_reward))
            break

    # Pause after episode so user can see final state
    time.sleep(1.0)

print("\n" + "=" * 50)
print("  SUMMARY")
print("=" * 50)
successes = sum(1 for r, _, _ in results if r == "SUCCESS")
drops = sum(1 for r, _, _ in results if r == "DROPPED")
timeouts = sum(1 for r, _, _ in results if r == "TIMEOUT")
avg_steps = sum(s for _, s, _ in results) / len(results) if results else 0
print(f"  Success: {successes}/{NUM_EPISODES} ({100*successes/NUM_EPISODES:.0f}%)")
print(f"  Drops:   {drops}/{NUM_EPISODES}")
print(f"  Timeout: {timeouts}/{NUM_EPISODES}")
print(f"  Avg steps to solve: {avg_steps:.1f}")

env.close()
