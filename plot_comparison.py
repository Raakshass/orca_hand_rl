"""
Generate comparison plots with proper scaling for both runs.
Top row: side-by-side at each run's own x-scale
Bottom row: zoomed-in to 500k steps (apple-to-apples)
"""
import os
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# --- Load data ---
ea_old = EventAccumulator("/Users/siddhantjain/fourVectorintern/tb_orca/tb_orca/PPO_4")
ea_old.Reload()

prod_dir = "/Users/siddhantjain/fourVectorintern/tb_production"
prod_run = sorted([r for r in os.listdir(prod_dir) if r.startswith("PPO")])[0]
ea_new = EventAccumulator(os.path.join(prod_dir, prod_run))
ea_new.Reload()

def extract(ea, tag):
    events = ea.Scalars(tag)
    return np.array([e.step for e in events]), np.array([e.value for e in events])

def smooth(vals, weight=0.85):
    s = []
    last = vals[0]
    for v in vals:
        last = weight * last + (1 - weight) * v
        s.append(last)
    return np.array(s)

# --- Colors ---
C_OLD = "#ff6b6b"
C_NEW = "#4ecdc4"

plt.style.use("dark_background")
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Reward Hacking Diagnosis: Old vs Production Reward",
             fontsize=16, fontweight="bold", color="white", y=0.98)

metrics = [
    ("rollout/success_rate", "Success Rate"),
    ("rollout/ep_rew_mean", "Episode Reward Mean"),
    ("rollout/ep_len_mean", "Episode Length Mean"),
]

# === TOP ROW: Each run at full scale ===
for col, (tag, title) in enumerate(metrics):
    ax = axes[0][col]

    # Old reward (full 20M)
    steps_o, vals_o = extract(ea_old, tag)
    ax.plot(steps_o, vals_o, color=C_OLD, alpha=0.3, linewidth=0.5)
    ax.plot(steps_o, smooth(vals_o), color=C_OLD, linewidth=2.0, label="Old (20M steps)")

    # Production reward (full 500k)
    steps_n, vals_n = extract(ea_new, tag)
    ax.plot(steps_n, vals_n, color=C_NEW, alpha=0.3, linewidth=0.5)
    ax.plot(steps_n, smooth(vals_n), color=C_NEW, linewidth=2.0, label="Production (500k)")

    ax.set_title(title, fontsize=13, fontweight="bold", pad=8)
    ax.legend(fontsize=9, loc="best", framealpha=0.6)
    ax.grid(True, alpha=0.15)
    ax.set_xlabel("Timesteps")

# Add annotations to success rate
axes[0][0].annotate("1% after 20M steps", xy=(18e6, 0.01), fontsize=10,
                    color=C_OLD, fontweight="bold", ha="right",
                    arrowprops=dict(arrowstyle="->", color=C_OLD, lw=1.5),
                    xytext=(12e6, 0.15))
axes[0][0].annotate("53% at 500k steps", xy=(5e5, 0.53), fontsize=10,
                    color=C_NEW, fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=C_NEW, lw=1.5),
                    xytext=(5e6, 0.45))

# === BOTTOM ROW: Zoomed to first 500k steps (apples-to-apples) ===
for col, (tag, title) in enumerate(metrics):
    ax = axes[1][col]

    # Old reward (first 500k only)
    steps_o, vals_o = extract(ea_old, tag)
    mask = steps_o <= 510000
    if mask.any():
        ax.plot(steps_o[mask], vals_o[mask], color=C_OLD, alpha=0.3, linewidth=0.5)
        ax.plot(steps_o[mask], smooth(vals_o[mask]), color=C_OLD, linewidth=2.5,
                label="Old Reward")

    # Production reward
    steps_n, vals_n = extract(ea_new, tag)
    ax.plot(steps_n, vals_n, color=C_NEW, alpha=0.3, linewidth=0.5)
    ax.plot(steps_n, smooth(vals_n), color=C_NEW, linewidth=2.5, label="Production Reward")

    ax.set_title(f"{title} (first 500k steps)", fontsize=13, fontweight="bold", pad=8)
    ax.legend(fontsize=9, loc="best", framealpha=0.6)
    ax.grid(True, alpha=0.15)
    ax.set_xlabel("Timesteps")
    ax.set_xlim(0, 520000)

plt.tight_layout()
out_path = "/Users/siddhantjain/fourVectorintern/reward_comparison_plot.png"
fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="black")
print(f"Saved to: {out_path}")
