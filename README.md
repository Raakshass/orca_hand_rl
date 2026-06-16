# ORCA Hand RL - Cube Reorientation

This repository contains scripts and environment wrappers for training a Reinforcement Learning policy (PPO) to perform in-hand cube reorientation using the ORCA robotic hand.

## Contents

- `production_reward.py`: A production-grade reward wrapper for the `OrcaHandRightCubeOrientation` environment. It replaces the baseline reward function with a shaped reward including an exponential alignment kernel, position tracking, and action rate regularisation. It also introduces a "Stable Grasp Constraint" (15-step hold requirement with low velocity) to prevent "flick-and-pray" reward hacking exploits.
- `task3_train_20M.py`: The main training script configured to run PPO for 20,000,000 timesteps using the production reward wrapper.
- `colab_training.ipynb`: A Google Colab notebook configured to install the `orca_sim` environment from source, launch TensorBoard, and execute the 20M step training loop on cloud GPUs.
- `render_policy.py`: A MuJoCo viewer script configured with a 150ms step delay to visually inspect the trained policies and confirm stable grasping behaviour.
- `plot_comparison.py`: A utility script to parse training logs and plot learning curves comparing different reward formulations.

## Setup and Usage

1. Clone the `orca_sim` environment:
   ```bash
   git clone https://github.com/orcahand/orca_sim.git
   cd orca_sim
   pip install -e .
   ```
2. Install dependencies:
   ```bash
   pip install stable-baselines3[extra] mujoco gymnasium tensorboard
   ```
3. Run the training:
   ```bash
   python task3_train_20M.py
   ```
4. Visualize the trained policy:
   ```bash
   mjpython render_policy.py path/to/model.zip
   ```

## Key Findings

During initial testing, the agent discovered a "flick-and-pray" exploit where it would toss the cube into the air to trigger the success condition mid-flight, maximizing its terminal bonus without learning to grasp. The current `production_reward.py` fixes this by enforcing a kinematic stability check (low linear/angular velocity) and a 15-step continuous hold duration before granting the success bonus.
