# Behavior Cloning for a 6-DOF Robot Arm (LeRobot SO-100)

An imitation-learning policy that looks through two cameras, reads the arm's current joint angles, and predicts the next joint command for a pick-and-place task. It's trained on human teleoperation demos from the [`lerobot/svla_so100_pickplace`](https://huggingface.co/datasets/lerobot/svla_so100_pickplace) dataset.

This is groundwork for the vision-based control phase of my own [6-DOF robotic arm](https://github.com/chumpal1/desktop-robotic-arm) build.

## Inputs → output

| Input | Shape | Notes |
|---|---|---|
| Top camera frame | 96×128×3 | Downsampled from 480×640 AV1 video, every 3rd frame |
| Wrist camera frame | 96×128×3 | Same timestep as the top camera |
| Joint state | 6 | shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll, gripper; standardized with training statistics |
| **Output: action** | 6 | Next target joint positions (linear regression head) |

<img src="images/sample_inputs.png" width="560">

## Model

Two identical CNN branches (3× Conv2D → MaxPool, 32/64/128 filters, global average pooling) encode the camera views. Their features are concatenated with the joint state and passed through a 128-unit dense layer to a 6-value output. Trained with MSE loss, Adam, batch size 32, and early stopping (patience 5).

<img src="images/architecture.png" width="520">

## Evaluation design

The split is by **episode**, not by frame: 40 / 5 / 5 of the 50 demonstrations go to train / validation / test. Neighboring frames from one episode are nearly identical, so a random frame split would leak test data into training and inflate the scores.

## Results

| Split | MSE (standardized) | MAE (standardized) |
|---|---|---|
| Validation (best) | 0.0061 | 0.050 |
| **Test (held-out episodes)** | **0.0077** | **0.058** |

Training and validation MAE track closely, with no meaningful overfitting:

<img src="images/mae_curve.png" width="420">

Sample predictions from a held-out episode, in joint units:

| Point in episode | Joint | Current state | Predicted | Actual |
|---|---|---|---|---|
| 25% | shoulder lift / elbow / gripper | −18.5 / 36.7 / 20.2 | −18.2 / 34.7 / 21.8 | −17.8 / 35.6 / 23.0 |
| 50% | shoulder lift / elbow / gripper | −43.2 / 24.9 / 13.1 | −49.3 / 26.8 / 4.8 | −45.2 / 23.4 / 2.8 |
| 75% | shoulder pan / shoulder lift / wrist roll | 11.0 / −66.2 / 98.8 | 5.4 / −69.3 / 100.0 | 5.0 / −67.0 / 100.5 |

At the 50% point the model predicts the gripper closing (13.1 → 4.8, actual 2.8), so it anticipates the grasp instead of just echoing the current joint state.

## Next steps

- Evaluate closed-loop in simulation rather than single-step error
- Predict action chunks (several future steps), as in ACT and diffusion policies
- Swap the small CNN for a pretrained visual encoder (e.g., ResNet-18)

## Run it

```bash
pip install -r requirements.txt
jupyter notebook so100_behavior_cloning.ipynb
```

The dataset (videos + metadata) downloads from the Hugging Face Hub on first run. A GPU is recommended.

## Tech

Python · TensorFlow / Keras (functional API, multi-input) · Hugging Face `datasets` / `huggingface_hub` · PyAV · NumPy
