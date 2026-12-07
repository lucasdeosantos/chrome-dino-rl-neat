# Chrome Dino: Training and Evaluating Agents with RL and NEAT

An adaptation of the Chrome dinosaur game for training and evaluating agents with PPO, DQN and NEAT. The game mechanics reproduce the original JavaScript code, including the variable jump, fast drop, obstacle generation and collision detection.

## Installation

```bash
git clone https://github.com/lucasdeosantos/chrome-dino-rl-neat.git
cd chrome-dino-rl-neat

python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Playing

```bash
python play.py
python play.py --scenario 2
python play.py --versus models/neat/s3/best.pkl --scenario 3
```

| Option | Description |
|---|---|
| `--scenario [1, 2, 3, 4]` | Scenario (default: 4) |
| `--versus FILE`, `--vs FILE` | Play against an agent |

### Scenarios

| Scenario | Obstacles | Speed |
|---|---|---|
| 1 | Cacti only | 360 px/s |
| 2 | Pterodactyls only | 360 px/s |
| 3 | Cacti and pterodactyls | 360 px/s |
| 4 | Cacti and pterodactyls (from 510 px/s) | Increases from 360 to 780 px/s |

Scenario 4 corresponds to the original game. In scenarios 2 and 3, pterodactyls appear from the start of the game.

Cacti can be small or large and appear in groups of 1 to 3 (groups of large cacti only from 420 px/s). Pterodactyls appear at three heights (y = 100, 75 or 50), all with the same probability.

### Controls

| Key | Effect |
|---|---|
| Up / Space | Jump (releasing early shortens the jump) |
| Down | Duck on the ground or speed up the fall in the air |
| Enter / Space | Start / Restart |
| Esc | Quit |

## Training environment

The environment follows the Gymnasium interface and advances in fixed steps of 1/60 s. Each action indicates the key held during the step:

| Value | Action |
|---|---|
| 0 | Run (no key) |
| 1 | Jump (jump key held) |
| 2 | Duck (down arrow held) |

Changing the action is equivalent to releasing one key and pressing another. Releasing the jump after the minimum height therefore shortens the jump, and ducking in the air triggers the fast drop. Keeping the same action is equivalent to holding the key: holding jump makes the dinosaur jump again on landing, and holding duck keeps it ducked when it touches the ground.

### Observation structure

The observation is a vector of **22 numbers**, made up of the dinosaur's state, the game speed, the next two obstacles and the jump state.

| Index | Information / Scale |
|---|---|
| 0 | Dinosaur height above the ground / 150 |
| 1 | Vertical velocity / 1000 |
| 2 | On the ground? (0 or 1) |
| 3 | Ducking? (0 or 1) |
| 4 | Game speed / 780 |
| 5–11 | First obstacle |
| 12–18 | Second obstacle |
| 19 | Previous action / 2 |
| 20 | Reached the minimum jump height? (0 or 1) |
| 21 | In fast drop? (0 or 1) |

The vertical velocity is negative while the dinosaur is rising. Indices 19 to 21 are needed because, with the variable jump, the effect of an action depends on the previous action.

### Obstacle information

Each obstacle occupies a block with the following structure:

| Position in block | Information / Scale |
|---|---|
| 0 | Exists? (0 or 1) |
| 1 | Horizontal distance from the dinosaur / 600 |
| 2 | Vertical coordinate of the top / 150 |
| 3 | Width / 100 |
| 4 | Height / 150 |
| 5 | Relative speed / 780 |
| 6 | Is a pterodactyl? (0 or 1) |

## Training and Evaluation

Training and evaluation use different maps, defined by random seeds:

| Stage | Seeds | What it does |
|---|---|---|
| Training | 101 onwards | PPO/DQN switch maps every game, NEAT uses one map per generation |
| Evaluation | 1–100 | Final evaluation, without learning or exploration |

Each game ends on a collision or when the step limit is reached.

### Choosing the best model

The best model (`best.zip`/`best.pkl`) is the one with the highest score during training. If more than one model reaches the maximum score, the most recent one becomes the best.

For PPO and DQN, `last.zip` stores the network at the end of training. For NEAT, `last.pkl` stores the best individual of the last generation.

## Training (`train.py`)

```bash
python train.py --agent ppo  --scenario 1 --output models/ppo-new-model
python train.py --agent dqn  --scenario 1 --output models/dqn-new-model
python train.py --agent neat --scenario 1 --output models/neat-new-model
```

| Option | Description |
|---|---|
| `--agent [ppo, dqn, neat]` | Model algorithm |
| `--scenario [1, 2, 3, 4]` | Scenario |
| `--output FOLDER` | Model output folder |
| `--seed N` | Algorithm random seed (default: 42) |
| `--timesteps N` | PPO/DQN steps (default: 10 million) |
| `--reward [r1..r9]` | PPO/DQN reward function (default: r1) |
| `--generations N` | NEAT generations (default: 100) |
| `--population N` | NEAT population size (default: 150) |
| `--max-steps N` | Step limit per game (default: 36 thousand steps = 10 simulated minutes) |
| `--stop-at-max-steps` | Stops training when a model reaches the limit set by --max-steps. For NEAT, the current generation is completed before stopping |
| `--resume FOLDER` | Resumes an interrupted training run with the same parameters |
| `--pretrained FOLDER` | New training run starting from a model of the same algorithm, requires a new output folder |
| `--render [normal\|2x\|4x\|8x]` | Graphical display of training (default speed: 2x) |

RL hyperparameters are in `src/training/config.py`, and the NEAT configuration is in `neat_config.txt`.

### Reward Functions

The reward functions are defined in `src/training/rewards.py`. NEAT uses the game score as *fitness* and is not affected by `--reward`.

All functions give +0.1 for each step survived. From `r2` onwards, a collision is worth −5, and each function adds different terms:

| Function | Additional terms |
|---|---|
| `r1` | Only +0.1 per step, no collision penalty |
| `r2` | Collision: −5 |
| `r3` | `r2` + obstacle passed: +1 |
| `r4` | `r3` + each step jumping or ducking: −0.01 |
| `r5` | `r2` + each step jumping or ducking: −0.01 |
| `r6` | `r2` + each step jumping: −0.01 |
| `r7` | `r2` + pterodactyl avoided by ducking: +1 |
| `r8` | `r7` + unnecessary jump: −0.05 |
| `r9` | `r7` + obstacle avoided by jumping: +0.5 |

### Resuming and pretraining

```bash
python train.py --resume models/dqn/s2/seed42
python train.py --agent dqn --pretrained models/dqn/s2/seed42/best.zip --scenario 4 --timesteps 1000000 --output models/dqn/s4/from-s2
```

- **Resuming** (`--resume`): continues an interrupted training run from its checkpoint.
- **Pretraining** (`--pretrained`): uses a previously trained model as the starting point for training in another scenario.

## Evaluation (`evaluate.py`)

```bash
python evaluate.py --agent ppo  --model models/ppo-new-model/best.zip --scenario 1
python evaluate.py --agent neat --model models/neat-new-model/best.pkl --scenario 1 --render 4x
```

| Option | Description |
|---|---|
| `--agent [ppo, dqn, neat]` | Model algorithm |
| `--scenario [1, 2, 3, 4]` | Scenario |
| `--model FILE` | Model (`best.zip`/`best.pkl` or `last.zip`/`last.pkl`) |
| `--max-steps` | Step limit per game (default: 36 thousand steps = 10 simulated minutes) |
| `--render [normal\|2x\|4x\|8x]` | Graphical display of the evaluation (default speed: 2x) |

## Experiments

```bash
python scripts/run_experiments.py
python scripts/run_rewards.py
```

- `run_experiments.py`: trains and evaluates NEAT, DQN and PPO in the four scenarios with the default settings.
- `run_rewards.py`: trains and evaluates DQN and PPO in the four scenarios with each reward function defined in `src/training/rewards.py` and the default settings.

## Results and generated files

In each model folder:

| File | Contents |
|---|---|
| `best.zip` / `best.pkl` | Best model from training |
| `last.zip` / `last.pkl` | Final PPO/DQN model or best individual of NEAT's last generation |
| `training_episodes.json` | Training games |
| `best_training.json` | Best training score |
| `training_result.json` | Training result |
| `run.json` | Configuration, seeds and versions |
| `effective_neat_config.txt` | NEAT configuration actually used |
| `checkpoint/` | Snapshots used by `--resume` |
| `replay_buffer.pkl` | RL checkpoints |
| `neat-checkpoint-*` | NEAT checkpoints |
| `evaluation/<model>/` | Evaluation of a model file (e.g. `evaluation/best/` for `best.pkl`): `evaluation_result.json` (summary) and `evaluation_episodes.json` (each map) |

### Logs

Results and execution logs from training and evaluation are stored in `results/logs/`. While running, the terminal only shows the path of the corresponding log file. To follow the logs in real time, use:

```bash
tail -f results/logs/<file>.log
```