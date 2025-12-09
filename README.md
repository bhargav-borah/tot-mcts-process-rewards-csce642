# Tree of Thoughts MCTS with Process Rewards

This repository contains an implementation of Tree of Thoughts (ToT) reasoning using Monte Carlo Tree Search (MCTS) and process rewards, designed to work with LLMs.

## Quick Start (Recommended)

The simplest way to run the model and explore the code is by using the provided Jupyter Notebooks. These notebooks allow you to interactively run training and inference using the frozen model checkpoints and the policy network. 

*   **`notebooks/training.ipynb`**: Walkthrough for the training loop.
*   **`notebooks/inference.ipynb`**: Walkthrough for running evaluation.

When loading checkpoint path and dataset, make sure you change the file path to adapt your file path.\
e.g. checkpoint_path = "/content/drive/MyDrive/checkpoint-12500"\
and "train_subset = pd.read_parquet('/content/drive/MyDrive/tot-mcts-process-rewards-csce642/data/gsm8k-subset')"

## Structure

- `src/mcts_tot.py`: Contains the core classes `MCTSNode`, `PolicyNetwork`, and `TreeOfThoughtMCTS`.
- `train.py`: Script to train the policy network using MCTS and self-critic rewards.
- `run_inference.py`: Script to run inference on the test set using the trained policy network.
- `checkpoints/`: Directory for model checkpoints.
- `data/`: Directory for datasets.

## Setup

Ensure you have the required dependencies installed. You can create a conda environment using the provided `environment.yml` file:

```bash
conda env create -f environment.yml
conda activate tot-mcts
```

### Model Weights

The experiments rely on a fine-tuned model checkpoint (`checkpoint-12500`). You can download the weights from [here](https://drive.google.com/drive/folders/1wCd_op78xPtssSzfLONeZT3jEMzj8oNe?usp=sharing).

After downloading, place the `checkpoint-12500` folder inside the `checkpoints/` directory. The structure should look like:
`checkpoints/checkpoint-12500/`

The checkpoints for the trained policy network can be found in the `experiments/` directory.

## Usage (Scripts)

### Training

To start training the policy network:

```bash
python train.py
```

This will load the model from `checkpoints/checkpoint-12500` and training data from `data/gsm8k-subset/train.parquet`. It will save the trained policy network and statistics.

### Inference

To run inference:

```bash
python run_inference.py
```

This will load the trained policy network (if available) and run evaluation on `data/gsm8k-subset/test.parquet`. Results will be saved to `inference_results.csv`.
