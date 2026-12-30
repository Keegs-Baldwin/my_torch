# MY_TORCH

> A project from my third year at Epitech.

A custom C++17 neural network engine and chessboard state analyzer trained via supervised learning to classify Forsyth–Edwards Notation (FEN) chess positions into:

- **Basic (2 classes)**: `Nothing`, `Check`
- **Medium (3 classes)**: `Nothing`, `Check`, `Checkmate`
- **Full + Color (5 classes)**: `Nothing`, `Check White`, `Check Black`, `Checkmate White`, `Checkmate Black`

---

## Build

Compile all binaries (`my_torch_analyzer`, `my_torch_generator`, `my_torch_benchmark`, `my_torch_tuner`) using the `Makefile`:

```bash
make        # Build all executables
make re     # Rebuild from scratch
make clean  # Remove object files (.o)
make fclean # Remove object files and executables
```

---

## Quick Start Workflow

### 1. Build Training & Test Datasets

Sample balanced training and testing sets from `data/` (`nothing/`, `check/`, `checkmate/`):

```bash
# Default: 2000 train samples/class (6000 total) and 500 test samples/class (1500 total)
./scripts/make_datasets.sh

# Custom sizes: <train_per_class> <test_per_class>
./scripts/make_datasets.sh 5000 1000
```

### 2. Generate a New Neural Network (`my_torch_generator`)

Define your network hyperparameters in a `.conf` file (e.g., `configs/basic_network.conf`):

```text
layers 769 128 128 5
hidden ReLU
output Softmax
loss CategoricalCrossEntropy
lr 0.05
epochs 50
batch_size 32
decay 0.95      # optional: lr multiplied by this each epoch (default 1.0 = off)
momentum 0.9    # optional: momentum factor (default 0 = off, 0.9 is a common value)
```

Optional optimizer settings:

| Key | Default | Meaning |
|---|---|---|
| `optimizer` | `SGD` | `SGD` or `Adam` |
| `momentum` / `beta1` | SGD: `0`, Adam: `0.9` | SGD: momentum factor. Adam: decay of the running gradient average |
| `beta2` | `0.999` | Adam only: decay of the running squared-gradient average |
| `epsilon` | `1e-8` | Adam only: small number to avoid dividing by zero |
| `weight_decay` | `0` | Decoupled L2 weight decay (AdamW); `0` = off |

Adam usually wants a much smaller `lr` than SGD; `0.001` is a good starting point.

Optional early stopping & regularization (prevents overfitting):

```text
patience 3      # stop after 3 epochs with no validation-loss improvement (default 0 = off)
val_split 0.1   # share of the training file held out for validation (default 0.1)
dropout 0.2     # fraction of hidden neurons randomly dropped during training in [0, 1) (default 0 = off)
```

When `patience` is set, `epochs` becomes the maximum and `val_split` of the training file
(10% by default) is held out as a validation set. After each epoch the loss on that validation set is measured. When it stops going down (the network is
memorizing the training set instead of generalizing), training stops and the weights
from the best epoch are restored before saving. The benchmark takes the validation set
from the train file, so the test set stays unseen. It also logs a `val_loss` column.

Generate one or more random initialized `.nn` network files:

```bash
./my_torch_generator configs/basic_network.conf 1
# Produces: models/basic_network_1.nn

./my_torch_generator --out . configs/basic_network.conf 3
# --out DIR picks another folder (here the current directory, as in the subject)
```

Experiment models live in `models/` (git-ignored). The only `.nn` file kept in the repo root is
`my_torch_network.nn`, the pre-trained network the autograder evaluates.

---

## Supported Activations & Loss Functions

**Activation Functions**

- ReLU / relu
- Sigmoid / sigmoid
- Tanh / tanh
- Linear / linear
- Softmax / softmax

**Loss Functions**

- CategoricalCrossEntropy / CCE
- BinaryCrossEntropy / BCE
- MeanSquaredError / MSE

---

### 3. Train & Predict (`my_torch_analyzer`)

**Training mode (`--train`)**:

```bash
# Train in-place (overwrites my_torch_network.nn)
./my_torch_analyzer --train my_torch_network.nn tests/train.txt

# Train and save to a specific file (--save)
./my_torch_analyzer --train --save my_torch_network.nn models/basic_network_1.nn tests/train.txt
```

**Prediction mode (`--predict`)**:

```bash
# Outputs one predicted label per chessboard line to stdout
./my_torch_analyzer --predict my_torch_network.nn tests/test.txt
```

### 4. Benchmark & Log Learning Curves (`my_torch_benchmark`)

Evaluate an existing `.nn` model, archive a snapshot in `benchmarks/models/`, and update [benchmarks/RESULTS.md](benchmarks/RESULTS.md) + `benchmarks/results.csv`:

```bash
./my_torch_benchmark my_torch_network.nn v5_my_model "Notes about this model"
```

Train a model **and** record per-epoch loss/accuracy curves to `benchmarks/logs/<version>.csv`:

```bash
./my_torch_benchmark --train tests/train.txt --save my_torch_network.nn models/basic_network_1.nn v6_experiment "Testing new hyperparameters"
```

**One-command experiments.** Generate, train and benchmark a config in one go (the version name is
the config's filename):

```bash
cp configs/experiments/v11_big_data.conf configs/experiments/v12_bigger_net.conf   # change one thing
./scripts/experiment.sh configs/experiments/v12_bigger_net.conf "Bigger net: 256-128"
cp models/v12_bigger_net/trained.nn my_torch_network.nn                            # only if it's better
```

**Experiment configs.** Every benchmarked version has its config in `configs/experiments/<version>.conf`,
so any row of `RESULTS.md` can be regenerated and retrained. Each `.nn` file also stores its own
hyperparameters in its header.

**Plot learning curves.** Build the interactive HTML training dashboard from all logs in `benchmarks/logs/` (also run automatically by `./scripts/experiment.sh`):

```bash
./scripts/plot.py
# -> benchmarks/plots/index.html
```

Open `benchmarks/plots/index.html` in a browser to view per-epoch train, test, and validation loss alongside the three accuracy metrics (`Check/Nothing`, `Full`, `Full + Color`), and select a second run under **Compare** to overlay two experiments side by side. When training loss keeps falling while validation loss rises, the network is overfitting.

### 5. Find the Best Hyperparameters (`my_torch_tuner`)

Random search over hidden layers, activation, batch size, learning rate, Adam settings, weight decay and dropout.
The search space is defined in `src/tuner/SearchSpace.hpp`. Everything else comes from the
base config, including `epochs`, `decay` and `patience`:

```bash
./my_torch_tuner configs/tuner_base.conf tests/train.txt
```

1. **Stage 1:** tries 60 random configurations on 100,000 boards, for at most 30 epochs each.
2. **Stage 2:** retrains the best 5 on all the training boards and keeps the lowest validation loss.

The test set is never used, so scoring the winner on it stays honest. Results are written to
`models/tuning/`: `results.csv`, `best.conf` and `best.nn`. Move or delete that folder before
the next run. Then benchmark the winner, and copy it only if it beats your current model:

```bash
./my_torch_benchmark models/tuning/best.nn v14_tuned "Random search winner"
cp models/tuning/best.nn my_torch_network.nn
```

Trials, finalists, stage 1 subset size, threads and the seed are set in `SearchOptions` (`src/tuner/RandomSearch.hpp`).

---

## FEN Input & Output Encoding

- **Inputs (`769` neurons)**:
  - `64 squares × 12 piece types = 768` one-hot inputs (`P, N, B, R, Q, K, p, n, b, r, q, k`).
  - `1` active turn input (`1.0` for White `w`, `0.0` for Black `b`).
- **Outputs (`2`, `3`, or `5` neurons with `Softmax`)**:
  - `2` outputs: `Nothing`, `Check`
  - `3` outputs: `Nothing`, `Check`, `Checkmate`
  - `5` outputs: `Nothing`, `Check White`, `Check Black`, `Checkmate White`, `Checkmate Black`

---

## Project Structure

```text
.
├── Makefile
├── my_torch_network.nn      # Pre-trained network evaluated by the autograder
├── configs/                 # Network configuration files (.conf)
│   └── experiments/         # Exact config of every benchmarked version (v0 ... v14)
├── scripts/                 # Dataset generation, experiment runner & HTML plot generator (plot.py)
├── benchmarks/              # Benchmark tables (RESULTS.md, results.csv), epoch logs & plots/index.html
└── src/
    ├── nn/                  # Neural network core (Layer, Network, Trainer, Optimizer, Parallel, Activation, Loss, Math)
    ├── io/                  # Config parser/writer & MYTORCH 2 model serialization
    ├── chess/               # FEN board & label encoding/decoding
    ├── analyzer/            # my_torch_analyzer CLI entrypoint
    ├── generator/           # my_torch_generator CLI entrypoint
    ├── benchmark/           # my_torch_benchmark CLI entrypoint
    └── tuner/               # my_torch_tuner two-stage parallel random search CLI
```
