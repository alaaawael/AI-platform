# Neural Network from Scratch in PyTorch

A first-principles look at how a neural network learns: the same network's predictions before and after gradient descent, plotted side by side.

<!-- Screenshot: drop the before/after plot here, e.g. ![Before and after training](docs/before-after.png) -->

## What it does

A notebook that builds a tiny feedforward network in PyTorch (`3 -> 3 -> 3 -> 1`), trains it with mean squared error and plain SGD, and shows what training actually changes. Two plots sit next to each other: the network's predictions before any update, and its predictions after 100 epochs. The gap between them is the whole idea of gradient descent made visible.

This is a learning exercise, not a product. Its value is that it isolates one idea: weights move in the direction that lowers the loss.

## What is inside

- A `SimpleNeuralNetwork` class: three linear layers with ReLU activations
- `nn.MSELoss` and `optim.SGD` with a learning rate of 0.01
- 100 training epochs with the loss printed every 10
- Predictions captured before and after training, then plotted with seaborn
- A note on why the targets are random, and what that means for the result

## Tech stack

- Python 3
- PyTorch
- NumPy, Matplotlib, seaborn

## Setup

```bash
git clone https://github.com/alaaawael/AI-platform.git
cd AI-platform

python -m venv venv
# Windows: venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install torch matplotlib seaborn numpy
```

## Usage

Open the notebook and run all cells:

```bash
jupyter notebook simple-neural-network.ipynb
```

The output shows the loss falling every 10 epochs and the two prediction plots side by side. With random targets, the network is not learning a pattern in data, it is learning to match arbitrary numbers, so expect the predictions to move toward the targets rather than to become "correct" in any meaningful sense.

## What I learned

- How a loss function and an optimiser turn into weight updates, step by step.
- Why zeroing gradients matters: without `optimizer.zero_grad()`, gradients accumulate.
- Why random targets are useful for seeing mechanics and useless for measuring quality.
- How much a single hidden layer already changes what the network can fit.

## What is next

- Repeat the same experiment on a real dataset (iris, or a small regression set) so the metric means something.
- Add a train/validation split and plot both losses to show overfitting.
- Swap SGD for Adam and compare convergence.
- Move the training loop into a script with a command line flag for epochs and learning rate.

## Note

The file in this repository is the original assignment notebook. It is kept as-is so the first attempt at this material stays visible alongside the work that came after it.
