"""Week 12: Deep Learning and Modern AI — starter helpers.

Fill in each function body so the tests in tests/test_networks.py pass.
Do not change the function names or signatures.
"""

import torch
from torch import nn


def make_mlp(input_dim, hidden_dim, num_classes):
    """Build a small multi-layer perceptron.

    Architecture: Linear(input_dim, hidden_dim) -> ReLU ->
    Linear(hidden_dim, num_classes).

    Returns:
        A torch.nn.Module mapping (batch, input_dim) to (batch, num_classes).
    """
    raise NotImplementedError("TODO: build the MLP (nn.Sequential is fine)")


def train_one_epoch(model, dataloader, optimizer, loss_fn):
    """Train the model for one pass over the dataloader.

    For each batch: zero the gradients, run the forward pass, compute the
    loss, backpropagate, and step the optimizer.

    Returns:
        The average loss over all batches (a float).
    """
    raise NotImplementedError("TODO: implement the training loop")


def count_parameters(model):
    """Return the total number of parameters in the model (an int)."""
    raise NotImplementedError("TODO: sum numel() over model.parameters()")
