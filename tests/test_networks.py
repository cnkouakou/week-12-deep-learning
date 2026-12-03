"""Tests for Week 12 helpers in networks.py. CPU-only and fast."""

import math

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from networks import count_parameters, make_mlp, train_one_epoch


def make_toy_loader(n=64, input_dim=4, num_classes=2, batch_size=16, seed=42):
    """A tiny separable toy dataset: class is decided by the sum of features."""
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, input_dim, generator=g)
    y = (X.sum(dim=1) > 0).long()
    dataset = TensorDataset(X, y)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def test_make_mlp_output_shape():
    model = make_mlp(input_dim=20, hidden_dim=16, num_classes=3)
    x = torch.randn(5, 20)
    out = model(x)
    assert out.shape == (5, 3)


def test_count_parameters_matches_hand_computed():
    # Layer 1: Linear(10, 8) -> 10*8 weights + 8 biases = 88
    # Layer 2: Linear(8, 4)  -> 8*4 weights + 4 biases  = 36
    # Total = 124
    model = make_mlp(input_dim=10, hidden_dim=8, num_classes=4)
    assert count_parameters(model) == 124


def test_train_one_epoch_returns_finite_float():
    torch.manual_seed(42)
    model = make_mlp(input_dim=4, hidden_dim=8, num_classes=2)
    loader = make_toy_loader()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss = train_one_epoch(model, loader, optimizer, nn.CrossEntropyLoss())
    assert isinstance(loss, float)
    assert math.isfinite(loss)
    assert loss > 0


def test_training_reduces_loss_on_toy_data():
    torch.manual_seed(42)
    model = make_mlp(input_dim=4, hidden_dim=16, num_classes=2)
    loader = make_toy_loader()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss_fn = nn.CrossEntropyLoss()
    first = train_one_epoch(model, loader, optimizer, loss_fn)
    last = first
    for _ in range(9):
        last = train_one_epoch(model, loader, optimizer, loss_fn)
    assert last < first
