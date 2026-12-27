"""The neural fraud models: a small feed-forward network and a graph neural network."""
import copy

import torch
from sklearn.metrics import average_precision_score
from torch import nn


class MLP(nn.Module):
    """Two hidden layers. Outputs a logit: the sigmoid is applied in the loss and in predict()."""

    def __init__(self, n_in, h1=32, h2=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class GraphSAGE(nn.Module):
    """Scores a payment from its own features plus those of linked payments.

    neighbours[i] lists up to K EARLIER payments, by OTHER accounts, that used the same
    device or card as payment i. Empty slots hold -1. Because links only point backwards in
    time, a payment never sees the future, and training payments never see test payments.

    Each layer computes: new = ReLU(W_self * own + W_near * sum of neighbours / K).
    Two layers let information travel two links. Dividing by the fixed K, not by the number of
    neighbours, keeps the count visible: one linked account and six should not look alike.
    """

    def __init__(self, features, neighbours, h1=32, h2=16):
        super().__init__()
        n, d = features.shape
        # A constant 1 lets the network count neighbours. The extra all-zero row is what -1 points to.
        x = torch.cat([torch.as_tensor(features), torch.ones(n, 1)], 1)
        self.register_buffer("x", torch.cat([x, torch.zeros(1, d + 1)]), persistent=False)
        near = torch.as_tensor(neighbours)
        self.register_buffer("near", torch.cat([near, torch.full((1, near.shape[1]), -1)]), persistent=False)
        self.self1, self.near1 = nn.Linear(d + 1, h1), nn.Linear(d + 1, h1, bias=False)
        self.self2, self.near2 = nn.Linear(h1, h2), nn.Linear(h1, h2, bias=False)
        self.out = nn.Linear(h2, 1)

    def layer1(self, nodes):
        h = torch.relu(self.self1(self.x[nodes]) + self.near1(self.x[self.near[nodes]].mean(-2)))
        return h * (nodes >= 0).unsqueeze(-1)       # empty slots stay zero

    def forward(self, nodes):
        h = torch.relu(self.self2(self.layer1(nodes)) + self.near2(self.layer1(self.near[nodes]).mean(-2)))
        return self.out(h).squeeze(-1)


def train(model, x, y, x_val, y_val, seed, epochs=40, batch=512, lr=3e-3, patience=8):
    """Train with Adam, and keep the weights from the epoch with the best validation PR-AUC.

    For GraphSAGE, x holds payment positions instead of features.
    """
    torch.manual_seed(seed)
    for layer in model.modules():
        if isinstance(layer, nn.Linear):
            layer.reset_parameters()                # so that the seed decides the starting weights
    x, y, x_val = torch.tensor(x), torch.tensor(y, dtype=torch.float32), torch.tensor(x_val)
    # Fraud is rare, so each fraud example counts for as much as many honest ones.
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(y == 0).sum() / (y == 1).sum())
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state, waited = -1, None, 0
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(x)).split(batch):
            opt.zero_grad()
            loss_fn(model(x[idx]), y[idx]).backward()
            opt.step()
        score = average_precision_score(y_val, predict(model, x_val))
        if score > best:
            best, best_state, waited = score, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited >= patience:
                break
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.sigmoid(model(torch.as_tensor(x))).numpy()
