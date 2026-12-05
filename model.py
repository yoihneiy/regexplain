"""The CNN from handout Section 2 (DeepBind / Basset style).

    one-hot (4 x 101)
      -> Conv1d(4 -> 64, kernel 15) -> ReLU -> MaxPool
      -> Conv1d(64 -> 64, kernel 7) -> ReLU -> GlobalMaxPool
      -> Linear(64 -> 32) -> ReLU -> Linear(32 -> 1) -> sigmoid

forward() returns logits, not probabilities. Training uses BCEWithLogitsLoss,
which applies the sigmoid itself. Anything else calls torch.sigmoid. The
Section 6 DiCE wrapper assumes this.
"""
import torch
import torch.nn as nn


class DeepBindCNN(nn.Module):
    def __init__(self, n_filters=64, kernel1=15, kernel2=7, pool=4, hidden=32):
        super().__init__()
        # 15 bp filters are wider than the 7 bp motif on purpose, so a filter
        # can learn the motif plus some flanking context. These are the
        # filters you draw as logos for E1.
        self.conv1 = nn.Conv1d(4, n_filters, kernel_size=kernel1)
        self.pool1 = nn.MaxPool1d(pool)
        self.conv2 = nn.Conv1d(n_filters, n_filters, kernel_size=kernel2)
        self.fc1 = nn.Linear(n_filters, hidden)
        self.fc2 = nn.Linear(hidden, 1)

        # Three separate ReLU modules, not one reused three times.
        # Captum hooks each non-linear layer to compute DeepLIFT. A module
        # used at three depths gets three sets of hooks it cannot tell apart,
        # and the attributions come out wrong with no error.
        #
        # Looks redundant, and is required. F.relu(x) would be tidier but
        # Captum cannot see functional calls, so DeepLIFT would return
        # nothing. ReLU has no parameters, so checkpoints still load.
        self.relu1 = nn.ReLU()
        self.relu2 = nn.ReLU()
        self.relu3 = nn.ReLU()

    def forward(self, x):
        # x: (batch, 4, length)
        x = self.relu1(self.conv1(x))
        x = self.pool1(x)
        x = self.relu2(self.conv2(x))

        # Global max pool over position: "is this pattern anywhere?"
        # Makes the model ignore where the motif sits, which it must, because
        # the simulation puts motifs at random positions. It also throws away
        # how many copies there are, which is why ISM saturates in E2.
        x = x.max(dim=2).values

        x = self.relu3(self.fc1(x))
        return self.fc2(x)          # logits, shape (batch, 1)


def count_parameters(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


if __name__ == "__main__":
    net = DeepBindCNN()
    dummy = torch.zeros(8, 4, 101)
    print(net)
    print(f"\noutput shape {tuple(net(dummy).shape)}")
    print(f"parameters   {count_parameters(net):,}")
