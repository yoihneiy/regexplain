"""The DeepBind/Basset-style CNN specified in handout Section 2.

    one-hot (4 x 101)
      -> Conv1d(4 -> 64, kernel 15) -> ReLU -> MaxPool
      -> Conv1d(64 -> 64, kernel 7) -> ReLU -> GlobalMaxPool
      -> Linear(64 -> 32) -> ReLU -> Linear(32 -> 1) -> sigmoid

NOTE ON THE SIGMOID: forward() returns raw logits, not probabilities. Training
uses BCEWithLogitsLoss, which applies the sigmoid internally in a numerically
stable way. Anything that needs a probability (evaluation, Captum, the DiCE
wrapper in handout Section 6) applies torch.sigmoid itself. Keep it this way:
the Section 6 FlatWrapper assumes self.cnn returns logits.
"""
import torch
import torch.nn as nn


class DeepBindCNN(nn.Module):
    def __init__(self, n_filters=64, kernel1=15, kernel2=7, pool=4, hidden=32):
        super().__init__()
        # Layer 1 filters are 15 bp wide: deliberately wider than the 7 bp
        # GATA1 motif, so a filter can learn the motif plus flanking context.
        # These are the filters you visualise as sequence logos for E1.
        self.conv1 = nn.Conv1d(4, n_filters, kernel_size=kernel1)
        self.pool1 = nn.MaxPool1d(pool)
        self.conv2 = nn.Conv1d(n_filters, n_filters, kernel_size=kernel2)
        self.fc1 = nn.Linear(n_filters, hidden)
        self.fc2 = nn.Linear(hidden, 1)

        # THREE SEPARATE ReLU MODULES, not one reused three times. ReLU is
        # stateless so this is mathematically identical, but Captum's DeepLift
        # attaches forward/backward hooks to each non-linearity to apply the
        # Rescale rule. A module used at three different depths receives three
        # sets of hook calls it cannot tell apart, and the attributions come
        # out silently wrong. Carries no parameters, so existing checkpoints
        # still load unchanged.
        self.relu1 = nn.ReLU()
        self.relu2 = nn.ReLU()
        self.relu3 = nn.ReLU()

    def forward(self, x):
        # x: (batch, 4, length)
        x = self.relu1(self.conv1(x))
        x = self.pool1(x)
        x = self.relu2(self.conv2(x))

        # Global max pool over position: "was this pattern present anywhere?"
        # This is what makes the model position-invariant, which matters
        # because the simulation embeds motifs at random positions.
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
