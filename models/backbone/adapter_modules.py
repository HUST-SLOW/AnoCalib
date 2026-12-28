"""Project and refine features in the image adapter."""

import torch
from torch import nn

torch.manual_seed(8)
torch.cuda.manual_seed_all(8)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

class SimpleAdapter(nn.Module):
    """Map visual tokens through a bottleneck and back to the backbone width."""

    def __init__(self, c_in, c_out=1024, bottleneck_dim=768):
        """Build the bottleneck and residual projection layers."""
        super(SimpleAdapter, self).__init__()
        self.fc1 = nn.Sequential(
            nn.Linear(c_in, bottleneck_dim, bias=False),
            nn.LeakyReLU(),
        )
        self.fc2 = nn.Sequential(
            nn.Linear(bottleneck_dim, c_out, bias=False),
            nn.LeakyReLU()
        )

    def forward(self, x):
        """Return bottleneck features and the projected residual update."""
        x1 = self.fc1(x)
        adapt_out = self.fc2(x1)
        return x1, adapt_out

class SimpleProj(nn.Module):
    """Project visual features into the text embedding space."""

    def __init__(self, c_in, c_out=768, relu=True):
        """Create a linear projection with an optional leaky ReLU."""
        super(SimpleProj, self).__init__()
        if relu:
            self.fc = nn.Sequential(nn.Linear(c_in, c_out, bias=False), nn.LeakyReLU())
        else:
            self.fc = nn.Linear(c_in, c_out, bias=False)

    def forward(self, x):
        """Project the input tokens to the requested feature width."""
        x = self.fc(x)
        return x
