import torch
import torch.nn as nn
import torch.nn.functional as F


# UTD-MHAD skeleton joint connections
BONES = [
    (0, 1), (1, 2), (2, 3),
    (1, 4), (4, 5), (5, 6), (6, 7),
    (1, 8), (8, 9), (9, 10), (10, 11),
    (3, 12), (12, 13), (13, 14), (14, 15),
    (3, 16), (16, 17), (17, 18), (18, 19)
]


NTU_BONES = [(a-1,b-1) for a,b in [(1,2),(2,21),(3,21),(4,3),(5,21),(6,5),(7,6),(8,7),(9,21),(10,9),(11,10),(12,11),(13,1),(14,13),(15,14),(16,15),(17,1),(18,17),(19,18),(20,19),(22,23),(23,8),(24,25),(25,12)]]

def make_adj(num_joints=20):
    """
    Create normalized adjacency matrix for skeleton graph.
    """

    adjacency = torch.eye(num_joints)

    for i, j in (NTU_BONES if num_joints == 25 else BONES):
        adjacency[i, j] = 1
        adjacency[j, i] = 1

    degree = adjacency.sum(dim=1).clamp(min=1)

    degree_inv_sqrt = degree.pow(-0.5)

    adjacency = (
        degree_inv_sqrt[:, None]
        * adjacency
        * degree_inv_sqrt[None, :]
    )

    return adjacency


class STBlock(nn.Module):
    """
    Spatial-Temporal Graph Convolution Block.
    """

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        # Spatial convolution
        self.spatial = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1
        )

        # Temporal convolution
        self.temporal = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=(9, 1),
            stride=(stride, 1),
            padding=(4, 0)
        )

        self.bn = nn.BatchNorm2d(out_channels)

        # Residual connection
        if in_channels == out_channels and stride == 1:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=(stride, 1)
                ),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x, adjacency):

        residual = self.skip(x)

        # Spatial graph convolution
        x = self.spatial(x)

        x = torch.einsum(
            "nctv,vw->nctw",
            x,
            adjacency
        )

        x = F.relu(x)

        # Temporal convolution
        x = self.temporal(x)

        x = self.bn(x)

        # Residual connection
        x = F.relu(x + residual)

        return x


class STGCNEncoder(nn.Module):
    """
    Extracts features from skeleton sequences.

    Input:  (N, 3, 64, 20, 1)
    Output: (N, 64)
    """

    def __init__(self, num_joints=20):
        super().__init__()

        self.register_buffer(
            "adjacency",
            make_adj(num_joints)
        )

        self.blocks = nn.ModuleList([
            STBlock(3, 32),
            STBlock(32, 64, stride=2),
            STBlock(64, 64)
        ])

        self.feature_dim = 64

    def forward(self, x):

        N, C, T, V, M = x.shape

        # Rearrange skeleton dimensions
        present = x.abs().sum(dim=(1,2,3)).gt(0).to(x.dtype)
        x = x.permute(0, 4, 1, 2, 3)

        x = x.reshape(N * M, C, T, V)

        # Pass through ST-GCN blocks
        for block in self.blocks:
            x = block(x, self.adjacency)

        # Global average pooling
        x = x.mean(dim=(2, 3))

        # Average features across people
        x = (x.reshape(N, M, -1) * present.unsqueeze(-1)).sum(dim=1) / present.sum(dim=1,keepdim=True).clamp_min(1)

        return x


class STGCN(nn.Module):
    """
    Supervised ST-GCN action classifier.
    """

    def __init__(self, num_classes=27, num_joints=20):
        super().__init__()

        self.encoder = STGCNEncoder(num_joints)

        self.classifier = nn.Linear(
            self.encoder.feature_dim,
            num_classes
        )

    def forward(self, x):

        features = self.encoder(x)

        logits = self.classifier(features)

        return logits


if __name__ == "__main__":

    print("Testing ST-GCN model...")

    model = STGCN(num_classes=27)

    # Simulate two skeleton sequences
    x = torch.randn(2, 3, 64, 20, 1)

    # Forward pass
    output = model(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)

    # Verify classification dimensions
    assert output.shape == (2, 27)

    # Verify backpropagation
    output.sum().backward()

    print("\nST-GCN smoke test PASSED!")