import torch
import torch.nn as nn
import torch.nn.functional as F


# UTD-MHAD skeleton connections
# Joint indices are zero-based (0 through 19)
BONES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (1, 4),
    (4, 5),
    (5, 6),
    (6, 7),
    (1, 8),
    (8, 9),
    (9, 10),
    (10, 11),
    (3, 12),
    (12, 13),
    (13, 14),
    (14, 15),
    (3, 16),
    (16, 17),
    (17, 18),
    (18, 19)
]


def create_adjacency_matrix(num_joints=20):
    """
    Create a normalized adjacency matrix representing
    the connections between skeleton joints.
    """

    adjacency = torch.zeros(num_joints, num_joints)

    # Connect each joint to itself
    for i in range(num_joints):
        adjacency[i, i] = 1

    # Add undirected bone connections
    for i, j in BONES:
        adjacency[i, j] = 1
        adjacency[j, i] = 1

    # Symmetric degree normalization
    degree = adjacency.sum(dim=1)

    degree_inv_sqrt = degree.pow(-0.5)

    degree_matrix = torch.diag(degree_inv_sqrt)

    adjacency = degree_matrix @ adjacency @ degree_matrix

    return adjacency


class STGCNBlock(nn.Module):
    """
    Spatial-Temporal Graph Convolutional Block.

    Spatial convolution:
        Learns relationships between connected joints.

    Temporal convolution:
        Learns changes in movement over time.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        stride=1,
        dropout=0.1
    ):
        super().__init__()

        # Spatial feature transformation
        self.spatial_conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1
        )

        # Temporal convolution
        self.temporal_conv = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=(9, 1),
            stride=(stride, 1),
            padding=(4, 0)
        )

        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.dropout = nn.Dropout(dropout)

        # Residual connection
        if in_channels == out_channels and stride == 1:
            self.residual = nn.Identity()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=(stride, 1)
                ),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x, adjacency):

        residual = self.residual(x)

        # Transform input features
        x = self.spatial_conv(x)

        # Aggregate information from neighboring joints
        x = torch.einsum("nctv,vw->nctw", x, adjacency)

        x = F.relu(self.bn1(x))

        # Learn temporal movement features
        x = self.temporal_conv(x)

        x = self.bn2(x)

        x = self.dropout(x)

        # Residual connection
        x = F.relu(x + residual)

        return x


class STGCNEncoder(nn.Module):
    """
    ST-GCN feature encoder.

    Input:
        (N, C, T, V, M)

    N = batch size
    C = coordinate channels
    T = time frames
    V = joints
    M = people

    Output:
        (N, 128) feature vectors
    """

    def __init__(self, in_channels=3, num_joints=20):
        super().__init__()

        self.num_joints = num_joints
        self.feature_dim = 128

        # Store adjacency as part of the model
        adjacency = create_adjacency_matrix(num_joints)

        self.register_buffer("adjacency", adjacency)

        self.data_bn = nn.BatchNorm1d(
            in_channels * num_joints
        )

        # Spatial-temporal graph convolution layers
        self.layers = nn.ModuleList([
            STGCNBlock(3, 64),
            STGCNBlock(64, 64),
            STGCNBlock(64, 128, stride=2),
            STGCNBlock(128, 128)
        ])

    def forward(self, x):

        # Input shape: (N, C, T, V, M)
        N, C, T, V, M = x.shape

        if V != self.num_joints:
            raise ValueError(
                f"Expected {self.num_joints} joints, got {V}"
            )

        # Combine people into batch dimension
        x = x.permute(0, 4, 1, 2, 3)
        x = x.reshape(N * M, C, T, V)

        # Normalize input features
        x = x.permute(0, 1, 3, 2)
        x = x.reshape(N * M, C * V, T)

        x = self.data_bn(x)

        x = x.reshape(N * M, C, V, T)
        x = x.permute(0, 1, 3, 2)

        # ST-GCN layers
        for layer in self.layers:
            x = layer(x, self.adjacency)

        # Global average pooling over time and joints
        x = x.mean(dim=(2, 3))

        # Average features across people
        x = x.reshape(N, M, self.feature_dim)
        x = x.mean(dim=1)

        return x


class STGCN(nn.Module):
    """
    Supervised ST-GCN action classifier.

    Uses the ST-GCN encoder followed by
    a classification layer.
    """

    def __init__(
        self,
        num_classes=27,
        in_channels=3,
        num_joints=20
    ):
        super().__init__()

        self.encoder = STGCNEncoder(
            in_channels=in_channels,
            num_joints=num_joints
        )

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

    # Create a sample batch of 4 skeleton sequences
    sample_input = torch.randn(4, 3, 64, 20, 1)

    output = model(sample_input)

    print("Input shape:", sample_input.shape)
    print("Output shape:", output.shape)

    assert output.shape == (4, 27)

    print("\nST-GCN model works!")