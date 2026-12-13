import torch
import torch.nn as nn
import torch.nn.functional as F

from stgcn import STGCNEncoder


class SkeletonAugmentation:
    """
    Generate random augmented views of skeleton sequences.

    Input/output shape:
        (N, C, T, V, M)
    """

    def __init__(
        self,
        jitter_std=0.01,
        mask_probability=0.1,
        max_rotation=15,
        crop_ratio=0.8
    ):
        self.jitter_std = jitter_std
        self.mask_probability = mask_probability
        self.max_rotation = max_rotation
        self.crop_ratio = crop_ratio

    def coordinate_jitter(self, x):
        """
        Add small random noise to joint coordinates.
        """

        noise = torch.randn_like(x) * self.jitter_std

        return x + noise

    def joint_masking(self, x):
        """
        Randomly mask joints across an entire sequence.
        """

        N, C, T, V, M = x.shape

        # One mask per sample, joint, and person
        mask = (
            torch.rand(
                N, 1, 1, V, M,
                device=x.device
            ) > self.mask_probability
        )

        return x * mask.to(x.dtype)

    def random_rotation(self, x):
        """
        Apply a random rotation around the vertical
        coordinate axis (Y).
        """

        N, C, T, V, M = x.shape

        if C != 3:
            raise ValueError("Rotation requires 3D coordinates")

        max_angle = self.max_rotation * torch.pi / 180.0

        angles = (
            torch.rand(N, device=x.device) * 2 - 1
        ) * max_angle

        cos_a = torch.cos(angles).to(x.dtype)
        sin_a = torch.sin(angles).to(x.dtype)

        rotated = x.clone()

        # Rotate X and Z coordinates around Y
        rotated[:, 0] = (
            cos_a[:, None, None, None] * x[:, 0]
            + sin_a[:, None, None, None] * x[:, 2]
        )

        rotated[:, 2] = (
            -sin_a[:, None, None, None] * x[:, 0]
            + cos_a[:, None, None, None] * x[:, 2]
        )

        return rotated

    def temporal_crop(self, x):
        """
        Randomly crop each temporal sequence,
        then interpolate it back to its original length.
        """

        N, C, T, V, M = x.shape

        crop_length = max(
            2,
            min(T, int(T * self.crop_ratio))
        )

        cropped_samples = []

        for i in range(N):

            max_start = T - crop_length

            start = torch.randint(
                0,
                max_start + 1,
                (1,),
                device=x.device
            ).item()

            sample = x[i:i + 1, :, start:start + crop_length]

            # Rearrange for temporal interpolation
            sample = sample.permute(0, 1, 3, 4, 2)

            sample = sample.reshape(
                1,
                C * V * M,
                crop_length
            )

            sample = F.interpolate(
                sample,
                size=T,
                mode="linear",
                align_corners=False
            )

            sample = sample.reshape(1, C, V, M, T)
            sample = sample.permute(0, 1, 4, 2, 3)

            cropped_samples.append(sample)

        return torch.cat(cropped_samples, dim=0)

    def __call__(self, x):
        """
        Apply a random combination of augmentations.
        """

        x = x.clone()

        if torch.rand(1).item() < 0.8:
            x = self.temporal_crop(x)

        if torch.rand(1).item() < 0.8:
            x = self.random_rotation(x)

        if torch.rand(1).item() < 0.5:
            x = self.coordinate_jitter(x)

        if torch.rand(1).item() < 0.5:
            x = self.joint_masking(x)

        return x


class ProjectionHead(nn.Module):
    """
    MLP projection head for SimCLR.

    Maps ST-GCN features to a lower-dimensional
    contrastive embedding space.
    """

    def __init__(
        self,
        input_dim=128,
        hidden_dim=128,
        output_dim=64
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):

        x = self.network(x)

        x = F.normalize(x, dim=1)

        return x


class SimCLR(nn.Module):
    """
    SimCLR model using a shared ST-GCN encoder.
    """

    def __init__(
        self,
        projection_dim=64, num_joints=20
    ):
        super().__init__()

        # Same encoder architecture as supervised ST-GCN
        self.encoder = STGCNEncoder(num_joints)

        self.projector = ProjectionHead(
            input_dim=self.encoder.feature_dim,
            output_dim=projection_dim
        )

    def forward(self, x):

        features = self.encoder(x)

        embeddings = self.projector(features)

        return embeddings


class NTXentLoss(nn.Module):
    """
    Normalized Temperature-scaled Cross Entropy Loss.

    Positive pairs:
        Two augmented views of the same sequence.

    Negative pairs:
        Views from different sequences in the batch.
    """

    def __init__(self, temperature=0.5):
        super().__init__()

        self.temperature = temperature

    def forward(self, z1, z2):

        if z1.shape != z2.shape:
            raise ValueError("Both views must have matching shapes")

        batch_size = z1.size(0)

        if batch_size < 2:
            raise ValueError(
                "Contrastive loss requires at least two samples"
            )

        # Normalize representations
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)

        # Combine both augmented views
        z = torch.cat([z1, z2], dim=0)

        # Pairwise cosine similarities
        similarities = torch.matmul(z, z.T)

        similarities = similarities / self.temperature

        # Remove comparisons of each sample with itself
        diagonal_mask = torch.eye(
            2 * batch_size,
            device=z.device,
            dtype=torch.bool
        )

        similarities = similarities.masked_fill(
            diagonal_mask,
            float("-inf")
        )

        # Positive sample for each embedding:
        # first half paired with second half
        targets = torch.cat([
            torch.arange(batch_size, 2 * batch_size),
            torch.arange(0, batch_size)
        ]).to(z.device)

        loss = F.cross_entropy(
            similarities,
            targets
        )

        return loss


if __name__ == "__main__":

    print("Testing SimCLR model...")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # Initialize model and augmentation pipeline
    model = SimCLR().to(device)

    augmentation = SkeletonAugmentation()

    loss_function = NTXentLoss(temperature=0.5)

    # Sample batch of skeleton sequences
    x = torch.randn(4, 3, 64, 20, 1).to(device)

    # Generate two augmented views
    view1 = augmentation(x)
    view2 = augmentation(x)

    # Pass both views through shared encoder
    z1 = model(view1)
    z2 = model(view2)

    # Calculate contrastive loss
    loss = loss_function(z1, z2)

    print("Original input:", x.shape)
    print("View 1:", view1.shape)
    print("View 2:", view2.shape)

    print("Embedding 1:", z1.shape)
    print("Embedding 2:", z2.shape)

    print("Contrastive loss:", loss.item())

    # Verify gradients can propagate
    loss.backward()

    print("\nSimCLR forward and backward passes work!")