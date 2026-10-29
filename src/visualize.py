import os
import numpy as np
import matplotlib.pyplot as plt

from dataset import load_dataset
from preprocess import preprocess_skeleton


# UTD-MHAD skeleton connections (0-based joint indices)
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


def visualize_skeleton(skeleton, frame=0, action=None):

    # Input shape: (3, 64, 20, 1)
    points = skeleton[:, frame, :, 0].T

    fig = plt.figure(figsize=(8, 8))

    ax = fig.add_subplot(111, projection="3d")

    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]

    ax.scatter(x, y, z, s=35)

    for start, end in BONES:

        ax.plot(
            [x[start], x[end]],
            [y[start], y[end]],
            [z[start], z[end]]
        )

    ax.set_title(
        f"UTD-MHAD Skeleton | Action {action} | Frame {frame}"
    )

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    # Keep the axis scales equal
    center = points.mean(axis=0)
    radius = max(np.ptp(points, axis=0).max() / 2, 0.5)

    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)

    os.makedirs("results/figures", exist_ok=True)

    plt.savefig(
        "results/figures/skeleton_example.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.show()


if __name__ == "__main__":

    sequences, labels, subjects = load_dataset()

    skeleton = preprocess_skeleton(sequences[0])

    visualize_skeleton(
        skeleton,
        frame=20,
        action=labels[0] + 1
    )