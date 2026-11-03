from pathlib import Path

import numpy as np
import torch

from stgcn import STGCN


def main():

    # Location of preprocessed dataset
    path = Path("data/processed/utd_mhad.npz")

    if not path.exists():
        raise SystemExit(
            "Processed dataset not found. "
            "Run python src/dataset.py --raw data/raw first."
        )

    # Load processed dataset
    data = np.load(path)

    subject_sets = []

    # Verify dataset splits
    for split in ["train", "val", "test"]:

        X = data[f"X_{split}"]
        y = data[f"y_{split}"]
        subjects = data[f"subjects_{split}"]

        # Verify expected skeleton dimensions
        assert X.ndim == 5
        assert X.shape[1:] == (3, 64, 20, 1)

        # Verify sample counts
        assert len(X) == len(y) == len(subjects)

        # Check for invalid values
        assert np.isfinite(X).all()

        # Verify action labels
        assert np.all((y >= 0) & (y < 27))

        subject_sets.append(set(subjects.tolist()))

        print(
            f"{split}: {X.shape}, "
            f"subjects: {sorted(set(subjects))}"
        )

    # Check that subjects do not overlap
    assert subject_sets[0].isdisjoint(subject_sets[1])
    assert subject_sets[0].isdisjoint(subject_sets[2])
    assert subject_sets[1].isdisjoint(subject_sets[2])

    print("\nSubject-disjoint splits verified!")

    # Load ST-GCN model
    model = STGCN(num_classes=27)

    # Get two real skeleton sequences
    X_sample = torch.from_numpy(
        data["X_train"][:2]
    ).float()

    # Forward pass
    output = model(X_sample)

    assert output.shape == (2, 27)

    # Verify backpropagation
    output.sum().backward()

    print("ST-GCN successfully processed real skeleton data!")

    print("\nDATA + ST-GCN SMOKE TESTS PASSED!")


if __name__ == "__main__":
    main()