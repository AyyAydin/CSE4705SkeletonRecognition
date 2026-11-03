from pathlib import Path
import re
import numpy as np
from scipy.io import loadmat


# UTD-MHAD skeleton filename pattern
PATTERN = re.compile(
    r"a(\d+)_s(\d+)_t(\d+)_skeleton\.mat$",
    re.I
)

# Subject-disjoint dataset splits
TRAIN_SUBJECTS = {1, 3, 5}
VAL_SUBJECTS = {7}
TEST_SUBJECTS = {2, 4, 6, 8}


def preprocess(sequence, frames=64):
    """
    Preprocess a skeleton sequence.

    Input:  (20, 3, T)
    Output: (3, 64, 20, 1)
    """

    if sequence.ndim != 3 or sequence.shape[:2] != (20, 3):
        raise ValueError(
            f"Unexpected skeleton shape: {sequence.shape}"
        )

    # Replace invalid values
    seq = np.nan_to_num(
        sequence,
        nan=0,
        posinf=0,
        neginf=0
    ).astype(np.float32)

    # Convert (20, 3, T) to (T, 20, 3)
    seq = seq.transpose(2, 0, 1)

    if seq.shape[0] == 0:
        raise ValueError("Empty skeleton sequence")

    # Center skeleton around hip joint
    seq -= seq[:, 3:4, :].copy()

    # Normalize using torso length
    lengths = np.linalg.norm(
        seq[:, 1, :],
        axis=1
    )

    valid = lengths[lengths > 1e-6]

    if len(valid):
        seq /= float(np.median(valid))

    # Resample sequence to 64 frames
    old_grid = np.linspace(0, 1, len(seq))
    new_grid = np.linspace(0, 1, frames)

    output = np.empty(
        (frames, 20, 3),
        dtype=np.float32
    )

    for joint in range(20):
        for channel in range(3):
            output[:, joint, channel] = np.interp(
                new_grid,
                old_grid,
                seq[:, joint, channel]
            )

    # Convert to ST-GCN format (C, T, V, M)
    return output.transpose(2, 0, 1)[..., None]


def build_dataset(raw_dir, output_path):

    entries = []

    # Find all skeleton MATLAB files
    for path in sorted(Path(raw_dir).rglob("*.mat")):

        match = PATTERN.fullmatch(path.name)

        if not match:
            continue

        action, subject, trial = map(
            int,
            match.groups()
        )

        data = loadmat(path)

        if "d_skel" not in data:
            raise ValueError(
                f"Missing d_skel in {path}"
            )

        skeleton = preprocess(data["d_skel"])

        entries.append(
            (skeleton, action - 1, subject)
        )

    if not entries:
        raise ValueError(
            f"No skeleton files found in {raw_dir}"
        )

    # Create NumPy arrays
    X = np.stack([entry[0] for entry in entries])

    y = np.array(
        [entry[1] for entry in entries],
        dtype=np.int64
    )

    subjects = np.array(
        [entry[2] for entry in entries],
        dtype=np.int64
    )

    # Create subject-disjoint splits
    splits = {
        "train": np.isin(
            subjects,
            list(TRAIN_SUBJECTS)
        ),
        "val": np.isin(
            subjects,
            list(VAL_SUBJECTS)
        ),
        "test": np.isin(
            subjects,
            list(TEST_SUBJECTS)
        )
    }

    assert sum(
        int(mask.sum()) for mask in splits.values()
    ) == len(entries)

    assert np.isfinite(X).all()

    save_data = {}

    for split_name, mask in splits.items():

        save_data[f"X_{split_name}"] = X[mask]
        save_data[f"y_{split_name}"] = y[mask]
        save_data[f"subjects_{split_name}"] = subjects[mask]

    # Create output directory
    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save processed dataset
    np.savez_compressed(
        output_path,
        **save_data
    )

    print(f"Loaded {len(entries)} skeleton sequences")
    print(f"Number of action classes: {len(np.unique(y))}")
    print(f"Processed dataset shape: {X.shape}")

    for name, mask in splits.items():
        print(
            f"{name}: {mask.sum()} sequences"
        )

    print(f"\nSaved to: {output_path}")

    return save_data


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--raw",
        default="data/raw"
    )

    parser.add_argument(
        "--out",
        default="data/processed/utd_mhad.npz"
    )

    args = parser.parse_args()

    build_dataset(
        args.raw,
        args.out
    )