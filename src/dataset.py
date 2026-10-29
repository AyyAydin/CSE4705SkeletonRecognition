import os
import re
import numpy as np
from scipy.io import loadmat


def load_skeleton_file(file_path):
    """
    Load one UTD-MHAD skeleton sequence.

    Original shape: (20, 3, T)
    Output shape:   (T, 20, 3)
    """

    data = loadmat(file_path)

    if "d_skel" not in data:
        raise ValueError(f"Missing d_skel in {file_path}")

    skeleton = data["d_skel"]

    # Convert from (joints, coordinates, frames)
    # to (frames, joints, coordinates)
    skeleton = np.transpose(skeleton, (2, 0, 1))

    return skeleton.astype(np.float32)


def extract_metadata(filename):
    """
    Example filename:
    a10_s1_t1_skeleton.mat

    Action: 10
    Subject: 1
    Trial: 1
    """

    pattern = r"a(\d+)_s(\d+)_t(\d+)_skeleton\.mat"

    match = re.fullmatch(pattern, filename)

    if match is None:
        raise ValueError(f"Unexpected filename: {filename}")

    action = int(match.group(1))
    subject = int(match.group(2))
    trial = int(match.group(3))

    return action, subject, trial


def load_dataset(data_dir="data/raw"):
    """
    Load all skeleton sequences from UTD-MHAD.
    """

    sequences = []
    labels = []
    subjects = []

    for root, dirs, files in os.walk(data_dir):

        for filename in sorted(files):

            if not filename.endswith(".mat"):
                continue

            file_path = os.path.join(root, filename)

            skeleton = load_skeleton_file(file_path)

            action, subject, trial = extract_metadata(filename)

            sequences.append(skeleton)

            # Convert labels from 1-27 to 0-26
            labels.append(action - 1)

            subjects.append(subject)

    print(f"Loaded {len(sequences)} skeleton sequences")
    print(f"Number of action classes: {len(set(labels))}")

    if not sequences:
        raise ValueError(f"No skeleton files found in {data_dir}")

    return (
        sequences,
        np.array(labels, dtype=np.int64),
        np.array(subjects, dtype=np.int64)
    )


if __name__ == "__main__":

    sequences, labels, subjects = load_dataset()

    print("\nFirst sequence shape:", sequences[0].shape)
    print("First action label:", labels[0])
    print("First subject:", subjects[0])