import os
import numpy as np

from dataset import load_dataset


# Configuration
NUM_FRAMES = 64
NUM_JOINTS = 20
NUM_CHANNELS = 3

HIP_CENTER = 3
SHOULDER_CENTER = 1

TRAIN_SUBJECTS = [1, 3, 5, 7]
TEST_SUBJECTS = [2, 4, 6, 8]


def center_skeleton(skeleton):
    """
    Center every frame around the hip joint.

    Input shape: (T, 20, 3)
    """

    hip = skeleton[:, HIP_CENTER:HIP_CENTER + 1, :]

    centered = skeleton - hip

    return centered


def normalize_scale(skeleton):
    """
    Normalize using the typical torso length.

    This reduces differences caused by body size.
    """

    shoulder = skeleton[:, SHOULDER_CENTER, :]
    hip = skeleton[:, HIP_CENTER, :]

    torso_lengths = np.linalg.norm(
        shoulder - hip,
        axis=1
    )

    valid_lengths = torso_lengths[torso_lengths > 1e-6]

    if len(valid_lengths) == 0:
        return skeleton

    scale = np.median(valid_lengths)

    return skeleton / scale


def resample_frames(skeleton, target_frames=64):
    """
    Resize a skeleton sequence to a fixed number
    of frames using linear interpolation.
    """

    original_frames = skeleton.shape[0]

    if original_frames == 0:
        raise ValueError("Skeleton sequence has no frames")

    old_indices = np.linspace(0, 1, original_frames)
    new_indices = np.linspace(0, 1, target_frames)

    resampled = np.zeros(
        (target_frames, NUM_JOINTS, NUM_CHANNELS),
        dtype=np.float32
    )

    for joint in range(NUM_JOINTS):
        for channel in range(NUM_CHANNELS):

            resampled[:, joint, channel] = np.interp(
                new_indices,
                old_indices,
                skeleton[:, joint, channel]
            )

    return resampled


def preprocess_skeleton(skeleton):
    """
    Full preprocessing pipeline.

    Input:  (T, 20, 3)
    Output: (3, 64, 20, 1)
    """

    skeleton = np.nan_to_num(
        skeleton,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    # Center around the hip
    skeleton = center_skeleton(skeleton)

    # Normalize body scale
    skeleton = normalize_scale(skeleton)

    # Standardize temporal length
    skeleton = resample_frames(skeleton, NUM_FRAMES)

    # Convert (T, V, C) to (C, T, V)
    skeleton = np.transpose(skeleton, (2, 0, 1))

    # Add person dimension M = 1
    skeleton = np.expand_dims(skeleton, axis=-1)

    return skeleton.astype(np.float32)


def main():

    print("Loading UTD-MHAD dataset...")

    sequences, labels, subjects = load_dataset()

    print("\nPreprocessing skeleton sequences...")

    processed = []

    for i, sequence in enumerate(sequences):

        processed_sequence = preprocess_skeleton(sequence)

        processed.append(processed_sequence)

        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{len(sequences)}")

    X = np.stack(processed)

    print("\nProcessed dataset shape:", X.shape)

    # Subject-disjoint train/test split
    train_mask = np.isin(subjects, TRAIN_SUBJECTS)
    test_mask = np.isin(subjects, TEST_SUBJECTS)

    X_train = X[train_mask]
    y_train = labels[train_mask]

    X_test = X[test_mask]
    y_test = labels[test_mask]

    train_subject_ids = subjects[train_mask]
    test_subject_ids = subjects[test_mask]

    # Verify no subjects appear in both splits
    assert set(train_subject_ids).isdisjoint(
        set(test_subject_ids)
    )

    print("\nTraining sequences:", len(X_train))
    print("Testing sequences:", len(X_test))

    print("\nTraining shape:", X_train.shape)
    print("Testing shape:", X_test.shape)

    # Save processed data
    os.makedirs("data/processed", exist_ok=True)

    np.savez_compressed(
        "data/processed/utd_mhad.npz",
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        train_subjects=train_subject_ids,
        test_subjects=test_subject_ids
    )

    print("\nPreprocessing completed!")
    print("Saved to data/processed/utd_mhad.npz")


if __name__ == "__main__":
    main()