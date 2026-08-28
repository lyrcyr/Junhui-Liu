import os
import glob
import numpy as np


def load_txt_data(file_path: str) -> np.ndarray:
    """
    Load txt file with columns:
        col 0: Force_x
        col 1: Force_y
        col 2: Position_x
        col 3: Position_y
        col 4: Time, ignored
    """

    try:
        data = np.loadtxt(file_path)
    except Exception as e:
        raise RuntimeError(f"Failed to load {file_path}: {e}")

    if data.ndim == 1:
        data = data.reshape(1, -1)

    if data.shape[1] < 4:
        raise ValueError(
            f"{file_path} must contain at least 4 columns, "
            f"but got shape {data.shape}."
        )
    
    # Downsample from 10 ms to 20 ms by taking every 2nd row
    data = data[::2, :]

    return data


def convert_one_file(file_path: str, save_dir: str):
    data = load_txt_data(file_path)

    force = data[:, 0:2].astype(np.float32)
    traj = data[:, 2:4].astype(np.float32)

    base_name = os.path.basename(file_path)

    if base_name.endswith(".txt"):
        base_name = base_name[:-4]

    save_path = os.path.join(save_dir, base_name + ".npz")

    np.savez(
        save_path,
        force=force,
        traj=traj
    )

    print(f"Converted: {file_path}")
    print(f"  force shape: {force.shape}")
    print(f"  traj  shape: {traj.shape}")
    print(f"  saved to: {save_path}")


def main():
    raw_dir = "data/raw"
    save_dir = "data/processed"

    os.makedirs(save_dir, exist_ok=True)

    patterns = [
        os.path.join(raw_dir, "data*.txt"),
        os.path.join(raw_dir, "data*")
    ]

    file_paths = []

    for pattern in patterns:
        file_paths.extend(glob.glob(pattern))

    file_paths = sorted(set(file_paths))

    # Exclude directories
    file_paths = [p for p in file_paths if os.path.isfile(p)]

    if len(file_paths) == 0:
        raise FileNotFoundError(
            f"No data files found in {raw_dir}. "
            f"Expected files like data1.txt, data2.txt, or data1, data2."
        )

    print(f"Found {len(file_paths)} files.")

    for file_path in file_paths:
        convert_one_file(file_path, save_dir)


if __name__ == "__main__":
    main()