import torch
from torch.utils.data import Dataset
import numpy as np
import os
from PIL import Image
import nibabel as nib
from glob import glob
import json
from scipy.ndimage import zoom


class JPEGSequenceDataset(Dataset):
    def __init__(self, jpeg_root, nifti_root, json_log=None, split="train",
                 target_size=(32, 128, 128), normalize=True):
        self.jpeg_root = jpeg_root
        self.nifti_root = nifti_root
        self.normalize = normalize
        self.target_size = target_size

        if json_log and os.path.exists(json_log):
            with open(json_log, 'r') as f:
                self.metadata = json.load(f)[0]
        else:
            self.metadata = None

        self.case_dirs = sorted([d for d in os.listdir(jpeg_root)
                                  if os.path.isdir(os.path.join(jpeg_root, d))])

        n_cases = len(self.case_dirs)
        train_end = int(0.7 * n_cases)
        val_end = int(0.85 * n_cases)

        if split == "train":
            self.case_dirs = self.case_dirs[:train_end]
        elif split == "val":
            self.case_dirs = self.case_dirs[train_end:val_end]
        elif split == "test":
            self.case_dirs = self.case_dirs[val_end:]

    def __len__(self):
        return len(self.case_dirs)

    def resize_volume(self, volume, target_shape):
        current_shape = volume.shape
        zoom_factors = [t / c for t, c in zip(target_shape, current_shape)]
        return zoom(volume, zoom_factors, order=1)

    def __getitem__(self, idx):
        case_name = self.case_dirs[idx]
        jpeg_dir = os.path.join(self.jpeg_root, case_name)

        jpeg_files = sorted(glob(os.path.join(jpeg_dir, "slice_*.jpg")))
        num_slices = len(jpeg_files)

        first_img = np.array(Image.open(jpeg_files[0]))
        rotated_img = np.rot90(first_img, k=-1)
        h, w = rotated_img.shape

        jpeg_sequence = np.zeros((num_slices, h, w), dtype=np.float32)
        for i, jpeg_file in enumerate(jpeg_files):
            img = np.array(Image.open(jpeg_file))
            img = np.rot90(img, k=-1)
            jpeg_sequence[i] = img

        if self.normalize:
            jpeg_sequence = jpeg_sequence / 255.0

        jpeg_sequence_resized = self.resize_volume(jpeg_sequence, self.target_size)

        nifti_path = os.path.join(self.nifti_root, f"{case_name}.nii.gz")
        if not os.path.exists(nifti_path):
            nifti_path = os.path.join(self.nifti_root, f"{case_name}.nii")

        nifti_img = nib.load(nifti_path)
        nifti_data = nifti_img.get_fdata()

        if self.normalize:
            nifti_min = nifti_data.min()
            nifti_max = nifti_data.max()
            if nifti_max > nifti_min:
                nifti_data = (nifti_data - nifti_min) / (nifti_max - nifti_min)

        nifti_data_resized = self.resize_volume(nifti_data, self.target_size)

        jpeg_tensor = torch.from_numpy(jpeg_sequence_resized.astype(np.float32)).unsqueeze(1)
        nifti_tensor = torch.from_numpy(nifti_data_resized.astype(np.float32)).unsqueeze(0)

        return nifti_tensor, jpeg_tensor
