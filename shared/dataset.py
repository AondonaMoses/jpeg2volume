"""
Dataset for Stage 1 slice reordering and missing-slice prediction.
"""

import torch
from torch.utils.data import Dataset
import numpy as np
import os
from PIL import Image
from glob import glob
import json


class Task2Dataset(Dataset):
    def __init__(self, jpeg_root, nifti_root=None, json_log=None, split="train",
                 target_size=(32, 128, 128), normalize=True,
                 mode='reorder', missing_ratio=0.2, seed=42):
        """
        Args:
            jpeg_root:     Root directory containing case subdirectories of JPEG slices
            nifti_root:    Root directory of NIfTI files
            json_log:      Path to metadata JSON
            split:         'train', 'val', or 'test'
            target_size:   (D, H, W) - target volume dimensions
            normalize:     Normalize to [0, 1]
            mode:          'reorder', 'missing', or 'combined'
            missing_ratio: Fraction of slices to remove (for 'missing' and 'combined')
            seed:          Random seed for reproducible test splits
        """
        self.jpeg_root = jpeg_root
        self.nifti_root = nifti_root
        self.normalize = normalize
        self.target_size = target_size
        self.mode = mode
        self.missing_ratio = missing_ratio
        self.split = split
        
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
        
        self.rng = np.random.RandomState(seed if split == 'test' else None)
    
    def __len__(self):
        return len(self.case_dirs)
    
    def resize_slices(self, volume, target_shape):
        """Resize 3D volume to target shape."""
        from scipy.ndimage import zoom
        current_shape = volume.shape
        zoom_factors = [t / c for t, c in zip(target_shape, current_shape)]
        return zoom(volume, zoom_factors, order=1)
    
    def _load_jpeg_sequence(self, case_name):
        """Load all JPEG slices for a case, return as (T, H, W) array."""
        jpeg_dir = os.path.join(self.jpeg_root, case_name)
        jpeg_files = sorted(glob(os.path.join(jpeg_dir, "slice_*.jpg")))
        
        images = []
        for jpeg_file in jpeg_files:
            img = np.array(Image.open(jpeg_file))
            img = np.rot90(img, k=-1)
            images.append(img)
        
        volume = np.stack(images, axis=0).astype(np.float32)  # (T, H, W)
        
        if self.normalize:
            volume = volume / 255.0
        
        return volume
    
    def __getitem__(self, idx):
        case_name = self.case_dirs[idx]
        
        # Load full ordered sequence
        full_sequence = self._load_jpeg_sequence(case_name)  # (T_orig, H, W)
        
        # Resize to target
        full_sequence = self.resize_slices(full_sequence, self.target_size)  # (D, H, W)
        
        num_slices = full_sequence.shape[0]
        original_positions = np.arange(num_slices)
        
        # ---- Apply augmentation based on mode ----
        
        if self.mode == 'reorder':
            # Shuffle slices, no removal
            perm = self.rng.permutation(num_slices)
            input_sequence = full_sequence[perm].copy()
            gt_positions = perm.copy()  # gt_positions[i] = original position of input slice i
            present_mask = np.ones(num_slices, dtype=np.float32)
            missing_slices = np.zeros((0, full_sequence.shape[1], full_sequence.shape[2]), dtype=np.float32)
            missing_positions = np.array([], dtype=np.int64)
        
        elif self.mode == 'missing':
            # Remove random slices, keep order of remaining ones
            num_to_remove = max(1, int(num_slices * self.missing_ratio))
            remove_indices = set(self.rng.choice(num_slices, size=num_to_remove, replace=False))
            keep_indices = sorted([i for i in range(num_slices) if i not in remove_indices])
            remove_indices = sorted(remove_indices)
            
            input_sequence = full_sequence[keep_indices].copy()
            gt_positions = np.array(keep_indices, dtype=np.int64)
            present_mask = np.zeros(num_slices, dtype=np.float32)
            present_mask[keep_indices] = 1.0
            missing_slices = full_sequence[remove_indices].copy()
            missing_positions = np.array(remove_indices, dtype=np.int64)
        
        elif self.mode == 'combined':
            # First remove, then shuffle remaining
            num_to_remove = max(1, int(num_slices * self.missing_ratio))
            remove_indices = set(self.rng.choice(num_slices, size=num_to_remove, replace=False))
            keep_indices = sorted([i for i in range(num_slices) if i not in remove_indices])
            remove_indices = sorted(remove_indices)
            
            # Shuffle the kept slices
            kept_slices = full_sequence[keep_indices].copy()
            shuffle_perm = self.rng.permutation(len(keep_indices))
            input_sequence = kept_slices[shuffle_perm]
            
            # gt_positions[i] = original position of the i-th input slice
            gt_positions = np.array(keep_indices, dtype=np.int64)[shuffle_perm]
            
            present_mask = np.zeros(num_slices, dtype=np.float32)
            present_mask[keep_indices] = 1.0
            missing_slices = full_sequence[remove_indices].copy()
            missing_positions = np.array(remove_indices, dtype=np.int64)
        
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
        
        # Convert to tensors
        # Input slices: (T_in, 1, H, W)
        input_tensor = torch.from_numpy(input_sequence).unsqueeze(1)
        # Full ordered sequence: (T_full, 1, H, W) - ground truth
        full_tensor = torch.from_numpy(full_sequence).unsqueeze(1)
        # Ground truth positions for each input slice
        gt_positions_tensor = torch.from_numpy(gt_positions.astype(np.int64))
        # Present/missing mask for the full sequence
        present_mask_tensor = torch.from_numpy(present_mask)
        # Missing slice data: (T_miss, 1, H, W)
        missing_tensor = torch.from_numpy(missing_slices).unsqueeze(1) if len(missing_slices) > 0 \
            else torch.zeros(0, 1, full_sequence.shape[1], full_sequence.shape[2])
        # Missing positions
        missing_pos_tensor = torch.from_numpy(missing_positions.astype(np.int64))
        # Total number of slices
        num_slices_tensor = torch.tensor(num_slices, dtype=torch.long)
        
        return {
            'input_slices': input_tensor,         # (T_in, 1, H, W)
            'full_sequence': full_tensor,          # (T_full, 1, H, W)
            'gt_positions': gt_positions_tensor,   # (T_in,) 
            'present_mask': present_mask_tensor,   # (T_full,)
            'missing_slices': missing_tensor,      # (T_miss, 1, H, W)
            'missing_positions': missing_pos_tensor, # (T_miss,)
            'num_slices': num_slices_tensor,       # scalar
            'case_name': case_name
        }


def collate_task2(batch):
    """
    Handles variable-length sequences by padding to max length in batch.
    """
    max_input_len = max(item['input_slices'].shape[0] for item in batch)
    max_full_len = max(item['full_sequence'].shape[0] for item in batch)
    max_missing_len = max(item['missing_slices'].shape[0] for item in batch) if \
        any(item['missing_slices'].shape[0] > 0 for item in batch) else 0
    
    _, _, h, w = batch[0]['input_slices'].shape
    b = len(batch)
    embed_dim_placeholder = 0  # not used in collate
    
    # Padded tensors
    input_slices = torch.zeros(b, max_input_len, 1, h, w)
    full_sequence = torch.zeros(b, max_full_len, 1, h, w)
    gt_positions = torch.full((b, max_input_len), -1, dtype=torch.long)
    present_mask = torch.zeros(b, max_full_len)
    input_padding_mask = torch.ones(b, max_input_len, dtype=torch.bool)  # True = padded
    full_padding_mask = torch.ones(b, max_full_len, dtype=torch.bool)
    missing_slices = torch.zeros(b, max(max_missing_len, 1), 1, h, w)
    missing_positions = torch.full((b, max(max_missing_len, 1)), -1, dtype=torch.long)
    num_slices = torch.zeros(b, dtype=torch.long)
    case_names = []
    
    for i, item in enumerate(batch):
        t_in = item['input_slices'].shape[0]
        t_full = item['full_sequence'].shape[0]
        t_miss = item['missing_slices'].shape[0]
        
        input_slices[i, :t_in] = item['input_slices']
        full_sequence[i, :t_full] = item['full_sequence']
        gt_positions[i, :t_in] = item['gt_positions']
        present_mask[i, :t_full] = item['present_mask']
        input_padding_mask[i, :t_in] = False  # False = real token
        full_padding_mask[i, :t_full] = False
        if t_miss > 0:
            missing_slices[i, :t_miss] = item['missing_slices']
            missing_positions[i, :t_miss] = item['missing_positions']
        num_slices[i] = item['num_slices']
        case_names.append(item['case_name'])
    
    return {
        'input_slices': input_slices,
        'full_sequence': full_sequence,
        'gt_positions': gt_positions,
        'present_mask': present_mask,
        'input_padding_mask': input_padding_mask,
        'full_padding_mask': full_padding_mask,
        'missing_slices': missing_slices,
        'missing_positions': missing_positions,
        'num_slices': num_slices,
        'case_names': case_names
    }
