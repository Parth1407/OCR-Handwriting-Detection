import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

def parse_iam_words(txt_file, images_dir):
    data = []
    if not os.path.exists(txt_file):
        print(f"Warning: Data file {txt_file} not found.")
        return data

    with open(txt_file, 'r') as f:
        lines = f.readlines()
        
    for line in lines:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
            
        parts = line.split(' ')
        # Standard IAM format has 9 columns minimum
        if len(parts) >= 9:
            word_id = parts[0]
            status = parts[1]
            if status != 'ok':
                continue # Skip error segmentation
                
            # transcription might contain spaces but usually separated by |
            transcription = " ".join(parts[8:])
            
            # Extract path from word_id: a01-000u-00-00 -> a01/a01-000u/a01-000u-00-00.png
            id_parts = word_id.split('-')
            folder1 = id_parts[0]
            folder2 = f"{id_parts[0]}-{id_parts[1]}"
            img_path = os.path.join(images_dir, folder1, folder2, f"{word_id}.png")
            
            data.append({"image_path": img_path, "text": transcription})
        else:
            # Simple format: image_path text
            # E.g., sample_0.png Hello
            img_path = os.path.join(images_dir, parts[0])
            transcription = " ".join(parts[1:])
            data.append({"image_path": img_path, "text": transcription})
            
    return data

class HandwritingDataset(Dataset):
    def __init__(self, data_list, width=128, height=32, transform=None):
        """
        data_list: list of dicts {"image_path": str, "text": str}
        """
        self.data_list = [d for d in data_list if os.path.exists(d['image_path'])]
        self.width = width
        self.height = height
        self.transform = transform
        
    def __len__(self):
        return len(self.data_list)
        
    def __getitem__(self, idx):
        item = self.data_list[idx]
        img_path = item['image_path']
        text = item['text']
        
        # Read image in grayscale
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            # Return a blank image on failure
            img = np.zeros((self.height, self.width), dtype=np.uint8)
            
        # Resize/pad image to fixed dimensions (W=128, H=32)
        h, w = img.shape
        # Calculate aspect ratio
        ratio = w / h
        new_w = int(self.height * ratio)
        if new_w > self.width:
            new_w = self.width
            
        img = cv2.resize(img, (new_w, self.height))
        # Pad width if necessary
        padded_img = np.full((self.height, self.width), 255, dtype=np.uint8)
        padded_img[:, :new_w] = img
        
        # Normalize to [0, 1]
        padded_img = padded_img.astype(np.float32) / 255.0
        
        # Add channel dimension (C, H, W)
        tensor_img = torch.from_numpy(padded_img).unsqueeze(0)
        
        if self.transform is not None:
            tensor_img = self.transform(tensor_img)
            
        return tensor_img, text

def collate_fn(batch):
    images, texts = zip(*batch)
    images = torch.stack(images, dim=0)
    return images, texts
