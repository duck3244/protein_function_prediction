#!/usr/bin/env python3
"""
PyTorch Dataset and DataLoader for protein function prediction.
Optimized for memory efficiency on RTX 4060 8GB.
"""

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer


class ProteinDataset(Dataset):
    """
    Dataset for protein sequences with GO annotations.
    Uses lazy loading to save memory.
    """
    
    def __init__(
        self,
        data_file: str,
        tokenizer_name: str = "facebook/esm2_t33_650M_UR50D",
        max_length: int = 512,
        cache_tokenized: bool = False
    ):
        self.data_file = data_file
        self.max_length = max_length
        self.cache_tokenized = cache_tokenized
        
        # Load data
        with open(data_file, 'rb') as f:
            self.data = pickle.load(f)
        
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        
        # Cache for tokenized sequences (optional, uses more memory)
        self.tokenized_cache = {} if cache_tokenized else None
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.data[idx]
        
        # Check cache
        if self.tokenized_cache is not None and idx in self.tokenized_cache:
            encoding = self.tokenized_cache[idx]
        else:
            # Tokenize sequence
            encoding = self.tokenizer(
                sample['sequence'],
                truncation=True,
                max_length=self.max_length,
                padding='max_length',
                return_tensors='pt'
            )
            
            if self.tokenized_cache is not None:
                self.tokenized_cache[idx] = encoding
        
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(sample['labels'], dtype=torch.float32),
            'protein_id': sample['protein_id']
        }


class ProteinDataModule:
    """
    Data module for managing train/val/test dataloaders.
    """
    
    def __init__(
        self,
        data_dir: str,
        prefix: str = "protein_go",
        tokenizer_name: str = "facebook/esm2_t33_650M_UR50D",
        max_length: int = 512,
        batch_size: int = 4,
        num_workers: int = 4,
        pin_memory: bool = True
    ):
        self.data_dir = Path(data_dir) / "processed"
        self.prefix = prefix
        self.tokenizer_name = tokenizer_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        
        # Load metadata
        with open(self.data_dir / f"{prefix}_metadata.pkl", 'rb') as f:
            self.metadata = pickle.load(f)
    
    @property
    def num_labels(self) -> int:
        return self.metadata['num_labels']
    
    @property
    def go_to_idx(self) -> Dict[str, int]:
        return self.metadata['go_to_idx']
    
    @property
    def idx_to_go(self) -> Dict[int, str]:
        return self.metadata['idx_to_go']
    
    def get_train_dataloader(self) -> DataLoader:
        dataset = ProteinDataset(
            self.data_dir / f"{self.prefix}_train.pkl",
            self.tokenizer_name,
            self.max_length
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=self._collate_fn
        )
    
    def get_val_dataloader(self) -> DataLoader:
        dataset = ProteinDataset(
            self.data_dir / f"{self.prefix}_val.pkl",
            self.tokenizer_name,
            self.max_length
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=self._collate_fn
        )
    
    def get_test_dataloader(self) -> DataLoader:
        dataset = ProteinDataset(
            self.data_dir / f"{self.prefix}_test.pkl",
            self.tokenizer_name,
            self.max_length
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=self._collate_fn
        )
    
    def _collate_fn(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        """Custom collate function to handle variable length sequences."""
        return {
            'input_ids': torch.stack([item['input_ids'] for item in batch]),
            'attention_mask': torch.stack([item['attention_mask'] for item in batch]),
            'labels': torch.stack([item['labels'] for item in batch]),
            'protein_ids': [item['protein_id'] for item in batch]
        }


def test_dataset():
    """Test the dataset implementation."""
    import sys
    
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
    
    print("Testing ProteinDataModule...")
    data_module = ProteinDataModule(
        data_dir=data_dir,
        batch_size=2,
        num_workers=0  # For testing
    )
    
    print(f"Number of labels: {data_module.num_labels}")
    
    train_loader = data_module.get_train_dataloader()
    
    for batch in train_loader:
        print(f"Batch shape:")
        print(f"  input_ids: {batch['input_ids'].shape}")
        print(f"  attention_mask: {batch['attention_mask'].shape}")
        print(f"  labels: {batch['labels'].shape}")
        print(f"  protein_ids: {batch['protein_ids']}")
        break
    
    print("Dataset test passed!")


if __name__ == "__main__":
    test_dataset()
