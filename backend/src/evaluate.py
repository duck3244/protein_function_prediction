#!/usr/bin/env python3
"""
Evaluation script for protein function prediction model.
"""

import argparse
import json
import pickle
from pathlib import Path

import torch
import numpy as np
from tqdm import tqdm

from dataset import ProteinDataModule
from model import get_model
from metrics import compute_metrics, compute_fmax, print_metrics_report


def evaluate(
    checkpoint_path: str,
    data_dir: str,
    model_type: str = "simple",
    model_name: str = "facebook/esm2_t33_650M_UR50D",
    batch_size: int = 4,
    threshold: float = 0.5,
    device: str = "cuda"
):
    """
    Evaluate model on test set.
    """
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load checkpoint
    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint['config']
    
    # Load data module
    data_module = ProteinDataModule(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=4
    )
    
    # Load model
    model = get_model(
        model_type=model_type,
        model_name=model_name,
        num_labels=config['num_labels']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # Get test dataloader
    test_loader = data_module.get_test_dataloader()
    
    # Evaluate
    all_predictions = []
    all_scores = []
    all_labels = []
    all_protein_ids = []
    
    print("Running evaluation...")
    with torch.no_grad():
        for batch in tqdm(test_loader):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels']
            
            outputs = model(input_ids, attention_mask)
            scores = torch.sigmoid(outputs['logits']).cpu().numpy()
            predictions = (scores > threshold).astype(int)
            
            all_scores.append(scores)
            all_predictions.append(predictions)
            all_labels.append(labels.numpy())
            all_protein_ids.extend(batch['protein_ids'])
    
    # Concatenate results
    all_scores = np.vstack(all_scores)
    all_predictions = np.vstack(all_predictions)
    all_labels = np.vstack(all_labels)
    
    # Compute metrics
    metrics = compute_metrics(all_labels, all_predictions, all_scores)
    fmax, fmax_threshold = compute_fmax(all_labels, all_scores)
    metrics['fmax'] = fmax
    metrics['fmax_threshold'] = fmax_threshold
    metrics['threshold'] = threshold
    
    # Get GO term names
    idx_to_go = {int(k): v for k, v in config['idx_to_go'].items()}
    label_names = [idx_to_go.get(i, f"GO_{i}") for i in range(len(idx_to_go))]
    
    # Print report
    print_metrics_report(all_labels, all_predictions, all_scores, label_names)
    
    return {
        'metrics': metrics,
        'predictions': all_predictions.tolist(),
        'scores': all_scores.tolist(),
        'labels': all_labels.tolist(),
        'protein_ids': all_protein_ids
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate protein function prediction model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Model checkpoint path")
    parser.add_argument("--data-dir", type=str, default="data", help="Data directory")
    parser.add_argument("--model-type", type=str, default="simple", 
                        choices=['simple', 'full', 'lora'])
    parser.add_argument("--model-name", type=str, 
                        default="facebook/esm2_t33_650M_UR50D")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Decision threshold for binarizing predicted probabilities")
    parser.add_argument("--output", type=str, help="Output JSON file for results")

    args = parser.parse_args()

    results = evaluate(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        model_type=args.model_type,
        model_name=args.model_name,
        batch_size=args.batch_size,
        threshold=args.threshold
    )
    
    if args.output:
        # Save only metrics (not full predictions for space)
        output_data = {
            'metrics': results['metrics'],
            'num_samples': len(results['protein_ids']),
            'protein_ids': results['protein_ids']
        }
        with open(args.output, 'w') as f:
            json.dump(output_data, f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
