#!/usr/bin/env python3
"""
Inference script for protein function prediction.
Predict GO terms for new protein sequences.
"""

import argparse
import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from Bio import SeqIO
import pandas as pd

from model import get_model


class ProteinFunctionPredictor:
    """
    Predict protein functions using trained model.
    """
    
    def __init__(
        self,
        checkpoint_path: str,
        model_type: str = "simple",
        model_name: str = "facebook/esm2_t33_650M_UR50D",
        device: str = "cuda"
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        
        # Load checkpoint
        print(f"Loading checkpoint from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        
        # Get config from checkpoint
        self.config = checkpoint['config']
        self.go_to_idx = self.config['go_to_idx']
        self.idx_to_go = {int(k): v for k, v in self.config['idx_to_go'].items()}
        self.num_labels = self.config['num_labels']
        self.best_f1 = checkpoint.get('best_f1')
        self.best_epoch = checkpoint.get('best_epoch')
        
        # Load model
        self.model = get_model(
            model_type=model_type,
            model_name=model_name,
            num_labels=self.num_labels
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Load GO term descriptions (if available)
        self.go_descriptions = self._load_go_descriptions()
        
        print(f"Model loaded with {self.num_labels} GO terms")
    
    def _load_go_descriptions(self) -> Dict[str, str]:
        """Load GO term descriptions from ontology."""
        # Common GO term descriptions
        descriptions = {
            # Molecular Function (MF)
            "GO:0005524": "ATP binding",
            "GO:0005525": "GTP binding",
            "GO:0004713": "protein tyrosine kinase activity",
            "GO:0003677": "DNA binding",
            "GO:0003700": "DNA-binding transcription factor activity",
            "GO:0004252": "serine-type endopeptidase activity",
            "GO:0005179": "hormone activity",
            "GO:0019825": "oxygen binding",
            "GO:0005215": "transporter activity",
            "GO:0003723": "RNA binding",
            "GO:0005164": "tumor necrosis factor receptor binding",
            "GO:0004197": "cysteine-type endopeptidase activity",
            "GO:0004497": "monooxygenase activity",
            "GO:0020037": "heme binding",
            "GO:0016620": "oxidoreductase activity",
            "GO:0004618": "phosphoglycerate kinase activity",
            "GO:0004365": "GAPDH activity",
            "GO:0005515": "protein binding",
            "GO:0003823": "antigen binding",
            "GO:0005125": "cytokine activity",
            "GO:0008083": "growth factor activity",
            # Biological Process (BP)
            "GO:0007169": "transmembrane receptor protein tyrosine kinase signaling pathway",
            "GO:0006915": "apoptotic process",
            "GO:0007596": "blood coagulation",
            "GO:0042593": "glucose homeostasis",
            "GO:0015671": "oxygen transport",
            "GO:0006810": "transport",
            "GO:0039694": "viral RNA genome replication",
            "GO:0006955": "immune response",
            "GO:0006468": "protein phosphorylation",
            "GO:0006355": "regulation of transcription",
            "GO:0006805": "xenobiotic metabolic process",
            "GO:0006066": "alcohol metabolic process",
            "GO:0006096": "glycolytic process",
            "GO:0040007": "growth",
            "GO:0007218": "neuropeptide signaling pathway",
            "GO:0006826": "iron ion transport",
            # Cellular Component (CC)
            "GO:0005886": "plasma membrane",
            "GO:0016021": "integral component of membrane",
            "GO:0005634": "nucleus",
            "GO:0005737": "cytoplasm",
            "GO:0005576": "extracellular region",
            "GO:0005833": "hemoglobin complex",
            "GO:0044220": "host cell membrane",
            "GO:0005615": "extracellular space",
            "GO:0005741": "mitochondrial outer membrane",
            "GO:0005789": "endoplasmic reticulum membrane",
            "GO:0015629": "actin cytoskeleton",
            "GO:0005874": "microtubule",
        }
        return descriptions
    
    def predict(
        self,
        sequence: str,
        threshold: float = 0.5,
        top_k: Optional[int] = None,
        max_length: int = 512
    ) -> List[Dict]:
        """
        Predict GO terms for a single protein sequence.
        
        Args:
            sequence: Amino acid sequence
            threshold: Confidence threshold for predictions
            top_k: Return top K predictions regardless of threshold
            max_length: Maximum sequence length
        
        Returns:
            List of predicted GO terms with confidence scores
        """
        # Tokenize
        encoding = self.tokenizer(
            sequence,
            truncation=True,
            max_length=max_length,
            padding='max_length',
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        # Predict
        with torch.no_grad():
            if self.device.type == "cuda":
                with torch.autocast("cuda"):
                    outputs = self.model(input_ids, attention_mask)
            else:
                outputs = self.model(input_ids, attention_mask)
            scores = torch.sigmoid(outputs['logits']).squeeze(0).float().cpu().numpy()
        
        # Get predictions
        predictions = []
        for idx, score in enumerate(scores):
            if idx in self.idx_to_go:
                go_id = self.idx_to_go[idx]
                if score >= threshold or (top_k is not None):
                    predictions.append({
                        'go_id': go_id,
                        'score': float(score),
                        'description': self.go_descriptions.get(go_id, 'Unknown')
                    })
        
        # Sort by score
        predictions.sort(key=lambda x: x['score'], reverse=True)
        
        # Apply top_k if specified
        if top_k is not None:
            predictions = predictions[:top_k]
        else:
            predictions = [p for p in predictions if p['score'] >= threshold]
        
        return predictions
    
    def predict_batch(
        self,
        sequences: List[Tuple[str, str]],
        threshold: float = 0.5,
        top_k: Optional[int] = None,
        batch_size: int = 4,
        max_length: int = 512
    ) -> Dict[str, List[Dict]]:
        """
        Predict GO terms for multiple protein sequences.
        
        Args:
            sequences: List of (id, sequence) tuples
            threshold: Confidence threshold
            top_k: Return top K predictions
            batch_size: Batch size for inference
            max_length: Maximum sequence length
        
        Returns:
            Dictionary mapping protein IDs to predictions
        """
        results = {}
        
        for i in range(0, len(sequences), batch_size):
            batch = sequences[i:i + batch_size]
            
            # Tokenize batch
            seqs = [s[1] for s in batch]
            encodings = self.tokenizer(
                seqs,
                truncation=True,
                max_length=max_length,
                padding='max_length',
                return_tensors='pt'
            )
            
            input_ids = encodings['input_ids'].to(self.device)
            attention_mask = encodings['attention_mask'].to(self.device)
            
            # Predict
            with torch.no_grad():
                if self.device.type == "cuda":
                    with torch.autocast("cuda"):
                        outputs = self.model(input_ids, attention_mask)
                else:
                    outputs = self.model(input_ids, attention_mask)
                scores = torch.sigmoid(outputs['logits']).float().cpu().numpy()
            
            # Process each prediction
            for j, (protein_id, _) in enumerate(batch):
                predictions = []
                for idx, score in enumerate(scores[j]):
                    if idx in self.idx_to_go:
                        go_id = self.idx_to_go[idx]
                        if score >= threshold or (top_k is not None):
                            predictions.append({
                                'go_id': go_id,
                                'score': float(score),
                                'description': self.go_descriptions.get(go_id, 'Unknown')
                            })
                
                predictions.sort(key=lambda x: x['score'], reverse=True)
                
                if top_k is not None:
                    predictions = predictions[:top_k]
                else:
                    predictions = [p for p in predictions if p['score'] >= threshold]
                
                results[protein_id] = predictions
        
        return results
    
    def predict_fasta(
        self,
        fasta_file: str,
        output_file: str,
        threshold: float = 0.5,
        top_k: Optional[int] = 10,
        output_format: str = 'tsv'
    ):
        """
        Predict GO terms for proteins in a FASTA file.
        
        Args:
            fasta_file: Path to input FASTA file
            output_file: Path to output file
            threshold: Confidence threshold
            top_k: Number of top predictions per protein
            output_format: 'tsv' or 'json'
        """
        # Load sequences
        sequences = []
        for record in SeqIO.parse(fasta_file, "fasta"):
            protein_id = record.id.split()[0]
            sequences.append((protein_id, str(record.seq)))
        
        print(f"Loaded {len(sequences)} sequences from {fasta_file}")
        
        # Predict
        results = self.predict_batch(sequences, threshold, top_k)
        
        # Save results
        if output_format == 'json':
            with open(output_file, 'w') as f:
                json.dump(results, f, indent=2)
        else:  # TSV
            rows = []
            for protein_id, predictions in results.items():
                for pred in predictions:
                    rows.append({
                        'protein_id': protein_id,
                        'go_id': pred['go_id'],
                        'score': pred['score'],
                        'description': pred['description']
                    })
            
            df = pd.DataFrame(rows)
            df.to_csv(output_file, sep='\t', index=False)
        
        print(f"Results saved to {output_file}")


def print_predictions(predictions: List[Dict], protein_id: str = ""):
    """Pretty print predictions."""
    print(f"\n{'=' * 60}")
    if protein_id:
        print(f"Predictions for: {protein_id}")
    print(f"{'=' * 60}")
    
    if not predictions:
        print("No predictions above threshold.")
        return
    
    # Group by ontology
    mf_preds = [p for p in predictions if p['go_id'].startswith('GO:000') and 
                'binding' in p['description'].lower() or 'activity' in p['description'].lower()]
    bp_preds = [p for p in predictions if 'process' in p['description'].lower() or 
                'pathway' in p['description'].lower()]
    cc_preds = [p for p in predictions if 'membrane' in p['description'].lower() or 
                'nucleus' in p['description'].lower() or 'cytoplasm' in p['description'].lower()]
    
    print(f"\n{'GO Term':<15} {'Score':>8}  {'Description':<40}")
    print("-" * 65)
    
    for pred in predictions:
        print(f"{pred['go_id']:<15} {pred['score']:>8.3f}  {pred['description'][:40]:<40}")


def main():
    parser = argparse.ArgumentParser(description="Predict protein functions")
    
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint")
    parser.add_argument("--model-type", type=str, default="simple",
                        choices=['simple', 'full', 'lora'])
    parser.add_argument("--model-name", type=str, 
                        default="facebook/esm2_t33_650M_UR50D")
    
    # Input options
    parser.add_argument("--sequence", type=str, help="Single sequence to predict")
    parser.add_argument("--fasta", type=str, help="FASTA file to predict")
    
    # Output options
    parser.add_argument("--output", type=str, help="Output file")
    parser.add_argument("--format", type=str, default="tsv", 
                        choices=['tsv', 'json'])
    parser.add_argument("--threshold", type=float, default=0.3,
                        help="Confidence threshold")
    parser.add_argument("--top-k", type=int, default=10,
                        help="Number of top predictions")
    
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = ProteinFunctionPredictor(
        checkpoint_path=args.checkpoint,
        model_type=args.model_type,
        model_name=args.model_name
    )
    
    if args.sequence:
        # Single sequence prediction
        predictions = predictor.predict(
            args.sequence,
            threshold=args.threshold,
            top_k=args.top_k
        )
        print_predictions(predictions)
        
    elif args.fasta:
        # FASTA file prediction
        output_file = args.output or args.fasta.replace('.fasta', '_predictions.tsv')
        predictor.predict_fasta(
            args.fasta,
            output_file,
            threshold=args.threshold,
            top_k=args.top_k,
            output_format=args.format
        )
    else:
        # Demo with example sequence
        print("\nDemo: Predicting function for Insulin (P01308)")
        insulin_seq = "MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN"
        
        predictions = predictor.predict(
            insulin_seq,
            threshold=args.threshold,
            top_k=args.top_k
        )
        print_predictions(predictions, "Insulin (P01308)")


if __name__ == "__main__":
    main()
