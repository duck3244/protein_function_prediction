#!/usr/bin/env python3
"""
ESM2-based Protein Function Prediction Model.
Optimized for RTX 4060 8GB with gradient checkpointing and mixed precision.
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig
from typing import Dict, Optional, Tuple


class ESM2ForProteinFunction(nn.Module):
    """
    ESM2-based model for multi-label protein function prediction.
    
    Architecture:
    - ESM2 backbone (frozen or fine-tuned)
    - Mean pooling over sequence
    - Classification head with dropout
    """
    
    def __init__(
        self,
        model_name: str = "facebook/esm2_t33_650M_UR50D",
        num_labels: int = 100,
        dropout: float = 0.1,
        freeze_backbone: bool = False,
        use_gradient_checkpointing: bool = True
    ):
        super().__init__()
        
        self.num_labels = num_labels
        
        # Load ESM2 model
        self.config = AutoConfig.from_pretrained(model_name)
        self.esm2 = AutoModel.from_pretrained(model_name)
        
        # Enable gradient checkpointing for memory efficiency
        if use_gradient_checkpointing:
            self.esm2.gradient_checkpointing_enable()
        
        # Freeze backbone if specified
        if freeze_backbone:
            for param in self.esm2.parameters():
                param.requires_grad = False
        
        # Classification head
        hidden_size = self.config.hidden_size  # 1280 for 650M model
        
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_labels)
        )
        
        # Loss function
        self.loss_fn = nn.BCEWithLogitsLoss()
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            input_ids: Token IDs [batch_size, seq_length]
            attention_mask: Attention mask [batch_size, seq_length]
            labels: Multi-hot labels [batch_size, num_labels]
        
        Returns:
            Dictionary with logits and optional loss
        """
        # Get ESM2 embeddings
        outputs = self.esm2(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Mean pooling (excluding padding tokens)
        last_hidden_state = outputs.last_hidden_state  # [batch, seq, hidden]
        mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        pooled_output = sum_embeddings / sum_mask  # [batch, hidden]
        
        # Classification
        logits = self.classifier(pooled_output)  # [batch, num_labels]
        
        result = {'logits': logits}
        
        if labels is not None:
            loss = self.loss_fn(logits, labels)
            result['loss'] = loss
        
        return result
    
    def predict(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        threshold: float = 0.5
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict GO terms with confidence scores.
        
        Returns:
            predictions: Binary predictions [batch, num_labels]
            scores: Probability scores [batch, num_labels]
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)
            scores = torch.sigmoid(outputs['logits'])
            predictions = (scores > threshold).float()
        return predictions, scores


class ESM2LoRAForProteinFunction(nn.Module):
    """
    ESM2 with LoRA (Low-Rank Adaptation) for memory-efficient fine-tuning.
    Reduces trainable parameters significantly.
    """
    
    def __init__(
        self,
        model_name: str = "facebook/esm2_t33_650M_UR50D",
        num_labels: int = 100,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        target_modules: list = None
    ):
        super().__init__()
        
        self.num_labels = num_labels
        
        # Try to use PEFT for LoRA if available
        try:
            from peft import LoraConfig, get_peft_model
            
            self.esm2 = AutoModel.from_pretrained(model_name)
            
            if target_modules is None:
                target_modules = ["query", "key", "value"]
            
            lora_config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=target_modules,
                bias="none"
            )
            
            self.esm2 = get_peft_model(self.esm2, lora_config)
            self.use_lora = True
            
        except ImportError:
            print("PEFT not installed. Using standard fine-tuning.")
            self.esm2 = AutoModel.from_pretrained(model_name)
            self.esm2.gradient_checkpointing_enable()
            self.use_lora = False
        
        # Classification head
        hidden_size = self.esm2.config.hidden_size
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, num_labels)
        )
        
        self.loss_fn = nn.BCEWithLogitsLoss()
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """Forward pass."""
        outputs = self.esm2(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Mean pooling
        last_hidden_state = outputs.last_hidden_state
        mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        pooled_output = sum_embeddings / sum_mask
        
        logits = self.classifier(pooled_output)
        
        result = {'logits': logits}
        
        if labels is not None:
            loss = self.loss_fn(logits, labels)
            result['loss'] = loss
        
        return result
    
    def print_trainable_parameters(self):
        """Print number of trainable parameters."""
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        all_params = sum(p.numel() for p in self.parameters())
        print(f"Trainable parameters: {trainable_params:,} ({100 * trainable_params / all_params:.2f}%)")
        print(f"Total parameters: {all_params:,}")


class SimpleProteinClassifier(nn.Module):
    """
    Simple classifier using only ESM2 embeddings (no fine-tuning).
    Fastest option for quick experiments.
    """
    
    def __init__(
        self,
        model_name: str = "facebook/esm2_t33_650M_UR50D",
        num_labels: int = 100,
        hidden_dim: int = 512
    ):
        super().__init__()
        
        # Load ESM2 (frozen)
        self.esm2 = AutoModel.from_pretrained(model_name)
        for param in self.esm2.parameters():
            param.requires_grad = False
        
        hidden_size = self.esm2.config.hidden_size
        
        # MLP classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, num_labels)
        )
        
        self.loss_fn = nn.BCEWithLogitsLoss()
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """Forward pass with frozen ESM2."""
        with torch.no_grad():
            outputs = self.esm2(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
        
        # Mean pooling
        last_hidden_state = outputs.last_hidden_state
        mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        pooled_output = sum_embeddings / sum_mask
        
        logits = self.classifier(pooled_output)
        
        result = {'logits': logits}
        
        if labels is not None:
            loss = self.loss_fn(logits, labels)
            result['loss'] = loss
        
        return result


def get_model(
    model_type: str,
    model_name: str = "facebook/esm2_t33_650M_UR50D",
    num_labels: int = 100,
    **kwargs
) -> nn.Module:
    """
    Factory function to get the appropriate model.
    
    Args:
        model_type: One of 'full', 'lora', 'simple'
        model_name: Pretrained model name
        num_labels: Number of GO term labels
    
    Returns:
        Model instance
    """
    if model_type == 'full':
        return ESM2ForProteinFunction(
            model_name=model_name,
            num_labels=num_labels,
            **kwargs
        )
    elif model_type == 'lora':
        return ESM2LoRAForProteinFunction(
            model_name=model_name,
            num_labels=num_labels,
            **kwargs
        )
    elif model_type == 'simple':
        return SimpleProteinClassifier(
            model_name=model_name,
            num_labels=num_labels,
            **kwargs
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def test_model():
    """Test model implementations."""
    import sys
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Test with small inputs
    batch_size = 2
    seq_length = 128
    num_labels = 10
    
    # Create dummy inputs
    input_ids = torch.randint(0, 30, (batch_size, seq_length)).to(device)
    attention_mask = torch.ones(batch_size, seq_length).to(device)
    labels = torch.randint(0, 2, (batch_size, num_labels)).float().to(device)
    
    print("\nTesting SimpleProteinClassifier...")
    model = SimpleProteinClassifier(num_labels=num_labels).to(device)
    outputs = model(input_ids, attention_mask, labels)
    print(f"  Loss: {outputs['loss'].item():.4f}")
    print(f"  Logits shape: {outputs['logits'].shape}")
    
    # Check memory usage
    if torch.cuda.is_available():
        print(f"\nGPU Memory allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        print(f"GPU Memory cached: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
    
    print("\nModel test passed!")


if __name__ == "__main__":
    test_model()
