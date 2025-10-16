"""Model training for AI moderation using BERT."""

import json
import logging
import os
from typing import Dict, Any, Optional, Tuple, List
from dataclasses import dataclass, asdict
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoTokenizer, AutoModel, AutoConfig,
    TrainingArguments, Trainer, EarlyStoppingCallback
)
from transformers.modeling_outputs import SequenceClassifierOutput
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Configuration for model training."""
    
    # Model configuration
    model_name: str = "bert-base-uncased"
    num_labels: int = 3
    max_length: int = 512
    
    # Training configuration
    batch_size: int = 16
    learning_rate: float = 2e-5
    num_epochs: int = 3
    warmup_steps: int = 500
    weight_decay: float = 0.01
    
    # Optimization
    gradient_accumulation_steps: int = 1
    fp16: bool = True
    dataloader_num_workers: int = 4
    
    # Early stopping
    early_stopping_patience: int = 3
    early_stopping_threshold: float = 0.001
    
    # Evaluation
    eval_steps: int = 500
    save_steps: int = 500
    logging_steps: int = 100
    
    # Output
    output_dir: str = "./model_output"
    save_total_limit: int = 3
    
    # Class weights
    use_class_weights: bool = True


class ModerationDataset(Dataset):
    """Dataset class for moderation training data."""
    
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int = 512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        # Tokenize text
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels": torch.tensor(label, dtype=torch.long)
        }


class ModerationBERTModel(nn.Module):
    """BERT-based model for content moderation."""
    
    def __init__(self, model_name: str, num_labels: int, dropout_rate: float = 0.1):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.config.num_labels = num_labels
        self.config.hidden_dropout_prob = dropout_rate
        
        self.bert = AutoModel.from_pretrained(model_name, config=self.config)
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(self.config.hidden_size, num_labels)
        
    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.pooler_output
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.config.num_labels), labels.view(-1))
            
        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions
        )


class ModelTrainer:
    """Trainer for AI moderation models."""
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.tokenizer = None
        self.model = None
        self.trainer = None
        
    def setup_tokenizer(self):
        """Setup tokenizer for the model."""
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
        logger.info(f"Tokenizer loaded: {self.config.model_name}")
        
    def setup_model(self, class_weights: Optional[Dict[int, float]] = None):
        """Setup model for training."""
        self.model = ModerationBERTModel(
            model_name=self.config.model_name,
            num_labels=self.config.num_labels
        )
        
        # Apply class weights if provided
        if class_weights and self.config.use_class_weights:
            weight_tensor = torch.tensor([class_weights[i] for i in range(self.config.num_labels)])
            self.model.classifier.weight.data = self.model.classifier.weight.data * weight_tensor.unsqueeze(1)
            logger.info(f"Applied class weights: {class_weights}")
            
        logger.info(f"Model initialized: {self.config.model_name}")
        
    def create_datasets(self, train_data, val_data, test_data):
        """Create PyTorch datasets."""
        train_dataset = ModerationDataset(
            texts=train_data["content"].tolist(),
            labels=train_data["label_encoded"].tolist(),
            tokenizer=self.tokenizer,
            max_length=self.config.max_length
        )
        
        val_dataset = ModerationDataset(
            texts=val_data["content"].tolist(),
            labels=val_data["label_encoded"].tolist(),
            tokenizer=self.tokenizer,
            max_length=self.config.max_length
        )
        
        test_dataset = ModerationDataset(
            texts=test_data["content"].tolist(),
            labels=test_data["label_encoded"].tolist(),
            tokenizer=self.tokenizer,
            max_length=self.config.max_length
        )
        
        return train_dataset, val_dataset, test_dataset
    
    def compute_metrics(self, eval_pred):
        """Compute evaluation metrics."""
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        
        accuracy = accuracy_score(labels, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average="weighted")
        
        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1
        }
    
    def setup_training_args(self, train_dataset_size: int):
        """Setup training arguments."""
        total_steps = (train_dataset_size // self.config.batch_size) * self.config.num_epochs
        
        training_args = TrainingArguments(
            output_dir=self.config.output_dir,
            num_train_epochs=self.config.num_epochs,
            per_device_train_batch_size=self.config.batch_size,
            per_device_eval_batch_size=self.config.batch_size,
            warmup_steps=self.config.warmup_steps,
            weight_decay=self.config.weight_decay,
            learning_rate=self.config.learning_rate,
            logging_dir=f"{self.config.output_dir}/logs",
            logging_steps=self.config.logging_steps,
            evaluation_strategy="steps",
            eval_steps=self.config.eval_steps,
            save_strategy="steps",
            save_steps=self.config.save_steps,
            save_total_limit=self.config.save_total_limit,
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            fp16=self.config.fp16,
            dataloader_num_workers=self.config.dataloader_num_workers,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            report_to=None,  # Disable wandb/tensorboard
        )
        
        return training_args
    
    def train(self, train_data, val_data, test_data, class_weights: Optional[Dict[int, float]] = None):
        """Train the model."""
        logger.info("Starting model training")
        
        # Setup components
        self.setup_tokenizer()
        self.setup_model(class_weights)
        
        # Create datasets
        train_dataset, val_dataset, test_dataset = self.create_datasets(train_data, val_data, test_data)
        
        # Setup training arguments
        training_args = self.setup_training_args(len(train_dataset))
        
        # Setup trainer
        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            compute_metrics=self.compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=self.config.early_stopping_patience)]
        )
        
        # Train model
        logger.info("Training started")
        train_result = self.trainer.train()
        
        # Save model
        self.trainer.save_model()
        self.tokenizer.save_pretrained(self.config.output_dir)
        
        # Evaluate on test set
        test_results = self.trainer.evaluate(test_dataset)
        
        # Save training results
        results = {
            "train_loss": train_result.training_loss,
            "test_metrics": test_results,
            "config": asdict(self.config)
        }
        
        with open(f"{self.config.output_dir}/training_results.json", "w") as f:
            json.dump(results, f, indent=2, default=str)
            
        logger.info(f"Training completed. Results: {results}")
        
        return results
    
    def predict(self, texts: List[str]) -> Tuple[List[int], List[float]]:
        """Make predictions on new texts."""
        if self.model is None or self.tokenizer is None:
            raise ValueError("Model not trained or loaded")
            
        self.model.eval()
        predictions = []
        probabilities = []
        
        with torch.no_grad():
            for text in texts:
                encoding = self.tokenizer(
                    text,
                    truncation=True,
                    padding="max_length",
                    max_length=self.config.max_length,
                    return_tensors="pt"
                )
                
                outputs = self.model(**encoding)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=-1)
                
                pred = torch.argmax(logits, dim=-1).item()
                prob = torch.max(probs, dim=-1)[0].item()
                
                predictions.append(pred)
                probabilities.append(prob)
                
        return predictions, probabilities
    
    def save_model(self, model_path: str):
        """Save trained model."""
        if self.model is None or self.tokenizer is None:
            raise ValueError("Model not trained or loaded")
            
        model_path = Path(model_path)
        model_path.mkdir(parents=True, exist_ok=True)
        
        # Save model and tokenizer
        self.model.save_pretrained(model_path)
        self.tokenizer.save_pretrained(model_path)
        
        # Save config
        with open(model_path / "training_config.json", "w") as f:
            json.dump(asdict(self.config), f, indent=2)
            
        logger.info(f"Model saved to {model_path}")
        
    def load_model(self, model_path: str):
        """Load trained model."""
        model_path = Path(model_path)
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        # Load model
        self.model = ModerationBERTModel.from_pretrained(model_path)
        
        # Load config
        with open(model_path / "training_config.json", "r") as f:
            config_dict = json.load(f)
            self.config = TrainingConfig(**config_dict)
            
        logger.info(f"Model loaded from {model_path}")
        
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        if self.model is None:
            return {"status": "not_initialized"}
            
        return {
            "model_name": self.config.model_name,
            "num_labels": self.config.num_labels,
            "max_length": self.config.max_length,
            "parameters": sum(p.numel() for p in self.model.parameters()),
            "trainable_parameters": sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        }
