"""Data preprocessing for AI moderation training."""

import json
import logging
import re
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

logger = logging.getLogger(__name__)


@dataclass
class PreprocessingConfig:
    """Configuration for data preprocessing."""
    
    # Data splitting
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    
    # Text preprocessing
    max_length: int = 512
    min_length: int = 10
    remove_urls: bool = True
    remove_mentions: bool = True
    remove_hashtags: bool = False
    lowercase: bool = True
    
    # Data quality
    min_samples_per_class: int = 100
    max_samples_per_class: int = 10000
    balance_classes: bool = True
    
    # Validation
    validate_schema: bool = True
    remove_duplicates: bool = True
    check_pii: bool = True


class TrainingDataValidator:
    """Validates training data quality and schema."""
    
    def __init__(self, config: PreprocessingConfig):
        self.config = config
        self.required_fields = ["content", "label", "community_id", "timestamp"]
        self.valid_labels = ["approved", "rejected", "manual_review"]
        
    def validate_schema(self, data: pd.DataFrame) -> Tuple[bool, List[str]]:
        """Validate data schema and return validation results."""
        errors = []
        
        # Check required fields
        missing_fields = set(self.required_fields) - set(data.columns)
        if missing_fields:
            errors.append(f"Missing required fields: {missing_fields}")
            
        # Check data types
        if "content" in data.columns and not data["content"].dtype == "object":
            errors.append("Content field must be string type")
            
        if "label" in data.columns and not data["label"].dtype == "object":
            errors.append("Label field must be string type")
            
        # Check for null values
        null_counts = data.isnull().sum()
        for field, count in null_counts.items():
            if count > 0:
                errors.append(f"Field '{field}' has {count} null values")
                
        # Check label values
        if "label" in data.columns:
            invalid_labels = set(data["label"].unique()) - set(self.valid_labels)
            if invalid_labels:
                errors.append(f"Invalid labels found: {invalid_labels}")
                
        return len(errors) == 0, errors
    
    def validate_content_quality(self, data: pd.DataFrame) -> Tuple[bool, List[str]]:
        """Validate content quality and return validation results."""
        errors = []
        
        if "content" not in data.columns:
            return False, ["Content field not found"]
            
        # Check content length
        content_lengths = data["content"].str.len()
        too_short = (content_lengths < self.config.min_length).sum()
        too_long = (content_lengths > self.config.max_length).sum()
        
        if too_short > 0:
            errors.append(f"{too_short} samples have content shorter than {self.config.min_length} characters")
            
        if too_long > 0:
            errors.append(f"{too_long} samples have content longer than {self.config.max_length} characters")
            
        # Check for empty content
        empty_content = data["content"].str.strip().eq("").sum()
        if empty_content > 0:
            errors.append(f"{empty_content} samples have empty content")
            
        return len(errors) == 0, errors
    
    def validate_class_balance(self, data: pd.DataFrame) -> Tuple[bool, List[str]]:
        """Validate class balance and return validation results."""
        errors = []
        
        if "label" not in data.columns:
            return False, ["Label field not found"]
            
        label_counts = data["label"].value_counts()
        
        # Check minimum samples per class
        for label, count in label_counts.items():
            if count < self.config.min_samples_per_class:
                errors.append(f"Class '{label}' has only {count} samples (minimum: {self.config.min_samples_per_class})")
                
        return len(errors) == 0, errors
    
    def validate_all(self, data: pd.DataFrame) -> Tuple[bool, List[str]]:
        """Run all validation checks."""
        all_errors = []
        
        # Schema validation
        if self.config.validate_schema:
            is_valid, errors = self.validate_schema(data)
            if not is_valid:
                all_errors.extend(errors)
                
        # Content quality validation
        is_valid, errors = self.validate_content_quality(data)
        if not is_valid:
            all_errors.extend(errors)
            
        # Class balance validation
        is_valid, errors = self.validate_class_balance(data)
        if not is_valid:
            all_errors.extend(errors)
            
        return len(all_errors) == 0, all_errors


class DataPreprocessor:
    """Preprocesses training data for AI moderation models."""
    
    def __init__(self, config: PreprocessingConfig):
        self.config = config
        self.validator = TrainingDataValidator(config)
        self.label_encoder = LabelEncoder()
        
    def clean_text(self, text: str) -> str:
        """Clean and normalize text content."""
        if not isinstance(text, str):
            return ""
            
        # Remove URLs
        if self.config.remove_urls:
            text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
            
        # Remove mentions
        if self.config.remove_mentions:
            text = re.sub(r'@\w+', '', text)
            
        # Remove hashtags
        if self.config.remove_hashtags:
            text = re.sub(r'#\w+', '', text)
            
        # Convert to lowercase
        if self.config.lowercase:
            text = text.lower()
            
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def preprocess_text(self, texts: List[str]) -> List[str]:
        """Preprocess a list of text samples."""
        return [self.clean_text(text) for text in texts]
    
    def filter_by_length(self, data: pd.DataFrame) -> pd.DataFrame:
        """Filter data by content length."""
        if "content" not in data.columns:
            return data
            
        content_lengths = data["content"].str.len()
        mask = (content_lengths >= self.config.min_length) & (content_lengths <= self.config.max_length)
        
        filtered_data = data[mask].copy()
        logger.info(f"Filtered {len(data) - len(filtered_data)} samples by length")
        
        return filtered_data
    
    def remove_duplicates(self, data: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicate samples."""
        if not self.config.remove_duplicates:
            return data
            
        initial_count = len(data)
        deduplicated_data = data.drop_duplicates(subset=["content"], keep="first")
        removed_count = initial_count - len(deduplicated_data)
        
        logger.info(f"Removed {removed_count} duplicate samples")
        return deduplicated_data
    
    def balance_classes(self, data: pd.DataFrame) -> pd.DataFrame:
        """Balance classes by sampling."""
        if not self.config.balance_classes or "label" not in data.columns:
            return data
            
        label_counts = data["label"].value_counts()
        min_count = min(label_counts.min(), self.config.max_samples_per_class)
        
        balanced_data = []
        for label in label_counts.index:
            label_data = data[data["label"] == label]
            if len(label_data) > min_count:
                # Sample down to min_count
                sampled_data = label_data.sample(n=min_count, random_state=42)
            else:
                sampled_data = label_data
            balanced_data.append(sampled_data)
            
        result = pd.concat(balanced_data, ignore_index=True)
        logger.info(f"Balanced classes: {result['label'].value_counts().to_dict()}")
        
        return result
    
    def split_data(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split data into train, validation, and test sets."""
        if "label" not in data.columns:
            raise ValueError("Label column not found for stratified splitting")
            
        # First split: train vs (val + test)
        train_data, temp_data = train_test_split(
            data,
            test_size=(self.config.val_ratio + self.config.test_ratio),
            random_state=42,
            stratify=data["label"]
        )
        
        # Second split: val vs test
        val_ratio_adjusted = self.config.val_ratio / (self.config.val_ratio + self.config.test_ratio)
        val_data, test_data = train_test_split(
            temp_data,
            test_size=(1 - val_ratio_adjusted),
            random_state=42,
            stratify=temp_data["label"]
        )
        
        logger.info(f"Data split - Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")
        
        return train_data, val_data, test_data
    
    def encode_labels(self, data: pd.DataFrame) -> pd.DataFrame:
        """Encode string labels to integers."""
        if "label" not in data.columns:
            return data
            
        data = data.copy()
        data["label_encoded"] = self.label_encoder.fit_transform(data["label"])
        
        # Store label mapping
        self.label_mapping = dict(zip(
            self.label_encoder.classes_,
            self.label_encoder.transform(self.label_encoder.classes_)
        ))
        
        logger.info(f"Label mapping: {self.label_mapping}")
        return data
    
    def compute_class_weights(self, data: pd.DataFrame) -> Dict[int, float]:
        """Compute class weights for imbalanced datasets."""
        if "label_encoded" not in data.columns:
            raise ValueError("Labels must be encoded before computing class weights")
            
        class_weights = compute_class_weight(
            "balanced",
            classes=np.unique(data["label_encoded"]),
            y=data["label_encoded"]
        )
        
        weight_dict = dict(zip(np.unique(data["label_encoded"]), class_weights))
        logger.info(f"Class weights: {weight_dict}")
        
        return weight_dict
    
    def preprocess(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
        """Complete preprocessing pipeline."""
        logger.info(f"Starting preprocessing with {len(data)} samples")
        
        # Validate data
        is_valid, errors = self.validator.validate_all(data)
        if not is_valid:
            logger.warning(f"Data validation issues: {errors}")
            # Continue with warnings for now
        
        # Clean text
        if "content" in data.columns:
            data = data.copy()
            data["content"] = self.preprocess_text(data["content"].tolist())
        
        # Filter by length
        data = self.filter_by_length(data)
        
        # Remove duplicates
        data = self.remove_duplicates(data)
        
        # Balance classes
        data = self.balance_classes(data)
        
        # Encode labels
        data = self.encode_labels(data)
        
        # Split data
        train_data, val_data, test_data = self.split_data(data)
        
        # Compute class weights
        class_weights = self.compute_class_weights(train_data)
        
        # Prepare metadata
        metadata = {
            "total_samples": len(data),
            "train_samples": len(train_data),
            "val_samples": len(val_data),
            "test_samples": len(test_data),
            "label_mapping": self.label_mapping,
            "class_weights": class_weights,
            "config": self.config.__dict__
        }
        
        logger.info(f"Preprocessing completed. Metadata: {metadata}")
        
        return train_data, val_data, test_data, metadata
    
    def save_preprocessed_data(self, train_data: pd.DataFrame, val_data: pd.DataFrame, 
                             test_data: pd.DataFrame, metadata: Dict[str, Any], 
                             output_dir: str) -> None:
        """Save preprocessed data to files."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save datasets
        train_data.to_csv(output_path / "train.csv", index=False)
        val_data.to_csv(output_path / "val.csv", index=False)
        test_data.to_csv(output_path / "test.csv", index=False)
        
        # Save metadata
        with open(output_path / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2, default=str)
            
        logger.info(f"Preprocessed data saved to {output_dir}")
    
    def load_preprocessed_data(self, data_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
        """Load preprocessed data from files."""
        data_path = Path(data_dir)
        
        # Load datasets
        train_data = pd.read_csv(data_path / "train.csv")
        val_data = pd.read_csv(data_path / "val.csv")
        test_data = pd.read_csv(data_path / "test.csv")
        
        # Load metadata
        with open(data_path / "metadata.json", "r") as f:
            metadata = json.load(f)
            
        logger.info(f"Preprocessed data loaded from {data_dir}")
        
        return train_data, val_data, test_data, metadata
