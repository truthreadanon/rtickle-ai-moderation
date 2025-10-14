"""Unit tests for data preprocessing module."""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock

from src.rtickle_ai_moderation.training.data_preprocessing import (
    DataPreprocessor, TrainingDataValidator, PreprocessingConfig
)


class TestPreprocessingConfig:
    """Test PreprocessingConfig dataclass."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = PreprocessingConfig()
        
        assert config.train_ratio == 0.7
        assert config.val_ratio == 0.15
        assert config.test_ratio == 0.15
        assert config.max_length == 512
        assert config.min_length == 10
        assert config.remove_urls is True
        assert config.remove_mentions is True
        assert config.remove_hashtags is False
        assert config.lowercase is True
        assert config.min_samples_per_class == 100
        assert config.max_samples_per_class == 10000
        assert config.balance_classes is True
        assert config.validate_schema is True
        assert config.remove_duplicates is True
        assert config.check_pii is True
    
    def test_custom_config(self):
        """Test custom configuration values."""
        config = PreprocessingConfig(
            train_ratio=0.8,
            val_ratio=0.1,
            test_ratio=0.1,
            max_length=256,
            min_length=5,
            remove_urls=False,
            remove_mentions=False,
            remove_hashtags=True,
            lowercase=False,
            min_samples_per_class=50,
            max_samples_per_class=5000,
            balance_classes=False,
            validate_schema=False,
            remove_duplicates=False,
            check_pii=False
        )
        
        assert config.train_ratio == 0.8
        assert config.val_ratio == 0.1
        assert config.test_ratio == 0.1
        assert config.max_length == 256
        assert config.min_length == 5
        assert config.remove_urls is False
        assert config.remove_mentions is False
        assert config.remove_hashtags is True
        assert config.lowercase is False
        assert config.min_samples_per_class == 50
        assert config.max_samples_per_class == 5000
        assert config.balance_classes is False
        assert config.validate_schema is False
        assert config.remove_duplicates is False
        assert config.check_pii is False


class TestTrainingDataValidator:
    """Test TrainingDataValidator class."""
    
    @pytest.fixture
    def config(self):
        return PreprocessingConfig(min_samples_per_class=1)  # Lower for testing
    
    @pytest.fixture
    def validator(self, config):
        return TrainingDataValidator(config)
    
    @pytest.fixture
    def valid_data(self):
        return pd.DataFrame({
            "content": [
                "This is a good post",
                "This is a bad post",
                "This needs manual review"
            ],
            "label": ["approved", "rejected", "manual_review"],
            "community_id": ["comm1", "comm2", "comm3"],
            "timestamp": ["2023-01-01", "2023-01-02", "2023-01-03"]
        })
    
    def test_validate_schema_valid_data(self, validator, valid_data):
        """Test schema validation with valid data."""
        is_valid, errors = validator.validate_schema(valid_data)
        
        assert is_valid is True
        assert len(errors) == 0
    
    def test_validate_schema_missing_fields(self, validator):
        """Test schema validation with missing fields."""
        data = pd.DataFrame({
            "content": ["test"],
            "label": ["approved"]
            # Missing community_id and timestamp
        })
        
        is_valid, errors = validator.validate_schema(data)
        
        assert is_valid is False
        assert "Missing required fields" in errors[0]
        assert "community_id" in errors[0]
        assert "timestamp" in errors[0]
    
    def test_validate_schema_null_values(self, validator):
        """Test schema validation with null values."""
        data = pd.DataFrame({
            "content": ["test", None, "test2"],
            "label": ["approved", "rejected", None],
            "community_id": ["comm1", "comm2", "comm3"],
            "timestamp": ["2023-01-01", "2023-01-02", "2023-01-03"]
        })
        
        is_valid, errors = validator.validate_schema(data)
        
        assert is_valid is False
        assert any("null values" in error for error in errors)
    
    def test_validate_schema_invalid_labels(self, validator):
        """Test schema validation with invalid labels."""
        data = pd.DataFrame({
            "content": ["test1", "test2", "test3"],
            "label": ["approved", "invalid_label", "rejected"],
            "community_id": ["comm1", "comm2", "comm3"],
            "timestamp": ["2023-01-01", "2023-01-02", "2023-01-03"]
        })
        
        is_valid, errors = validator.validate_schema(data)
        
        assert is_valid is False
        assert "Invalid labels found" in errors[0]
        assert "invalid_label" in errors[0]
    
    def test_validate_content_quality_valid(self, validator, valid_data):
        """Test content quality validation with valid data."""
        is_valid, errors = validator.validate_content_quality(valid_data)
        
        assert is_valid is True
        assert len(errors) == 0
    
    def test_validate_content_quality_too_short(self, validator):
        """Test content quality validation with content too short."""
        data = pd.DataFrame({
            "content": ["short", "This is a longer post", "x"],
            "label": ["approved", "rejected", "manual_review"],
            "community_id": ["comm1", "comm2", "comm3"],
            "timestamp": ["2023-01-01", "2023-01-02", "2023-01-03"]
        })
        
        is_valid, errors = validator.validate_content_quality(data)
        
        assert is_valid is False
        assert any("shorter than" in error for error in errors)
    
    def test_validate_content_quality_too_long(self, validator):
        """Test content quality validation with content too long."""
        long_content = "x" * 600  # Longer than max_length (512)
        data = pd.DataFrame({
            "content": ["normal post", long_content, "another post"],
            "label": ["approved", "rejected", "manual_review"],
            "community_id": ["comm1", "comm2", "comm3"],
            "timestamp": ["2023-01-01", "2023-01-02", "2023-01-03"]
        })
        
        is_valid, errors = validator.validate_content_quality(data)
        
        assert is_valid is False
        assert any("longer than" in error for error in errors)
    
    def test_validate_content_quality_empty(self, validator):
        """Test content quality validation with empty content."""
        data = pd.DataFrame({
            "content": ["normal post", "", "   ", "another post"],
            "label": ["approved", "rejected", "manual_review", "approved"],
            "community_id": ["comm1", "comm2", "comm3", "comm4"],
            "timestamp": ["2023-01-01", "2023-01-02", "2023-01-03", "2023-01-04"]
        })
        
        is_valid, errors = validator.validate_content_quality(data)
        
        assert is_valid is False
        assert any("empty content" in error for error in errors)
    
    def test_validate_class_balance_valid(self, validator, valid_data):
        """Test class balance validation with valid data."""
        is_valid, errors = validator.validate_class_balance(valid_data)
        
        assert is_valid is True
        assert len(errors) == 0
    
    def test_validate_class_balance_insufficient_samples(self, validator):
        """Test class balance validation with insufficient samples."""
        data = pd.DataFrame({
            "content": ["approved post"] * 50,  # Only 50 samples
            "label": ["approved"] * 50,
            "community_id": ["comm1"] * 50,
            "timestamp": ["2023-01-01"] * 50
        })
        
        is_valid, errors = validator.validate_class_balance(data)
        
        assert is_valid is False
        assert any("only 50 samples" in error for error in errors)
    
    def test_validate_all_valid(self, validator, valid_data):
        """Test complete validation with valid data."""
        is_valid, errors = validator.validate_all(valid_data)
        
        assert is_valid is True
        assert len(errors) == 0
    
    def test_validate_all_invalid(self, validator):
        """Test complete validation with invalid data."""
        data = pd.DataFrame({
            "content": ["short"],  # Too short
            "label": ["invalid"],  # Invalid label
            "community_id": [None],  # Null value
            "timestamp": ["2023-01-01"]
        })
        
        is_valid, errors = validator.validate_all(data)
        
        assert is_valid is False
        assert len(errors) > 0


class TestDataPreprocessor:
    """Test DataPreprocessor class."""
    
    @pytest.fixture
    def config(self):
        return PreprocessingConfig(
            train_ratio=0.6,
            val_ratio=0.2,
            test_ratio=0.2,
            min_samples_per_class=1,  # Lower for testing
            max_samples_per_class=1000,
            validate_schema=False  # Disable for testing
        )
    
    @pytest.fixture
    def preprocessor(self, config):
        return DataPreprocessor(config)
    
    @pytest.fixture
    def sample_data(self):
        return pd.DataFrame({
            "content": [
                "This is a good post with @mention and https://example.com",
                "This is a bad post with #hashtag",
                "This needs manual review",
                "Another approved post",
                "Another rejected post",
                "Another manual review post"
            ],
            "label": ["approved", "rejected", "manual_review", "approved", "rejected", "manual_review"],
            "community_id": ["comm1", "comm2", "comm3", "comm1", "comm2", "comm3"],
            "timestamp": ["2023-01-01", "2023-01-02", "2023-01-03", "2023-01-04", "2023-01-05", "2023-01-06"]
        })
    
    def test_clean_text_default(self, preprocessor):
        """Test text cleaning with default settings."""
        text = "This is a post with @mention and https://example.com and #hashtag"
        cleaned = preprocessor.clean_text(text)
        
        assert "@mention" not in cleaned
        assert "https://example.com" not in cleaned
        assert "#hashtag" in cleaned  # Hashtags not removed by default
        assert cleaned.islower()
    
    def test_clean_text_custom_settings(self):
        """Test text cleaning with custom settings."""
        config = PreprocessingConfig(
            remove_urls=False,
            remove_mentions=False,
            remove_hashtags=True,
            lowercase=False
        )
        preprocessor = DataPreprocessor(config)
        
        text = "This is a post with @mention and https://example.com and #hashtag"
        cleaned = preprocessor.clean_text(text)
        
        assert "@mention" in cleaned
        assert "https://example.com" in cleaned
        assert "#hashtag" not in cleaned
        assert not cleaned.islower()
    
    def test_clean_text_edge_cases(self, preprocessor):
        """Test text cleaning with edge cases."""
        # Empty string
        assert preprocessor.clean_text("") == ""
        
        # None input
        assert preprocessor.clean_text(None) == ""
        
        # Non-string input
        assert preprocessor.clean_text(123) == ""
        
        # Only whitespace
        assert preprocessor.clean_text("   \n\t   ") == ""
    
    def test_preprocess_text_list(self, preprocessor):
        """Test preprocessing a list of texts."""
        texts = [
            "Post with @mention",
            "Post with https://example.com",
            "Normal post"
        ]
        
        processed = preprocessor.preprocess_text(texts)
        
        assert len(processed) == 3
        assert "@mention" not in processed[0]
        assert "https://example.com" not in processed[1]
        assert processed[2] == "normal post"
    
    def test_filter_by_length(self, preprocessor, sample_data):
        """Test filtering data by content length."""
        # Add some short and long content
        sample_data.loc[len(sample_data)] = ["short", "approved", "comm1", "2023-01-07"]
        sample_data.loc[len(sample_data)] = ["x" * 600, "rejected", "comm2", "2023-01-08"]
        
        filtered = preprocessor.filter_by_length(sample_data)
        
        assert len(filtered) < len(sample_data)
        assert all(len(content) >= preprocessor.config.min_length for content in filtered["content"])
        assert all(len(content) <= preprocessor.config.max_length for content in filtered["content"])
    
    def test_remove_duplicates(self, preprocessor, sample_data):
        """Test removing duplicate samples."""
        # Add duplicates
        sample_data.loc[len(sample_data)] = sample_data.iloc[0]
        sample_data.loc[len(sample_data)] = sample_data.iloc[1]
        
        deduplicated = preprocessor.remove_duplicates(sample_data)
        
        assert len(deduplicated) == len(sample_data) - 2
        assert not deduplicated["content"].duplicated().any()
    
    def test_remove_duplicates_disabled(self):
        """Test that duplicates are not removed when disabled."""
        config = PreprocessingConfig(remove_duplicates=False)
        preprocessor = DataPreprocessor(config)
        
        data = pd.DataFrame({
            "content": ["duplicate", "duplicate", "unique"],
            "label": ["approved", "approved", "rejected"],
            "community_id": ["comm1", "comm1", "comm2"],
            "timestamp": ["2023-01-01", "2023-01-02", "2023-01-03"]
        })
        
        result = preprocessor.remove_duplicates(data)
        
        assert len(result) == len(data)  # No duplicates removed
    
    def test_balance_classes(self, preprocessor, sample_data):
        """Test class balancing."""
        # Create imbalanced data
        imbalanced_data = pd.DataFrame({
            "content": ["approved"] * 10 + ["rejected"] * 5 + ["manual_review"] * 2,
            "label": ["approved"] * 10 + ["rejected"] * 5 + ["manual_review"] * 2,
            "community_id": ["comm1"] * 17,
            "timestamp": [f"2023-01-{i:02d}" for i in range(1, 18)]
        })
        
        balanced = preprocessor.balance_classes(imbalanced_data)
        
        # Should be balanced to the minimum class size
        label_counts = balanced["label"].value_counts()
        assert len(set(label_counts.values)) == 1  # All classes have same count
    
    def test_balance_classes_disabled(self):
        """Test that classes are not balanced when disabled."""
        config = PreprocessingConfig(balance_classes=False)
        preprocessor = DataPreprocessor(config)
        
        imbalanced_data = pd.DataFrame({
            "content": ["approved"] * 10 + ["rejected"] * 5,
            "label": ["approved"] * 10 + ["rejected"] * 5,
            "community_id": ["comm1"] * 15,
            "timestamp": [f"2023-01-{i:02d}" for i in range(1, 16)]
        })
        
        result = preprocessor.balance_classes(imbalanced_data)
        
        assert len(result) == len(imbalanced_data)  # No balancing applied
    
    def test_split_data(self, preprocessor, sample_data):
        """Test data splitting."""
        train_data, val_data, test_data = preprocessor.split_data(sample_data)
        
        # Check proportions are approximately correct
        total = len(sample_data)
        assert abs(len(train_data) / total - 0.6) < 0.1
        assert abs(len(val_data) / total - 0.2) < 0.1
        assert abs(len(test_data) / total - 0.2) < 0.1
        
        # Check all data is used
        assert len(train_data) + len(val_data) + len(test_data) == total
        
        # Check stratification (each split should have all classes)
        assert set(train_data["label"].unique()) == set(sample_data["label"].unique())
        assert set(val_data["label"].unique()) == set(sample_data["label"].unique())
        assert set(test_data["label"].unique()) == set(sample_data["label"].unique())
    
    def test_encode_labels(self, preprocessor, sample_data):
        """Test label encoding."""
        encoded_data = preprocessor.encode_labels(sample_data)
        
        assert "label_encoded" in encoded_data.columns
        assert encoded_data["label_encoded"].dtype == "int64"
        assert set(encoded_data["label_encoded"].unique()) == {0, 1, 2}
        assert hasattr(preprocessor, "label_mapping")
        assert len(preprocessor.label_mapping) == 3
    
    def test_compute_class_weights(self, preprocessor, sample_data):
        """Test class weight computation."""
        encoded_data = preprocessor.encode_labels(sample_data)
        weights = preprocessor.compute_class_weights(encoded_data)
        
        assert isinstance(weights, dict)
        assert len(weights) == 3
        assert all(isinstance(w, float) for w in weights.values())
        assert all(w > 0 for w in weights.values())
    
    def test_preprocess_complete_pipeline(self, preprocessor, sample_data):
        """Test complete preprocessing pipeline."""
        train_data, val_data, test_data, metadata = preprocessor.preprocess(sample_data)
        
        # Check data splits
        assert len(train_data) > 0
        assert len(val_data) > 0
        assert len(test_data) > 0
        assert len(train_data) + len(val_data) + len(test_data) <= len(sample_data)
        
        # Check metadata
        assert "total_samples" in metadata
        assert "train_samples" in metadata
        assert "val_samples" in metadata
        assert "test_samples" in metadata
        assert "label_mapping" in metadata
        assert "class_weights" in metadata
        assert "config" in metadata
        
        # Check label encoding
        assert "label_encoded" in train_data.columns
        assert "label_encoded" in val_data.columns
        assert "label_encoded" in test_data.columns
    
    def test_save_and_load_preprocessed_data(self, preprocessor, sample_data, tmp_path):
        """Test saving and loading preprocessed data."""
        train_data, val_data, test_data, metadata = preprocessor.preprocess(sample_data)
        
        # Save data
        output_dir = str(tmp_path / "preprocessed")
        preprocessor.save_preprocessed_data(train_data, val_data, test_data, metadata, output_dir)
        
        # Load data
        loaded_train, loaded_val, loaded_test, loaded_metadata = preprocessor.load_preprocessed_data(output_dir)
        
        # Verify loaded data matches original
        pd.testing.assert_frame_equal(train_data, loaded_train)
        pd.testing.assert_frame_equal(val_data, loaded_val)
        pd.testing.assert_frame_equal(test_data, loaded_test)
        assert metadata == loaded_metadata
