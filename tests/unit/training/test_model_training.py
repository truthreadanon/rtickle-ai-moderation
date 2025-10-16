"""Unit tests for model training module."""

import pytest
import torch
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock, Mock
from pathlib import Path

from src.rtickle_ai_moderation.training.model_training import (
    ModelTrainer, TrainingConfig, ModerationDataset, ModerationBERTModel
)


class TestTrainingConfig:
    """Test TrainingConfig dataclass."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = TrainingConfig()
        
        assert config.model_name == "bert-base-uncased"
        assert config.num_labels == 3
        assert config.max_length == 512
        assert config.batch_size == 16
        assert config.learning_rate == 2e-5
        assert config.num_epochs == 3
        assert config.warmup_steps == 500
        assert config.weight_decay == 0.01
        assert config.gradient_accumulation_steps == 1
        assert config.fp16 is True
        assert config.dataloader_num_workers == 4
        assert config.early_stopping_patience == 3
        assert config.early_stopping_threshold == 0.001
        assert config.eval_steps == 500
        assert config.save_steps == 500
        assert config.logging_steps == 100
        assert config.output_dir == "./model_output"
        assert config.save_total_limit == 3
        assert config.use_class_weights is True
    
    def test_custom_config(self):
        """Test custom configuration values."""
        config = TrainingConfig(
            model_name="distilbert-base-uncased",
            num_labels=2,
            max_length=256,
            batch_size=32,
            learning_rate=1e-5,
            num_epochs=5,
            warmup_steps=1000,
            weight_decay=0.05,
            gradient_accumulation_steps=2,
            fp16=False,
            dataloader_num_workers=8,
            early_stopping_patience=5,
            early_stopping_threshold=0.0001,
            eval_steps=1000,
            save_steps=1000,
            logging_steps=50,
            output_dir="./custom_output",
            save_total_limit=5,
            use_class_weights=False
        )
        
        assert config.model_name == "distilbert-base-uncased"
        assert config.num_labels == 2
        assert config.max_length == 256
        assert config.batch_size == 32
        assert config.learning_rate == 1e-5
        assert config.num_epochs == 5
        assert config.warmup_steps == 1000
        assert config.weight_decay == 0.05
        assert config.gradient_accumulation_steps == 2
        assert config.fp16 is False
        assert config.dataloader_num_workers == 8
        assert config.early_stopping_patience == 5
        assert config.early_stopping_threshold == 0.0001
        assert config.eval_steps == 1000
        assert config.save_steps == 1000
        assert config.logging_steps == 50
        assert config.output_dir == "./custom_output"
        assert config.save_total_limit == 5
        assert config.use_class_weights is False


class TestModerationDataset:
    """Test ModerationDataset class."""
    
    @pytest.fixture
    def mock_tokenizer(self):
        tokenizer = MagicMock()
        tokenizer.return_value = {
            "input_ids": torch.tensor([[1, 2, 3, 0, 0]]),
            "attention_mask": torch.tensor([[1, 1, 1, 0, 0]])
        }
        return tokenizer
    
    @pytest.fixture
    def sample_data(self):
        return {
            "texts": ["This is a test post", "Another test post"],
            "labels": [0, 1],
            "max_length": 128
        }
    
    def test_dataset_initialization(self, mock_tokenizer, sample_data):
        """Test dataset initialization."""
        dataset = ModerationDataset(
            texts=sample_data["texts"],
            labels=sample_data["labels"],
            tokenizer=mock_tokenizer,
            max_length=sample_data["max_length"]
        )
        
        assert len(dataset) == 2
        assert dataset.texts == sample_data["texts"]
        assert dataset.labels == sample_data["labels"]
        assert dataset.max_length == sample_data["max_length"]
    
    def test_dataset_getitem(self, mock_tokenizer, sample_data):
        """Test dataset item retrieval."""
        dataset = ModerationDataset(
            texts=sample_data["texts"],
            labels=sample_data["labels"],
            tokenizer=mock_tokenizer,
            max_length=sample_data["max_length"]
        )
        
        item = dataset[0]
        
        assert "input_ids" in item
        assert "attention_mask" in item
        assert "labels" in item
        assert isinstance(item["labels"], torch.Tensor)
        assert item["labels"].item() == 0
        
        # Verify tokenizer was called correctly
        mock_tokenizer.assert_called_with(
            sample_data["texts"][0],
            truncation=True,
            padding="max_length",
            max_length=sample_data["max_length"],
            return_tensors="pt"
        )
    
    def test_dataset_different_indices(self, mock_tokenizer, sample_data):
        """Test dataset with different indices."""
        dataset = ModerationDataset(
            texts=sample_data["texts"],
            labels=sample_data["labels"],
            tokenizer=mock_tokenizer,
            max_length=sample_data["max_length"]
        )
        
        item1 = dataset[0]
        item2 = dataset[1]
        
        assert item1["labels"].item() == 0
        assert item2["labels"].item() == 1


class TestModerationBERTModel:
    """Test ModerationBERTModel class."""
    
    @pytest.fixture
    def model_config(self):
        return {
            "model_name": "bert-base-uncased",
            "num_labels": 3,
            "dropout_rate": 0.1
        }
    
    @pytest.fixture
    def sample_inputs(self):
        return {
            "input_ids": torch.tensor([[1, 2, 3, 0, 0]]),
            "attention_mask": torch.tensor([[1, 1, 1, 0, 0]]),
            "labels": torch.tensor([0])
        }
    
    @patch('src.rtickle_ai_moderation.training.model_training.AutoConfig')
    @patch('src.rtickle_ai_moderation.training.model_training.AutoModel')
    def test_model_initialization(self, mock_auto_model, mock_auto_config, model_config):
        """Test model initialization."""
        mock_config = MagicMock()
        mock_config.hidden_size = 768
        mock_auto_config.from_pretrained.return_value = mock_config
        
        mock_bert = MagicMock()
        mock_auto_model.from_pretrained.return_value = mock_bert
        
        model = ModerationBERTModel(**model_config)
        
        assert model.config.num_labels == model_config["num_labels"]
        assert model.config.hidden_dropout_prob == model_config["dropout_rate"]
        assert model.bert == mock_bert
        assert isinstance(model.dropout, torch.nn.Dropout)
        assert isinstance(model.classifier, torch.nn.Linear)
        assert model.classifier.out_features == model_config["num_labels"]
    
    @patch('src.rtickle_ai_moderation.training.model_training.AutoConfig')
    @patch('src.rtickle_ai_moderation.training.model_training.AutoModel')
    def test_model_forward_without_labels(self, mock_auto_model, mock_auto_config, 
                                        model_config, sample_inputs):
        """Test model forward pass without labels."""
        mock_config = MagicMock()
        mock_config.hidden_size = 768
        mock_auto_config.from_pretrained.return_value = mock_config
        
        mock_bert = MagicMock()
        mock_pooler_output = torch.randn(1, 768)
        mock_bert.return_value.pooler_output = mock_pooler_output
        mock_auto_model.from_pretrained.return_value = mock_bert
        
        model = ModerationBERTModel(**model_config)
        
        # Remove labels for this test
        inputs = {k: v for k, v in sample_inputs.items() if k != "labels"}
        
        output = model(**inputs)
        
        assert "loss" in output
        assert "logits" in output
        assert "hidden_states" in output
        assert "attentions" in output
        assert output["loss"] is None
        assert output["logits"].shape == (1, model_config["num_labels"])
    
    @patch('src.rtickle_ai_moderation.training.model_training.AutoConfig')
    @patch('src.rtickle_ai_moderation.training.model_training.AutoModel')
    def test_model_forward_with_labels(self, mock_auto_model, mock_auto_config, 
                                     model_config, sample_inputs):
        """Test model forward pass with labels."""
        mock_config = MagicMock()
        mock_config.hidden_size = 768
        mock_auto_config.from_pretrained.return_value = mock_config
        
        mock_bert = MagicMock()
        mock_pooler_output = torch.randn(1, 768)
        mock_bert.return_value.pooler_output = mock_pooler_output
        mock_auto_model.from_pretrained.return_value = mock_bert
        
        model = ModerationBERTModel(**model_config)
        
        output = model(**sample_inputs)
        
        assert "loss" in output
        assert "logits" in output
        assert "hidden_states" in output
        assert "attentions" in output
        assert output["loss"] is not None
        assert isinstance(output["loss"], torch.Tensor)
        assert output["logits"].shape == (1, model_config["num_labels"])


class TestModelTrainer:
    """Test ModelTrainer class."""
    
    @pytest.fixture
    def config(self):
        return TrainingConfig(
            model_name="bert-base-uncased",
            num_labels=3,
            max_length=128,
            batch_size=2,
            num_epochs=1,
            output_dir="./test_output"
        )
    
    @pytest.fixture
    def trainer(self, config):
        return ModelTrainer(config)
    
    @pytest.fixture
    def sample_data(self):
        return pd.DataFrame({
            "content": [
                "This is a good post",
                "This is a bad post",
                "This needs manual review",
                "Another approved post",
                "Another rejected post",
                "Another manual review post"
            ],
            "label_encoded": [0, 1, 2, 0, 1, 2],
            "community_id": ["comm1", "comm2", "comm3", "comm1", "comm2", "comm3"],
            "timestamp": ["2023-01-01", "2023-01-02", "2023-01-03", "2023-01-04", "2023-01-05", "2023-01-06"]
        })
    
    @patch('src.rtickle_ai_moderation.training.model_training.AutoTokenizer')
    def test_setup_tokenizer(self, mock_tokenizer_class, trainer):
        """Test tokenizer setup."""
        mock_tokenizer = MagicMock()
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
        
        trainer.setup_tokenizer()
        
        assert trainer.tokenizer == mock_tokenizer
        mock_tokenizer_class.from_pretrained.assert_called_once_with(trainer.config.model_name)
    
    @patch('src.rtickle_ai_moderation.training.model_training.ModerationBERTModel')
    def test_setup_model_without_class_weights(self, mock_model_class, trainer):
        """Test model setup without class weights."""
        mock_model = MagicMock()
        mock_model_class.return_value = mock_model
        
        trainer.setup_model()
        
        assert trainer.model == mock_model
        mock_model_class.assert_called_once_with(
            model_name=trainer.config.model_name,
            num_labels=trainer.config.num_labels
        )
    
    @patch('src.rtickle_ai_moderation.training.model_training.ModerationBERTModel')
    def test_setup_model_with_class_weights(self, mock_model_class, trainer):
        """Test model setup with class weights."""
        mock_model = MagicMock()
        mock_classifier = MagicMock()
        mock_classifier.weight.data = torch.randn(3, 768)
        mock_model.classifier = mock_classifier
        mock_model_class.return_value = mock_model
        
        class_weights = {0: 1.0, 1: 2.0, 2: 1.5}
        
        trainer.setup_model(class_weights)
        
        assert trainer.model == mock_model
        # Verify class weights were applied
        mock_classifier.weight.data.__mul__.assert_called_once()
    
    @patch('src.rtickle_ai_moderation.training.model_training.AutoTokenizer')
    def test_create_datasets(self, mock_tokenizer_class, trainer, sample_data):
        """Test dataset creation."""
        mock_tokenizer = MagicMock()
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
        trainer.tokenizer = mock_tokenizer
        
        # Split data
        train_data = sample_data.iloc[:2]
        val_data = sample_data.iloc[2:4]
        test_data = sample_data.iloc[4:]
        
        train_dataset, val_dataset, test_dataset = trainer.create_datasets(
            train_data, val_data, test_data
        )
        
        assert isinstance(train_dataset, ModerationDataset)
        assert isinstance(val_dataset, ModerationDataset)
        assert isinstance(test_dataset, ModerationDataset)
        assert len(train_dataset) == 2
        assert len(val_dataset) == 2
        assert len(test_dataset) == 2
    
    def test_compute_metrics(self, trainer):
        """Test metrics computation."""
        # Mock predictions and labels
        predictions = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
        labels = np.array([0, 1, 2])
        
        metrics = trainer.compute_metrics((predictions, labels))
        
        assert "accuracy" in metrics
        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1" in metrics
        assert all(isinstance(v, float) for v in metrics.values())
        assert all(0 <= v <= 1 for v in metrics.values())
    
    def test_setup_training_args(self, trainer):
        """Test training arguments setup."""
        train_dataset_size = 100
        
        training_args = trainer.setup_training_args(train_dataset_size)
        
        assert training_args.num_train_epochs == trainer.config.num_epochs
        assert training_args.per_device_train_batch_size == trainer.config.batch_size
        assert training_args.per_device_eval_batch_size == trainer.config.batch_size
        assert training_args.warmup_steps == trainer.config.warmup_steps
        assert training_args.weight_decay == trainer.config.weight_decay
        assert training_args.learning_rate == trainer.config.learning_rate
        assert training_args.output_dir == trainer.config.output_dir
    
    @patch('src.rtickle_ai_moderation.training.model_training.AutoTokenizer')
    @patch('src.rtickle_ai_moderation.training.model_training.ModerationBERTModel')
    @patch('src.rtickle_ai_moderation.training.model_training.Trainer')
    def test_train(self, mock_trainer_class, mock_model_class, mock_tokenizer_class, 
                  trainer, sample_data):
        """Test model training."""
        # Setup mocks
        mock_tokenizer = MagicMock()
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
        
        mock_model = MagicMock()
        mock_model_class.return_value = mock_model
        
        mock_trainer = MagicMock()
        mock_train_result = MagicMock()
        mock_train_result.training_loss = 0.5
        mock_trainer.train.return_value = mock_train_result
        mock_trainer.evaluate.return_value = {"eval_accuracy": 0.8, "eval_f1": 0.75}
        mock_trainer_class.return_value = mock_trainer
        
        # Split data
        train_data = sample_data.iloc[:2]
        val_data = sample_data.iloc[2:4]
        test_data = sample_data.iloc[4:]
        
        results = trainer.train(train_data, val_data, test_data)
        
        # Verify training was called
        mock_trainer.train.assert_called_once()
        mock_trainer.save_model.assert_called_once()
        mock_tokenizer.save_pretrained.assert_called_once()
        
        # Verify results structure
        assert "train_loss" in results
        assert "test_metrics" in results
        assert "config" in results
        assert results["train_loss"] == 0.5
    
    @patch('src.rtickle_ai_moderation.training.model_training.AutoTokenizer')
    def test_predict(self, mock_tokenizer_class, trainer):
        """Test model prediction."""
        # Setup mocks
        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids": torch.tensor([[1, 2, 3, 0, 0]]),
            "attention_mask": torch.tensor([[1, 1, 1, 0, 0]])
        }
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
        
        mock_model = MagicMock()
        mock_outputs = MagicMock()
        mock_outputs.logits = torch.tensor([[0.8, 0.1, 0.1]])
        mock_model.return_value = mock_outputs
        mock_model.eval.return_value = None
        
        trainer.tokenizer = mock_tokenizer
        trainer.model = mock_model
        
        texts = ["This is a test post", "Another test post"]
        predictions, probabilities = trainer.predict(texts)
        
        assert len(predictions) == 2
        assert len(probabilities) == 2
        assert all(isinstance(p, int) for p in predictions)
        assert all(isinstance(p, float) for p in probabilities)
        assert all(0 <= p <= 1 for p in probabilities)
    
    def test_predict_without_model(self, trainer):
        """Test prediction without trained model."""
        with pytest.raises(ValueError, match="Model not trained or loaded"):
            trainer.predict(["test text"])
    
    @patch('src.rtickle_ai_moderation.training.model_training.AutoTokenizer')
    def test_save_model(self, mock_tokenizer_class, trainer, tmp_path):
        """Test model saving."""
        # Setup mocks
        mock_tokenizer = MagicMock()
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
        
        mock_model = MagicMock()
        
        trainer.tokenizer = mock_tokenizer
        trainer.model = mock_model
        
        model_path = str(tmp_path / "saved_model")
        
        trainer.save_model(model_path)
        
        mock_model.save_pretrained.assert_called_once_with(model_path)
        mock_tokenizer.save_pretrained.assert_called_once_with(model_path)
    
    def test_save_model_without_model(self, trainer, tmp_path):
        """Test saving model without trained model."""
        model_path = str(tmp_path / "saved_model")
        
        with pytest.raises(ValueError, match="Model not trained or loaded"):
            trainer.save_model(model_path)
    
    @patch('src.rtickle_ai_moderation.training.model_training.AutoTokenizer')
    @patch('src.rtickle_ai_moderation.training.model_training.ModerationBERTModel')
    def test_load_model(self, mock_model_class, mock_tokenizer_class, trainer, tmp_path):
        """Test model loading."""
        # Create mock files
        model_path = tmp_path / "saved_model"
        model_path.mkdir()
        config_file = model_path / "training_config.json"
        config_file.write_text('{"model_name": "bert-base-uncased", "num_labels": 3}')
        
        # Setup mocks
        mock_tokenizer = MagicMock()
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
        
        mock_model = MagicMock()
        mock_model_class.from_pretrained.return_value = mock_model
        
        trainer.load_model(str(model_path))
        
        assert trainer.tokenizer == mock_tokenizer
        assert trainer.model == mock_model
        assert trainer.config.model_name == "bert-base-uncased"
        assert trainer.config.num_labels == 3
    
    def test_get_model_info_without_model(self, trainer):
        """Test getting model info without model."""
        info = trainer.get_model_info()
        
        assert info["status"] == "not_initialized"
    
    @patch('src.rtickle_ai_moderation.training.model_training.ModerationBERTModel')
    def test_get_model_info_with_model(self, mock_model_class, trainer):
        """Test getting model info with model."""
        mock_model = MagicMock()
        mock_model.parameters.return_value = [torch.randn(100, 50) for _ in range(5)]
        mock_model_class.return_value = mock_model
        
        trainer.setup_model()
        
        info = trainer.get_model_info()
        
        assert info["status"] != "not_initialized"
        assert "model_name" in info
        assert "num_labels" in info
        assert "max_length" in info
        assert "parameters" in info
        assert "trainable_parameters" in info
        assert info["model_name"] == trainer.config.model_name
        assert info["num_labels"] == trainer.config.num_labels
        assert info["max_length"] == trainer.config.max_length
