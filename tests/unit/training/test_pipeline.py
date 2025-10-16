"""Unit tests for training pipeline module."""

import pytest
import pandas as pd
import json
from unittest.mock import patch, MagicMock, Mock
from pathlib import Path

from src.rtickle_ai_moderation.training.pipeline import TrainingPipeline
from src.rtickle_ai_moderation.training.data_preprocessing import PreprocessingConfig
from src.rtickle_ai_moderation.training.model_training import TrainingConfig


class TestTrainingPipeline:
    """Test TrainingPipeline class."""
    
    @pytest.fixture
    def preprocessing_config(self):
        return PreprocessingConfig(
            train_ratio=0.6,
            val_ratio=0.2,
            test_ratio=0.2,
            min_samples_per_class=1,  # Lower for testing
            max_samples_per_class=1000,
            validate_schema=False  # Disable for testing
        )
    
    @pytest.fixture
    def training_config(self):
        return TrainingConfig(
            model_name="bert-base-uncased",
            num_labels=3,
            max_length=128,
            batch_size=2,
            num_epochs=1,
            output_dir="./test_output"
        )
    
    @pytest.fixture
    def pipeline(self, preprocessing_config, training_config):
        return TrainingPipeline(preprocessing_config, training_config)
    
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
            "label": ["approved", "rejected", "manual_review", "approved", "rejected", "manual_review"],
            "community_id": ["comm1", "comm2", "comm3", "comm1", "comm2", "comm3"],
            "timestamp": ["2023-01-01", "2023-01-02", "2023-01-03", "2023-01-04", "2023-01-05", "2023-01-06"]
        })
    
    def test_pipeline_initialization(self, pipeline, preprocessing_config, training_config):
        """Test pipeline initialization."""
        assert pipeline.preprocessing_config == preprocessing_config
        assert pipeline.training_config == training_config
        assert pipeline.preprocessor is not None
        assert pipeline.trainer is not None
        assert pipeline.evaluator is None  # Will be set after preprocessing
        
        # Check initial state
        assert pipeline.train_data is None
        assert pipeline.val_data is None
        assert pipeline.test_data is None
        assert pipeline.metadata is None
        assert pipeline.training_results is None
        assert pipeline.evaluation_results is None
    
    @patch('src.rtickle_ai_moderation.training.pipeline.DataPreprocessor')
    def test_pipeline_preprocessing_setup(self, mock_preprocessor_class, pipeline, sample_data):
        """Test preprocessing setup in pipeline."""
        # Mock preprocessor
        mock_preprocessor = MagicMock()
        mock_preprocessor.preprocess.return_value = (
            sample_data.iloc[:2],  # train
            sample_data.iloc[2:4],  # val
            sample_data.iloc[4:],  # test
            {"total_samples": 6, "label_mapping": {"approved": 0, "rejected": 1, "manual_review": 2}}
        )
        mock_preprocessor_class.return_value = mock_preprocessor
        
        # Mock save method
        mock_preprocessor.save_preprocessed_data = MagicMock()
        
        # Run preprocessing step
        train_data, val_data, test_data, metadata = pipeline.preprocessor.preprocess(sample_data)
        
        # Verify preprocessing was called
        mock_preprocessor.preprocess.assert_called_once_with(sample_data)
        
        # Verify results
        assert len(train_data) == 2
        assert len(val_data) == 2
        assert len(test_data) == 2
        assert metadata["total_samples"] == 6
    
    @patch('src.rtickle_ai_moderation.training.pipeline.ModelTrainer')
    def test_pipeline_training_setup(self, mock_trainer_class, pipeline, sample_data):
        """Test training setup in pipeline."""
        # Mock trainer
        mock_trainer = MagicMock()
        mock_trainer.train.return_value = {
            "train_loss": 0.5,
            "test_metrics": {"accuracy": 0.8, "f1": 0.75},
            "config": {}
        }
        mock_trainer_class.return_value = mock_trainer
        
        # Mock data
        train_data = sample_data.iloc[:2]
        val_data = sample_data.iloc[2:4]
        test_data = sample_data.iloc[4:]
        class_weights = {0: 1.0, 1: 1.0, 2: 1.0}
        
        # Run training step
        results = mock_trainer.train(train_data, val_data, test_data, class_weights)
        
        # Verify training was called
        mock_trainer.train.assert_called_once_with(train_data, val_data, test_data, class_weights)
        
        # Verify results
        assert results["train_loss"] == 0.5
        assert results["test_metrics"]["accuracy"] == 0.8
    
    @patch('src.rtickle_ai_moderation.training.pipeline.ModelEvaluator')
    def test_pipeline_evaluation_setup(self, mock_evaluator_class, pipeline):
        """Test evaluation setup in pipeline."""
        # Mock evaluator
        mock_evaluator = MagicMock()
        mock_evaluator.evaluate_model.return_value = MagicMock()
        mock_evaluator.generate_classification_report.return_value = "Test report"
        mock_evaluator.get_model_insights.return_value = ["Test insight"]
        mock_evaluator_class.return_value = mock_evaluator
        
        # Mock trainer
        mock_trainer = MagicMock()
        mock_trainer.model = MagicMock()
        mock_trainer.tokenizer = MagicMock()
        mock_trainer.predict.return_value = ([0, 1, 2], [0.9, 0.8, 0.7])
        mock_trainer.get_model_info.return_value = {"parameters": 1000}
        
        pipeline.trainer = mock_trainer
        pipeline.metadata = {"label_mapping": {"approved": 0, "rejected": 1, "manual_review": 2}}
        pipeline.test_data = pd.DataFrame({
            "content": ["test1", "test2", "test3"],
            "label_encoded": [0, 1, 2]
        })
        
        # Run evaluation step
        results = pipeline._evaluate_model()
        
        # Verify evaluation was called
        mock_evaluator.evaluate_model.assert_called_once()
        mock_evaluator.generate_classification_report.assert_called_once()
        mock_evaluator.get_model_insights.assert_called_once()
        
        # Verify results structure
        assert "test_metrics" in results
        assert "classification_report" in results
        assert "insights" in results
        assert "model_info" in results
    
    @patch('src.rtickle_ai_moderation.training.pipeline.DataPreprocessor')
    @patch('src.rtickle_ai_moderation.training.pipeline.ModelTrainer')
    @patch('src.rtickle_ai_moderation.training.pipeline.ModelEvaluator')
    def test_run_pipeline_complete(self, mock_evaluator_class, mock_trainer_class, 
                                 mock_preprocessor_class, pipeline, sample_data, tmp_path):
        """Test complete pipeline execution."""
        # Mock preprocessor
        mock_preprocessor = MagicMock()
        mock_preprocessor.preprocess.return_value = (
            sample_data.iloc[:2],  # train
            sample_data.iloc[2:4],  # val
            sample_data.iloc[4:],  # test
            {"total_samples": 6, "label_mapping": {"approved": 0, "rejected": 1, "manual_review": 2}, 
             "class_weights": {0: 1.0, 1: 1.0, 2: 1.0}}
        )
        mock_preprocessor.save_preprocessed_data = MagicMock()
        mock_preprocessor_class.return_value = mock_preprocessor
        
        # Mock trainer
        mock_trainer = MagicMock()
        mock_trainer.train.return_value = {
            "train_loss": 0.5,
            "test_metrics": {"accuracy": 0.8, "f1": 0.75},
            "config": {}
        }
        mock_trainer.model = MagicMock()
        mock_trainer.tokenizer = MagicMock()
        mock_trainer.predict.return_value = ([0, 1, 2], [0.9, 0.8, 0.7])
        mock_trainer.get_model_info.return_value = {"parameters": 1000}
        mock_trainer.save_model = MagicMock()
        mock_trainer_class.return_value = mock_trainer
        
        # Mock evaluator
        mock_evaluator = MagicMock()
        mock_test_metrics = MagicMock()
        mock_test_metrics.to_dict.return_value = {"accuracy": 0.8, "f1": 0.75}
        mock_evaluator.evaluate_model.return_value = mock_test_metrics
        mock_evaluator.generate_classification_report.return_value = "Test report"
        mock_evaluator.get_model_insights.return_value = ["Test insight"]
        mock_evaluator.save_evaluation_report = MagicMock()
        mock_evaluator_class.return_value = mock_evaluator
        
        # Run complete pipeline
        output_dir = str(tmp_path / "pipeline_output")
        results = pipeline.run_pipeline(sample_data, output_dir)
        
        # Verify all steps were called
        mock_preprocessor.preprocess.assert_called_once()
        mock_preprocessor.save_preprocessed_data.assert_called_once()
        mock_trainer.train.assert_called_once()
        mock_trainer.save_model.assert_called_once()
        mock_evaluator.evaluate_model.assert_called_once()
        mock_evaluator.save_evaluation_report.assert_called_once()
        
        # Verify results structure
        assert "pipeline_info" in results
        assert "data_info" in results
        assert "training_results" in results
        assert "evaluation_results" in results
        
        # Verify output files were created
        assert (tmp_path / "pipeline_output" / "pipeline_results.json").exists()
        assert (tmp_path / "pipeline_output" / "final_model").exists()
        assert (tmp_path / "pipeline_output" / "evaluation_report").exists()
    
    def test_load_pipeline_results(self, pipeline, tmp_path):
        """Test loading pipeline results."""
        # Create test results file
        test_results = {
            "pipeline_info": {"timestamp": "2023-01-01"},
            "data_info": {"total_samples": 100},
            "training_results": {"train_loss": 0.5},
            "evaluation_results": {"test_metrics": {"accuracy": 0.8}}
        }
        
        results_file = tmp_path / "test_results.json"
        with open(results_file, "w") as f:
            json.dump(test_results, f)
        
        # Load results
        loaded_results = pipeline.load_pipeline_results(str(results_file))
        
        assert loaded_results == test_results
    
    def test_compare_with_baseline(self, pipeline):
        """Test comparison with baseline model."""
        # Setup pipeline state
        mock_metrics = MagicMock()
        mock_metrics.accuracy = 0.85
        mock_metrics.precision = 0.82
        mock_metrics.recall = 0.88
        mock_metrics.f1_score = 0.85
        
        pipeline.evaluation_results = {"test_metrics": mock_metrics}
        
        # Baseline results
        baseline_results = {
            "evaluation_results": {
                "test_metrics": {
                    "accuracy": 0.80,
                    "precision": 0.78,
                    "recall": 0.82,
                    "f1_score": 0.80
                }
            }
        }
        
        comparison = pipeline.compare_with_baseline(baseline_results)
        
        assert "current_model" in comparison
        assert "baseline_model" in comparison
        assert "improvements" in comparison
        assert "verdict" in comparison
        
        assert comparison["improvements"]["accuracy"] == 0.05
        assert comparison["improvements"]["f1_score"] == 0.05
        assert comparison["verdict"] == "Current model is better"
    
    def test_compare_with_baseline_no_evaluation(self, pipeline):
        """Test comparison without evaluation results."""
        with pytest.raises(ValueError, match="Model must be evaluated before comparison"):
            pipeline.compare_with_baseline({})
    
    def test_get_training_summary_not_trained(self, pipeline):
        """Test training summary when not trained."""
        summary = pipeline.get_training_summary()
        
        assert summary["status"] == "not_trained"
    
    def test_get_training_summary_completed(self, pipeline):
        """Test training summary when training is completed."""
        # Setup pipeline state
        pipeline.metadata = {
            "total_samples": 100,
            "train_samples": 60,
            "val_samples": 20,
            "test_samples": 20
        }
        
        pipeline.training_results = {"train_loss": 0.5}
        
        mock_metrics = MagicMock()
        mock_metrics.accuracy = 0.85
        mock_metrics.f1_score = 0.82
        
        pipeline.evaluation_results = {
            "test_metrics": mock_metrics,
            "model_info": {"parameters": 1000}
        }
        
        summary = pipeline.get_training_summary()
        
        assert summary["status"] == "completed"
        assert "data_info" in summary
        assert "training_info" in summary
        assert "model_info" in summary
        assert summary["data_info"]["total_samples"] == 100
        assert summary["training_info"]["final_train_loss"] == 0.5
        assert summary["training_info"]["test_accuracy"] == 0.85
    
    @patch('shutil.copytree')
    def test_export_for_sagemaker(self, mock_copytree, pipeline, tmp_path):
        """Test exporting model for SageMaker deployment."""
        # Setup pipeline state
        pipeline.training_config.output_dir = str(tmp_path / "model")
        pipeline.metadata = {"label_mapping": {"approved": 0, "rejected": 1, "manual_review": 2}}
        
        # Create mock model directory
        model_path = tmp_path / "model"
        model_path.mkdir()
        (model_path / "pytorch_model.bin").touch()
        (model_path / "config.json").touch()
        
        output_path = str(tmp_path / "sagemaker_export")
        
        pipeline.export_for_sagemaker(output_path)
        
        # Verify files were created
        assert (tmp_path / "sagemaker_export" / "inference.py").exists()
        assert (tmp_path / "sagemaker_export" / "requirements.txt").exists()
        assert (tmp_path / "sagemaker_export" / "model_config.json").exists()
        
        # Verify model was copied
        mock_copytree.assert_called_once()
        
        # Verify inference script content
        inference_script = (tmp_path / "sagemaker_export" / "inference.py").read_text()
        assert "def model_fn" in inference_script
        assert "def input_fn" in inference_script
        assert "def predict_fn" in inference_script
        assert "def output_fn" in inference_script
    
    def test_validate_pipeline_valid(self, pipeline, sample_data):
        """Test pipeline validation with valid configuration."""
        # Setup pipeline state
        pipeline.train_data = sample_data.iloc[:2]
        pipeline.val_data = sample_data.iloc[2:4]
        pipeline.test_data = sample_data.iloc[4:]
        
        is_valid, errors = pipeline.validate_pipeline()
        
        assert is_valid is True
        assert len(errors) == 0
    
    def test_validate_pipeline_invalid_config(self):
        """Test pipeline validation with invalid configuration."""
        # Create invalid config
        invalid_preprocessing_config = PreprocessingConfig(
            train_ratio=0.5,
            val_ratio=0.3,
            test_ratio=0.3  # Sum > 1.0
        )
        
        invalid_training_config = TrainingConfig(
            num_epochs=0,  # Invalid
            batch_size=-1,  # Invalid
            learning_rate=0  # Invalid
        )
        
        pipeline = TrainingPipeline(invalid_preprocessing_config, invalid_training_config)
        
        is_valid, errors = pipeline.validate_pipeline()
        
        assert is_valid is False
        assert len(errors) > 0
        assert any("Data split ratios must sum to 1.0" in error for error in errors)
        assert any("Number of epochs must be positive" in error for error in errors)
        assert any("Batch size must be positive" in error for error in errors)
        assert any("Learning rate must be positive" in error for error in errors)
    
    def test_validate_pipeline_missing_data(self, pipeline):
        """Test pipeline validation with missing data."""
        is_valid, errors = pipeline.validate_pipeline()
        
        assert is_valid is False
        assert len(errors) > 0
        assert any("Training data not loaded" in error for error in errors)
        assert any("Validation data not loaded" in error for error in errors)
        assert any("Test data not loaded" in error for error in errors)
    
    def test_create_inference_script(self, pipeline):
        """Test inference script creation."""
        script_content = pipeline._create_inference_script()
        
        assert isinstance(script_content, str)
        assert "def model_fn" in script_content
        assert "def input_fn" in script_content
        assert "def predict_fn" in script_content
        assert "def output_fn" in script_content
        assert "ModerationBERTModel" in script_content
        assert "AutoTokenizer" in script_content
        assert "torch" in script_content
