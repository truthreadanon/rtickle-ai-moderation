"""Unit tests for model evaluation module."""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import patch, MagicMock

from src.rtickle_ai_moderation.training.model_evaluation import (
    ModelEvaluator, EvaluationMetrics
)


class TestEvaluationMetrics:
    """Test EvaluationMetrics dataclass."""
    
    @pytest.fixture
    def sample_metrics(self):
        return EvaluationMetrics(
            accuracy=0.85,
            precision=0.82,
            recall=0.88,
            f1_score=0.85,
            precision_per_class={"approved": 0.9, "rejected": 0.8, "manual_review": 0.75},
            recall_per_class={"approved": 0.85, "rejected": 0.9, "manual_review": 0.8},
            f1_per_class={"approved": 0.87, "rejected": 0.85, "manual_review": 0.77},
            confusion_matrix=np.array([[85, 5, 10], [8, 90, 2], [12, 3, 85]]),
            auc_score=0.92,
            calibration_error=0.05
        )
    
    def test_metrics_initialization(self, sample_metrics):
        """Test metrics initialization."""
        assert sample_metrics.accuracy == 0.85
        assert sample_metrics.precision == 0.82
        assert sample_metrics.recall == 0.88
        assert sample_metrics.f1_score == 0.85
        assert sample_metrics.auc_score == 0.92
        assert sample_metrics.calibration_error == 0.05
        
        assert len(sample_metrics.precision_per_class) == 3
        assert len(sample_metrics.recall_per_class) == 3
        assert len(sample_metrics.f1_per_class) == 3
        assert sample_metrics.confusion_matrix.shape == (3, 3)
    
    def test_metrics_to_dict(self, sample_metrics):
        """Test converting metrics to dictionary."""
        metrics_dict = sample_metrics.to_dict()
        
        assert isinstance(metrics_dict, dict)
        assert "accuracy" in metrics_dict
        assert "precision" in metrics_dict
        assert "recall" in metrics_dict
        assert "f1_score" in metrics_dict
        assert "precision_per_class" in metrics_dict
        assert "recall_per_class" in metrics_dict
        assert "f1_per_class" in metrics_dict
        assert "confusion_matrix" in metrics_dict
        assert "auc_score" in metrics_dict
        assert "calibration_error" in metrics_dict
        
        assert metrics_dict["accuracy"] == 0.85
        assert metrics_dict["auc_score"] == 0.92
        assert isinstance(metrics_dict["confusion_matrix"], list)
    
    def test_metrics_with_none_values(self):
        """Test metrics with None values."""
        metrics = EvaluationMetrics(
            accuracy=0.85,
            precision=0.82,
            recall=0.88,
            f1_score=0.85,
            precision_per_class={"approved": 0.9, "rejected": 0.8},
            recall_per_class={"approved": 0.85, "rejected": 0.9},
            f1_per_class={"approved": 0.87, "rejected": 0.85},
            confusion_matrix=np.array([[85, 5], [8, 90]]),
            auc_score=None,
            calibration_error=None
        )
        
        metrics_dict = metrics.to_dict()
        assert metrics_dict["auc_score"] is None
        assert metrics_dict["calibration_error"] is None


class TestModelEvaluator:
    """Test ModelEvaluator class."""
    
    @pytest.fixture
    def label_mapping(self):
        return {"approved": 0, "rejected": 1, "manual_review": 2}
    
    @pytest.fixture
    def evaluator(self, label_mapping):
        return ModelEvaluator(label_mapping)
    
    @pytest.fixture
    def sample_test_data(self):
        return pd.DataFrame({
            "content": [
                "This is a good post",
                "This is a bad post",
                "This needs manual review",
                "Another approved post",
                "Another rejected post"
            ],
            "label_encoded": [0, 1, 2, 0, 1]
        })
    
    @pytest.fixture
    def mock_model(self):
        model = MagicMock()
        model.eval.return_value = None
        return model
    
    @pytest.fixture
    def mock_tokenizer(self):
        tokenizer = MagicMock()
        tokenizer.return_value = {
            "input_ids": torch.tensor([[1, 2, 3, 0, 0]]),
            "attention_mask": torch.tensor([[1, 1, 1, 0, 0]])
        }
        return tokenizer
    
    def test_evaluator_initialization(self, evaluator, label_mapping):
        """Test evaluator initialization."""
        assert evaluator.label_mapping == label_mapping
        assert evaluator.reverse_label_mapping == {v: k for k, v in label_mapping.items()}
    
    @patch('torch.no_grad')
    def test_get_predictions(self, mock_no_grad, evaluator, mock_model, mock_tokenizer):
        """Test getting model predictions."""
        # Setup mock model outputs
        mock_outputs = MagicMock()
        mock_outputs.logits = torch.tensor([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1]])
        mock_model.return_value = mock_outputs
        
        texts = ["test post 1", "test post 2"]
        predictions, probabilities = evaluator._get_predictions(
            mock_model, mock_tokenizer, texts, batch_size=2, device="cpu"
        )
        
        assert len(predictions) == 2
        assert len(probabilities) == 2
        assert all(isinstance(p, int) for p in predictions)
        assert all(isinstance(p, float) for p in probabilities)
        assert all(0 <= p <= 1 for p in probabilities)
    
    def test_calculate_metrics(self, evaluator):
        """Test metrics calculation."""
        true_labels = [0, 1, 2, 0, 1]
        predictions = [0, 1, 2, 0, 1]
        probabilities = [0.9, 0.8, 0.7, 0.85, 0.75]
        
        metrics = evaluator._calculate_metrics(true_labels, predictions, probabilities)
        
        assert isinstance(metrics, EvaluationMetrics)
        assert metrics.accuracy == 1.0  # Perfect predictions
        assert metrics.precision > 0
        assert metrics.recall > 0
        assert metrics.f1_score > 0
        assert len(metrics.precision_per_class) == 3
        assert len(metrics.recall_per_class) == 3
        assert len(metrics.f1_per_class) == 3
        assert metrics.confusion_matrix.shape == (3, 3)
    
    def test_calculate_metrics_imperfect_predictions(self, evaluator):
        """Test metrics calculation with imperfect predictions."""
        true_labels = [0, 1, 2, 0, 1]
        predictions = [0, 0, 2, 0, 1]  # One wrong prediction
        probabilities = [0.9, 0.6, 0.7, 0.85, 0.75]
        
        metrics = evaluator._calculate_metrics(true_labels, predictions, probabilities)
        
        assert isinstance(metrics, EvaluationMetrics)
        assert metrics.accuracy < 1.0  # Not perfect
        assert metrics.precision > 0
        assert metrics.recall > 0
        assert metrics.f1_score > 0
    
    def test_calculate_metrics_binary_classification(self, evaluator):
        """Test metrics calculation for binary classification."""
        # Create binary evaluator
        binary_mapping = {"approved": 0, "rejected": 1}
        binary_evaluator = ModelEvaluator(binary_mapping)
        
        true_labels = [0, 1, 0, 1, 0]
        predictions = [0, 1, 0, 1, 0]
        probabilities = [0.9, 0.8, 0.7, 0.85, 0.75]
        
        metrics = binary_evaluator._calculate_metrics(true_labels, predictions, probabilities)
        
        assert metrics.auc_score is not None
        assert 0 <= metrics.auc_score <= 1
    
    def test_calculate_calibration_error(self, evaluator):
        """Test calibration error calculation."""
        true_labels = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
        probabilities = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]
        
        calibration_error = evaluator._calculate_calibration_error(true_labels, probabilities)
        
        assert calibration_error is not None
        assert isinstance(calibration_error, float)
        assert calibration_error >= 0
    
    def test_calculate_calibration_error_exception(self, evaluator):
        """Test calibration error calculation with exception."""
        # This should trigger an exception and return None
        true_labels = []
        probabilities = []
        
        calibration_error = evaluator._calculate_calibration_error(true_labels, probabilities)
        
        assert calibration_error is None
    
    def test_generate_classification_report(self, evaluator):
        """Test classification report generation."""
        true_labels = [0, 1, 2, 0, 1]
        predictions = [0, 1, 2, 0, 1]
        
        report = evaluator.generate_classification_report(true_labels, predictions)
        
        assert isinstance(report, str)
        assert "approved" in report
        assert "rejected" in report
        assert "manual_review" in report
        assert "precision" in report.lower()
        assert "recall" in report.lower()
        assert "f1-score" in report.lower()
    
    @patch('matplotlib.pyplot.show')
    @patch('matplotlib.pyplot.savefig')
    def test_plot_confusion_matrix(self, mock_savefig, mock_show, evaluator):
        """Test confusion matrix plotting."""
        metrics = EvaluationMetrics(
            accuracy=0.85,
            precision=0.82,
            recall=0.88,
            f1_score=0.85,
            precision_per_class={"approved": 0.9, "rejected": 0.8, "manual_review": 0.75},
            recall_per_class={"approved": 0.85, "rejected": 0.9, "manual_review": 0.8},
            f1_per_class={"approved": 0.87, "rejected": 0.85, "manual_review": 0.77},
            confusion_matrix=np.array([[85, 5, 10], [8, 90, 2], [12, 3, 85]])
        )
        
        evaluator.plot_confusion_matrix(metrics, save_path="test.png")
        
        mock_savefig.assert_called_once_with("test.png", dpi=300, bbox_inches="tight")
        mock_show.assert_called_once()
    
    @patch('matplotlib.pyplot.show')
    @patch('matplotlib.pyplot.savefig')
    def test_plot_metrics_comparison(self, mock_savefig, mock_show, evaluator):
        """Test metrics comparison plotting."""
        metrics1 = EvaluationMetrics(
            accuracy=0.85, precision=0.82, recall=0.88, f1_score=0.85,
            precision_per_class={}, recall_per_class={}, f1_per_class={},
            confusion_matrix=np.array([[85, 5], [8, 90]])
        )
        metrics2 = EvaluationMetrics(
            accuracy=0.80, precision=0.78, recall=0.82, f1_score=0.80,
            precision_per_class={}, recall_per_class={}, f1_per_class={},
            confusion_matrix=np.array([[80, 10], [10, 80]])
        )
        
        metrics_dict = {"Model1": metrics1, "Model2": metrics2}
        
        evaluator.plot_metrics_comparison(metrics_dict, save_path="comparison.png")
        
        mock_savefig.assert_called_once_with("comparison.png", dpi=300, bbox_inches="tight")
        mock_show.assert_called_once()
    
    @patch('matplotlib.pyplot.show')
    @patch('matplotlib.pyplot.savefig')
    def test_plot_precision_recall_curve_binary(self, mock_savefig, mock_show):
        """Test precision-recall curve plotting for binary classification."""
        binary_mapping = {"approved": 0, "rejected": 1}
        binary_evaluator = ModelEvaluator(binary_mapping)
        
        true_labels = [0, 1, 0, 1, 0, 1]
        probabilities = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
        
        binary_evaluator.plot_precision_recall_curve(
            true_labels, probabilities, save_path="pr_curve.png"
        )
        
        mock_savefig.assert_called_once_with("pr_curve.png", dpi=300, bbox_inches="tight")
        mock_show.assert_called_once()
    
    @patch('matplotlib.pyplot.show')
    def test_plot_precision_recall_curve_multiclass(self, mock_show):
        """Test precision-recall curve plotting for multiclass (should warn)."""
        true_labels = [0, 1, 2, 0, 1, 2]
        probabilities = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
        
        evaluator.plot_precision_recall_curve(true_labels, probabilities)
        
        # Should not call show for multiclass
        mock_show.assert_not_called()
    
    @patch('matplotlib.pyplot.show')
    @patch('matplotlib.pyplot.savefig')
    def test_plot_roc_curve_binary(self, mock_savefig, mock_show):
        """Test ROC curve plotting for binary classification."""
        binary_mapping = {"approved": 0, "rejected": 1}
        binary_evaluator = ModelEvaluator(binary_mapping)
        
        true_labels = [0, 1, 0, 1, 0, 1]
        probabilities = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
        
        binary_evaluator.plot_roc_curve(true_labels, probabilities, save_path="roc_curve.png")
        
        mock_savefig.assert_called_once_with("roc_curve.png", dpi=300, bbox_inches="tight")
        mock_show.assert_called_once()
    
    @patch('matplotlib.pyplot.show')
    def test_plot_roc_curve_multiclass(self, mock_show):
        """Test ROC curve plotting for multiclass (should warn)."""
        true_labels = [0, 1, 2, 0, 1, 2]
        probabilities = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
        
        evaluator.plot_roc_curve(true_labels, probabilities)
        
        # Should not call show for multiclass
        mock_show.assert_not_called()
    
    @patch('matplotlib.pyplot.savefig')
    def test_save_evaluation_report(self, mock_savefig, evaluator, tmp_path):
        """Test saving evaluation report."""
        metrics = EvaluationMetrics(
            accuracy=0.85,
            precision=0.82,
            recall=0.88,
            f1_score=0.85,
            precision_per_class={"approved": 0.9, "rejected": 0.8, "manual_review": 0.75},
            recall_per_class={"approved": 0.85, "rejected": 0.9, "manual_review": 0.8},
            f1_per_class={"approved": 0.87, "rejected": 0.85, "manual_review": 0.77},
            confusion_matrix=np.array([[85, 5, 10], [8, 90, 2], [12, 3, 85]])
        )
        
        classification_report = "Test classification report"
        output_path = str(tmp_path / "evaluation_report")
        
        evaluator.save_evaluation_report(metrics, classification_report, output_path)
        
        # Check that files were created
        assert (tmp_path / "evaluation_report" / "evaluation_metrics.json").exists()
        assert (tmp_path / "evaluation_report" / "classification_report.txt").exists()
        assert (tmp_path / "evaluation_report" / "confusion_matrix.png").exists()
        
        # Verify confusion matrix was saved
        mock_savefig.assert_called_once()
    
    def test_compare_models(self, evaluator):
        """Test model comparison."""
        model_results = {
            "Model1": {
                "metrics": {
                    "accuracy": 0.85,
                    "precision": 0.82,
                    "recall": 0.88,
                    "f1_score": 0.85,
                    "auc_score": 0.92,
                    "calibration_error": 0.05
                }
            },
            "Model2": {
                "metrics": {
                    "accuracy": 0.80,
                    "precision": 0.78,
                    "recall": 0.82,
                    "f1_score": 0.80,
                    "auc_score": 0.88,
                    "calibration_error": 0.08
                }
            }
        }
        
        comparison_df = evaluator.compare_models(model_results)
        
        assert isinstance(comparison_df, pd.DataFrame)
        assert len(comparison_df) == 2
        assert "Model" in comparison_df.columns
        assert "Accuracy" in comparison_df.columns
        assert "Precision" in comparison_df.columns
        assert "Recall" in comparison_df.columns
        assert "F1-Score" in comparison_df.columns
        assert "AUC" in comparison_df.columns
        assert "Calibration Error" in comparison_df.columns
        
        # Should be sorted by F1-Score descending
        assert comparison_df.iloc[0]["F1-Score"] >= comparison_df.iloc[1]["F1-Score"]
    
    def test_get_model_insights_excellent_performance(self, evaluator):
        """Test model insights for excellent performance."""
        metrics = EvaluationMetrics(
            accuracy=0.95,
            precision=0.94,
            recall=0.96,
            f1_score=0.95,
            precision_per_class={"approved": 0.95, "rejected": 0.94, "manual_review": 0.93},
            recall_per_class={"approved": 0.96, "rejected": 0.95, "manual_review": 0.94},
            f1_per_class={"approved": 0.95, "rejected": 0.94, "manual_review": 0.93},
            confusion_matrix=np.array([[95, 2, 3], [1, 96, 3], [2, 2, 96]]),
            calibration_error=0.05
        )
        
        insights = evaluator.get_model_insights(metrics)
        
        assert isinstance(insights, list)
        assert len(insights) > 0
        assert any("Excellent overall accuracy" in insight for insight in insights)
        assert any("Strong F1 score" in insight for insight in insights)
        assert any("Well-calibrated model" in insight for insight in insights)
    
    def test_get_model_insights_poor_performance(self, evaluator):
        """Test model insights for poor performance."""
        metrics = EvaluationMetrics(
            accuracy=0.70,
            precision=0.68,
            recall=0.72,
            f1_score=0.70,
            precision_per_class={"approved": 0.75, "rejected": 0.65, "manual_review": 0.40},
            recall_per_class={"approved": 0.80, "rejected": 0.70, "manual_review": 0.60},
            f1_per_class={"approved": 0.77, "rejected": 0.67, "manual_review": 0.48},
            confusion_matrix=np.array([[75, 10, 15], [15, 65, 20], [25, 15, 60]]),
            calibration_error=0.15
        )
        
        insights = evaluator.get_model_insights(metrics)
        
        assert isinstance(insights, list)
        assert len(insights) > 0
        assert any("Model accuracy needs improvement" in insight for insight in insights)
        assert any("Low F1 score" in insight for insight in insights)
        assert any("Poor performance on class" in insight for insight in insights)
        assert any("Model may need calibration" in insight for insight in insights)
    
    def test_get_model_insights_mixed_performance(self, evaluator):
        """Test model insights for mixed performance."""
        metrics = EvaluationMetrics(
            accuracy=0.85,
            precision=0.82,
            recall=0.88,
            f1_score=0.85,
            precision_per_class={"approved": 0.90, "rejected": 0.85, "manual_review": 0.45},
            recall_per_class={"approved": 0.85, "rejected": 0.90, "manual_review": 0.80},
            f1_per_class={"approved": 0.87, "rejected": 0.87, "manual_review": 0.58},
            confusion_matrix=np.array([[85, 5, 10], [5, 90, 5], [15, 5, 80]]),
            calibration_error=0.08
        )
        
        insights = evaluator.get_model_insights(metrics)
        
        assert isinstance(insights, list)
        assert len(insights) > 0
        assert any("Good overall accuracy" in insight for insight in insights)
        assert any("Strong F1 score" in insight for insight in insights)
        assert any("Poor performance on class 'manual_review'" in insight for insight in insights)
