"""Model evaluation for AI moderation models."""

import json
import logging
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    precision_recall_curve, roc_curve
)
from sklearn.calibration import calibration_curve
import torch
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


@dataclass
class EvaluationMetrics:
    """Container for evaluation metrics."""
    
    # Overall metrics
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    
    # Per-class metrics
    precision_per_class: Dict[str, float]
    recall_per_class: Dict[str, float]
    f1_per_class: Dict[str, float]
    
    # Confusion matrix
    confusion_matrix: np.ndarray
    
    # Additional metrics
    auc_score: Optional[float] = None
    calibration_error: Optional[float] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1_score": self.f1_score,
            "precision_per_class": self.precision_per_class,
            "recall_per_class": self.recall_per_class,
            "f1_per_class": self.f1_per_class,
            "confusion_matrix": self.confusion_matrix.tolist(),
            "auc_score": self.auc_score,
            "calibration_error": self.calibration_error
        }


class ModelEvaluator:
    """Evaluator for AI moderation models."""
    
    def __init__(self, label_mapping: Dict[str, int]):
        self.label_mapping = label_mapping
        self.reverse_label_mapping = {v: k for k, v in label_mapping.items()}
        
    def evaluate_model(self, model, tokenizer, test_data: pd.DataFrame, 
                      batch_size: int = 32, device: str = "cpu") -> EvaluationMetrics:
        """Evaluate model on test data."""
        logger.info("Starting model evaluation")
        
        # Prepare data
        texts = test_data["content"].tolist()
        true_labels = test_data["label_encoded"].tolist()
        
        # Get predictions
        predictions, probabilities = self._get_predictions(
            model, tokenizer, texts, batch_size, device
        )
        
        # Calculate metrics
        metrics = self._calculate_metrics(true_labels, predictions, probabilities)
        
        logger.info(f"Evaluation completed. Accuracy: {metrics.accuracy:.4f}, F1: {metrics.f1_score:.4f}")
        
        return metrics
    
    def _get_predictions(self, model, tokenizer, texts: List[str], 
                        batch_size: int, device: str) -> Tuple[List[int], List[float]]:
        """Get model predictions."""
        model.eval()
        predictions = []
        probabilities = []
        
        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            # Tokenize batch
            encodings = tokenizer(
                batch_texts,
                truncation=True,
                padding=True,
                max_length=512,
                return_tensors="pt"
            )
            
            # Move to device
            encodings = {k: v.to(device) for k, v in encodings.items()}
            
            # Get predictions
            with torch.no_grad():
                outputs = model(**encodings)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=-1)
                
                batch_preds = torch.argmax(logits, dim=-1).cpu().numpy()
                batch_probs = torch.max(probs, dim=-1)[0].cpu().numpy()
                
                predictions.extend(batch_preds.tolist())
                probabilities.extend(batch_probs.tolist())
                
        return predictions, probabilities
    
    def _calculate_metrics(self, true_labels: List[int], predictions: List[int], 
                          probabilities: List[float]) -> EvaluationMetrics:
        """Calculate evaluation metrics."""
        # Overall metrics
        accuracy = accuracy_score(true_labels, predictions)
        precision = precision_score(true_labels, predictions, average="weighted")
        recall = recall_score(true_labels, predictions, average="weighted")
        f1 = f1_score(true_labels, predictions, average="weighted")
        
        # Per-class metrics
        precision_per_class = precision_score(true_labels, predictions, average=None)
        recall_per_class = recall_score(true_labels, predictions, average=None)
        f1_per_class = f1_score(true_labels, predictions, average=None)
        
        # Convert to dictionaries with label names
        precision_dict = {
            self.reverse_label_mapping[i]: float(precision_per_class[i])
            for i in range(len(precision_per_class))
        }
        recall_dict = {
            self.reverse_label_mapping[i]: float(recall_per_class[i])
            for i in range(len(recall_per_class))
        }
        f1_dict = {
            self.reverse_label_mapping[i]: float(f1_per_class[i])
            for i in range(len(f1_per_class))
        }
        
        # Confusion matrix
        cm = confusion_matrix(true_labels, predictions)
        
        # AUC score (if binary classification)
        auc_score = None
        if len(self.label_mapping) == 2:
            try:
                auc_score = roc_auc_score(true_labels, probabilities)
            except ValueError:
                logger.warning("Could not calculate AUC score")
        
        # Calibration error
        calibration_error = self._calculate_calibration_error(true_labels, probabilities)
        
        return EvaluationMetrics(
            accuracy=float(accuracy),
            precision=float(precision),
            recall=float(recall),
            f1_score=float(f1),
            precision_per_class=precision_dict,
            recall_per_class=recall_dict,
            f1_per_class=f1_dict,
            confusion_matrix=cm,
            auc_score=auc_score,
            calibration_error=calibration_error
        )
    
    def _calculate_calibration_error(self, true_labels: List[int], 
                                   probabilities: List[float]) -> float:
        """Calculate calibration error."""
        try:
            # Convert to binary for calibration curve
            if len(self.label_mapping) == 2:
                # Binary classification
                fraction_of_positives, mean_predicted_value = calibration_curve(
                    true_labels, probabilities, n_bins=10
                )
            else:
                # Multi-class: use max probability as confidence
                max_probs = probabilities
                # Convert to binary: 1 if prediction is correct, 0 otherwise
                predictions = [1 if prob > 0.5 else 0 for prob in max_probs]
                fraction_of_positives, mean_predicted_value = calibration_curve(
                    predictions, max_probs, n_bins=10
                )
            
            # Calculate expected calibration error
            ece = np.mean(np.abs(fraction_of_positives - mean_predicted_value))
            return float(ece)
            
        except Exception as e:
            logger.warning(f"Could not calculate calibration error: {e}")
            return None
    
    def generate_classification_report(self, true_labels: List[int], 
                                     predictions: List[int]) -> str:
        """Generate detailed classification report."""
        target_names = [self.reverse_label_mapping[i] for i in range(len(self.label_mapping))]
        return classification_report(true_labels, predictions, target_names=target_names)
    
    def plot_confusion_matrix(self, metrics: EvaluationMetrics, 
                            save_path: Optional[str] = None) -> None:
        """Plot confusion matrix."""
        plt.figure(figsize=(8, 6))
        
        # Create labels for the matrix
        labels = [self.reverse_label_mapping[i] for i in range(len(self.label_mapping))]
        
        # Plot confusion matrix
        sns.heatmap(
            metrics.confusion_matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels
        )
        
        plt.title("Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Confusion matrix saved to {save_path}")
        
        plt.show()
    
    def plot_metrics_comparison(self, metrics_dict: Dict[str, EvaluationMetrics], 
                              save_path: Optional[str] = None) -> None:
        """Plot metrics comparison across different models/configurations."""
        models = list(metrics_dict.keys())
        metrics_names = ["accuracy", "precision", "recall", "f1_score"]
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        
        for i, metric_name in enumerate(metrics_names):
            values = [getattr(metrics_dict[model], metric_name) for model in models]
            
            axes[i].bar(models, values)
            axes[i].set_title(f"{metric_name.replace('_', ' ').title()}")
            axes[i].set_ylabel("Score")
            axes[i].set_ylim(0, 1)
            
            # Add value labels on bars
            for j, v in enumerate(values):
                axes[i].text(j, v + 0.01, f"{v:.3f}", ha="center")
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Metrics comparison saved to {save_path}")
        
        plt.show()
    
    def plot_precision_recall_curve(self, true_labels: List[int], 
                                  probabilities: List[float],
                                  save_path: Optional[str] = None) -> None:
        """Plot precision-recall curve."""
        if len(self.label_mapping) != 2:
            logger.warning("Precision-recall curve only available for binary classification")
            return
        
        precision, recall, thresholds = precision_recall_curve(true_labels, probabilities)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, marker=".", label="Precision-Recall Curve")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curve")
        plt.legend()
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Precision-recall curve saved to {save_path}")
        
        plt.show()
    
    def plot_roc_curve(self, true_labels: List[int], probabilities: List[float],
                      save_path: Optional[str] = None) -> None:
        """Plot ROC curve."""
        if len(self.label_mapping) != 2:
            logger.warning("ROC curve only available for binary classification")
            return
        
        fpr, tpr, thresholds = roc_curve(true_labels, probabilities)
        auc = roc_auc_score(true_labels, probabilities)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, marker=".", label=f"ROC Curve (AUC = {auc:.3f})")
        plt.plot([0, 1], [0, 1], "k--", label="Random")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend()
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"ROC curve saved to {save_path}")
        
        plt.show()
    
    def save_evaluation_report(self, metrics: EvaluationMetrics, 
                             classification_report: str,
                             output_path: str) -> None:
        """Save comprehensive evaluation report."""
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save metrics as JSON
        with open(output_path / "evaluation_metrics.json", "w") as f:
            json.dump(metrics.to_dict(), f, indent=2)
        
        # Save classification report
        with open(output_path / "classification_report.txt", "w") as f:
            f.write(classification_report)
        
        # Save confusion matrix plot
        self.plot_confusion_matrix(metrics, str(output_path / "confusion_matrix.png"))
        
        logger.info(f"Evaluation report saved to {output_path}")
    
    def compare_models(self, model_results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
        """Compare multiple models and return comparison DataFrame."""
        comparison_data = []
        
        for model_name, results in model_results.items():
            metrics = results.get("metrics", {})
            comparison_data.append({
                "Model": model_name,
                "Accuracy": metrics.get("accuracy", 0),
                "Precision": metrics.get("precision", 0),
                "Recall": metrics.get("recall", 0),
                "F1-Score": metrics.get("f1_score", 0),
                "AUC": metrics.get("auc_score", 0),
                "Calibration Error": metrics.get("calibration_error", 0)
            })
        
        df = pd.DataFrame(comparison_data)
        df = df.sort_values("F1-Score", ascending=False)
        
        return df
    
    def get_model_insights(self, metrics: EvaluationMetrics) -> List[str]:
        """Get insights about model performance."""
        insights = []
        
        # Overall performance
        if metrics.accuracy > 0.9:
            insights.append("Excellent overall accuracy (>90%)")
        elif metrics.accuracy > 0.8:
            insights.append("Good overall accuracy (>80%)")
        else:
            insights.append("Model accuracy needs improvement (<80%)")
        
        # F1 score
        if metrics.f1_score > 0.85:
            insights.append("Strong F1 score indicates good balance of precision and recall")
        elif metrics.f1_score > 0.7:
            insights.append("Moderate F1 score - consider tuning for better balance")
        else:
            insights.append("Low F1 score - model may be biased towards precision or recall")
        
        # Per-class analysis
        for class_name, f1 in metrics.f1_per_class.items():
            if f1 < 0.5:
                insights.append(f"Poor performance on class '{class_name}' (F1 < 0.5)")
            elif f1 > 0.9:
                insights.append(f"Excellent performance on class '{class_name}' (F1 > 0.9)")
        
        # Calibration
        if metrics.calibration_error is not None:
            if metrics.calibration_error < 0.1:
                insights.append("Well-calibrated model (calibration error < 0.1)")
            else:
                insights.append("Model may need calibration (calibration error > 0.1)")
        
        return insights
