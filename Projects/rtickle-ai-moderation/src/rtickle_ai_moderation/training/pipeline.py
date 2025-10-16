"""Training pipeline for AI moderation models."""

import json
import logging
import os
from typing import Dict, Any, Optional, Tuple, List
from pathlib import Path
from datetime import datetime

import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data_preprocessing import DataPreprocessor, PreprocessingConfig
from .model_training import ModelTrainer, TrainingConfig
from .model_evaluation import ModelEvaluator, EvaluationMetrics

logger = logging.getLogger(__name__)


class TrainingPipeline:
    """Complete training pipeline for AI moderation models."""
    
    def __init__(self, preprocessing_config: PreprocessingConfig, 
                 training_config: TrainingConfig):
        self.preprocessing_config = preprocessing_config
        self.training_config = training_config
        
        self.preprocessor = DataPreprocessor(preprocessing_config)
        self.trainer = ModelTrainer(training_config)
        self.evaluator = None  # Will be set after preprocessing
        
        # Pipeline state
        self.train_data = None
        self.val_data = None
        self.test_data = None
        self.metadata = None
        self.training_results = None
        self.evaluation_results = None
        
    def run_pipeline(self, data: pd.DataFrame, 
                    output_dir: str = "./training_output") -> Dict[str, Any]:
        """Run the complete training pipeline."""
        logger.info("Starting training pipeline")
        
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Step 1: Data Preprocessing
        logger.info("Step 1: Data Preprocessing")
        self.train_data, self.val_data, self.test_data, self.metadata = self.preprocessor.preprocess(data)
        
        # Save preprocessed data
        self.preprocessor.save_preprocessed_data(
            self.train_data, self.val_data, self.test_data, 
            self.metadata, str(output_path / "preprocessed_data")
        )
        
        # Step 2: Model Training
        logger.info("Step 2: Model Training")
        self.training_results = self.trainer.train(
            self.train_data, self.val_data, self.test_data,
            class_weights=self.metadata.get("class_weights")
        )
        
        # Step 3: Model Evaluation
        logger.info("Step 3: Model Evaluation")
        self.evaluator = ModelEvaluator(self.metadata["label_mapping"])
        self.evaluation_results = self._evaluate_model()
        
        # Step 4: Save Results
        logger.info("Step 4: Saving Results")
        pipeline_results = self._save_pipeline_results(output_path)
        
        logger.info("Training pipeline completed successfully")
        
        return pipeline_results
    
    def _evaluate_model(self) -> Dict[str, Any]:
        """Evaluate the trained model."""
        # Load the best model
        model_path = Path(self.training_config.output_dir)
        self.trainer.load_model(str(model_path))
        
        # Evaluate on test set
        test_metrics = self.evaluator.evaluate_model(
            self.trainer.model,
            self.trainer.tokenizer,
            self.test_data
        )
        
        # Generate classification report
        test_predictions, _ = self.trainer.predict(self.test_data["content"].tolist())
        classification_report = self.evaluator.generate_classification_report(
            self.test_data["label_encoded"].tolist(),
            test_predictions
        )
        
        # Get model insights
        insights = self.evaluator.get_model_insights(test_metrics)
        
        return {
            "test_metrics": test_metrics,
            "classification_report": classification_report,
            "insights": insights,
            "model_info": self.trainer.get_model_info()
        }
    
    def _save_pipeline_results(self, output_path: Path) -> Dict[str, Any]:
        """Save all pipeline results."""
        # Prepare results summary
        results = {
            "pipeline_info": {
                "timestamp": datetime.now().isoformat(),
                "preprocessing_config": self.preprocessing_config.__dict__,
                "training_config": self.training_config.__dict__
            },
            "data_info": {
                "total_samples": self.metadata["total_samples"],
                "train_samples": self.metadata["train_samples"],
                "val_samples": self.metadata["val_samples"],
                "test_samples": self.metadata["test_samples"],
                "label_mapping": self.metadata["label_mapping"],
                "class_weights": self.metadata["class_weights"]
            },
            "training_results": self.training_results,
            "evaluation_results": {
                "test_metrics": self.evaluation_results["test_metrics"].to_dict(),
                "classification_report": self.evaluation_results["classification_report"],
                "insights": self.evaluation_results["insights"],
                "model_info": self.evaluation_results["model_info"]
            }
        }
        
        # Save results
        with open(output_path / "pipeline_results.json", "w") as f:
            json.dump(results, f, indent=2, default=str)
        
        # Save evaluation report
        self.evaluator.save_evaluation_report(
            self.evaluation_results["test_metrics"],
            self.evaluation_results["classification_report"],
            str(output_path / "evaluation_report")
        )
        
        # Save model
        model_output_path = output_path / "final_model"
        self.trainer.save_model(str(model_output_path))
        
        logger.info(f"Pipeline results saved to {output_path}")
        
        return results
    
    def load_pipeline_results(self, results_path: str) -> Dict[str, Any]:
        """Load pipeline results from file."""
        with open(results_path, "r") as f:
            results = json.load(f)
        
        logger.info(f"Pipeline results loaded from {results_path}")
        return results
    
    def compare_with_baseline(self, baseline_results: Dict[str, Any]) -> Dict[str, Any]:
        """Compare current model with baseline."""
        if self.evaluation_results is None:
            raise ValueError("Model must be evaluated before comparison")
        
        current_metrics = self.evaluation_results["test_metrics"]
        baseline_metrics = baseline_results.get("evaluation_results", {}).get("test_metrics", {})
        
        comparison = {
            "current_model": {
                "accuracy": current_metrics.accuracy,
                "precision": current_metrics.precision,
                "recall": current_metrics.recall,
                "f1_score": current_metrics.f1_score
            },
            "baseline_model": {
                "accuracy": baseline_metrics.get("accuracy", 0),
                "precision": baseline_metrics.get("precision", 0),
                "recall": baseline_metrics.get("recall", 0),
                "f1_score": baseline_metrics.get("f1_score", 0)
            },
            "improvements": {
                "accuracy": current_metrics.accuracy - baseline_metrics.get("accuracy", 0),
                "precision": current_metrics.precision - baseline_metrics.get("precision", 0),
                "recall": current_metrics.recall - baseline_metrics.get("recall", 0),
                "f1_score": current_metrics.f1_score - baseline_metrics.get("f1_score", 0)
            }
        }
        
        # Determine if model is better
        f1_improvement = comparison["improvements"]["f1_score"]
        if f1_improvement > 0.01:  # 1% improvement threshold
            comparison["verdict"] = "Current model is better"
        elif f1_improvement < -0.01:
            comparison["verdict"] = "Baseline model is better"
        else:
            comparison["verdict"] = "Models are comparable"
        
        return comparison
    
    def get_training_summary(self) -> Dict[str, Any]:
        """Get summary of training process."""
        if self.training_results is None:
            return {"status": "not_trained"}
        
        return {
            "status": "completed",
            "data_info": {
                "total_samples": self.metadata["total_samples"],
                "train_samples": self.metadata["train_samples"],
                "val_samples": self.metadata["val_samples"],
                "test_samples": self.metadata["test_samples"]
            },
            "training_info": {
                "final_train_loss": self.training_results["train_loss"],
                "test_accuracy": self.evaluation_results["test_metrics"].accuracy,
                "test_f1": self.evaluation_results["test_metrics"].f1_score
            },
            "model_info": self.evaluation_results["model_info"]
        }
    
    def export_for_sagemaker(self, output_path: str) -> None:
        """Export model and code for SageMaker deployment."""
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Copy model files
        model_path = Path(self.training_config.output_dir)
        sagemaker_model_path = output_path / "model"
        sagemaker_model_path.mkdir(exist_ok=True)
        
        # Copy model artifacts
        import shutil
        shutil.copytree(model_path, sagemaker_model_path, dirs_exist_ok=True)
        
        # Create inference script
        inference_script = self._create_inference_script()
        with open(output_path / "inference.py", "w") as f:
            f.write(inference_script)
        
        # Create requirements file
        requirements = [
            "torch>=1.9.0",
            "transformers>=4.20.0",
            "numpy>=1.21.0",
            "pandas>=1.3.0",
            "scikit-learn>=1.0.0"
        ]
        
        with open(output_path / "requirements.txt", "w") as f:
            f.write("\n".join(requirements))
        
        # Create model configuration
        model_config = {
            "model_name": self.training_config.model_name,
            "num_labels": self.training_config.num_labels,
            "max_length": self.training_config.max_length,
            "label_mapping": self.metadata["label_mapping"]
        }
        
        with open(output_path / "model_config.json", "w") as f:
            json.dump(model_config, f, indent=2)
        
        logger.info(f"Model exported for SageMaker deployment to {output_path}")
    
    def _create_inference_script(self) -> str:
        """Create SageMaker inference script."""
        return '''
import json
import logging
import os
from typing import Dict, Any, List

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel, AutoConfig

logger = logging.getLogger(__name__)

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
            
        return {
            "loss": loss,
            "logits": logits,
            "hidden_states": outputs.hidden_states,
            "attentions": outputs.attentions
        }

def model_fn(model_dir: str):
    """Load model for SageMaker inference."""
    logger.info(f"Loading model from {model_dir}")
    
    # Load model configuration
    with open(os.path.join(model_dir, "model_config.json"), "r") as f:
        config = json.load(f)
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    
    # Load model
    model = ModerationBERTModel(
        model_name=config["model_name"],
        num_labels=config["num_labels"]
    )
    model.load_state_dict(torch.load(os.path.join(model_dir, "pytorch_model.bin")))
    model.eval()
    
    return {
        "model": model,
        "tokenizer": tokenizer,
        "config": config
    }

def input_fn(request_body: str, content_type: str = "application/json"):
    """Parse input data."""
    if content_type == "application/json":
        data = json.loads(request_body)
        return data.get("text", "")
    else:
        raise ValueError(f"Unsupported content type: {content_type}")

def predict_fn(input_data: str, model_info: Dict[str, Any]):
    """Make prediction."""
    model = model_info["model"]
    tokenizer = model_info["tokenizer"]
    config = model_info["config"]
    
    # Tokenize input
    encoding = tokenizer(
        input_data,
        truncation=True,
        padding="max_length",
        max_length=config["max_length"],
        return_tensors="pt"
    )
    
    # Make prediction
    with torch.no_grad():
        outputs = model(**encoding)
        logits = outputs["logits"]
        probs = torch.softmax(logits, dim=-1)
        
        predicted_class = torch.argmax(logits, dim=-1).item()
        confidence = torch.max(probs, dim=-1)[0].item()
        
        # Map to label name
        reverse_mapping = {v: k for k, v in config["label_mapping"].items()}
        predicted_label = reverse_mapping[predicted_class]
    
    return {
        "prediction": predicted_label,
        "confidence": confidence,
        "class_probabilities": probs.tolist()[0]
    }

def output_fn(prediction: Dict[str, Any], accept: str = "application/json"):
    """Format output."""
    if accept == "application/json":
        return json.dumps(prediction)
    else:
        raise ValueError(f"Unsupported accept type: {accept}")
'''
    
    def validate_pipeline(self) -> Tuple[bool, List[str]]:
        """Validate pipeline configuration and state."""
        errors = []
        
        # Validate configurations
        if self.preprocessing_config.train_ratio + self.preprocessing_config.val_ratio + self.preprocessing_config.test_ratio != 1.0:
            errors.append("Data split ratios must sum to 1.0")
        
        if self.training_config.num_epochs <= 0:
            errors.append("Number of epochs must be positive")
        
        if self.training_config.batch_size <= 0:
            errors.append("Batch size must be positive")
        
        if self.training_config.learning_rate <= 0:
            errors.append("Learning rate must be positive")
        
        # Validate pipeline state
        if self.train_data is None:
            errors.append("Training data not loaded")
        
        if self.val_data is None:
            errors.append("Validation data not loaded")
        
        if self.test_data is None:
            errors.append("Test data not loaded")
        
        return len(errors) == 0, errors
