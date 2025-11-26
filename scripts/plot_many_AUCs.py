#!/usr/bin/env python3

import os
import keras
import tqdm
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc
from tornet.data.loader import get_dataloader
from tornet.metrics.keras import metrics as tfm
from tornet.models.keras.layers import CoordConv2D
import argparse
import logging
logging.basicConfig(level=logging.INFO)
data_root = os.environ['TORNET_ROOT']
logging.info('TORNET_ROOT=' + data_root)


def load_models_from_path(model_path):
    """
    Load model(s) from directory or single file.
    
    Returns:
        List of loaded Keras models
    """
    models = []
    
    if os.path.isdir(model_path):
        model_files = sorted([f for f in os.listdir(model_path) if f.endswith('.keras')])
        if len(model_files) == 0:
            raise ValueError(f"No .keras files found in directory: {model_path}")
        
        logging.info(f"Found {len(model_files)} model(s) in {model_path}")
        
        for model_file in model_files:
            full_path = os.path.join(model_path, model_file)
            logging.info(f"  Loading: {model_file}")
            model = keras.saving.load_model(
                full_path,
                custom_objects={'CoordConv2D': CoordConv2D},
                compile=False
            )
            models.append(model)
    
    elif os.path.isfile(model_path):
        logging.info(f"Loading single model: {os.path.basename(model_path)}")
        model = keras.saving.load_model(
            model_path,
            custom_objects={'CoordConv2D': CoordConv2D},
            compile=False
        )
        models.append(model)
    
    else:
        raise FileNotFoundError(f"Model path not found: {model_path}")
    
    logging.info(f"Successfully loaded {len(models)} model(s)\n")
    return models


def get_predictions(models, dataloader, ensemble=False):
    """
    Get predictions from model
    Args:
        models: List of Keras models
        dataloader: Data loader
        ensemble: If True, average predictions across models
    Returns:
        y_true: True labels
        y_pred_logits: Predicted logits
    """
    y_true = []
    y_pred_logits = []
    
    for batch in tqdm.tqdm(dataloader):
        x_batch, y_batch = batch
        
        if ensemble and len(models) > 1:
            # Average predictions across all models
            predictions = []
            for model in models:
                pred = model.predict_on_batch(x_batch)
                predictions.append(pred)
            batch_pred = np.mean(predictions, axis=0)
        else:
            # Single model prediction
            batch_pred = models[0].predict_on_batch(x_batch)
        
        y_true.append(y_batch.numpy() if hasattr(y_batch, 'numpy') else y_batch)
        y_pred_logits.append(batch_pred)
    
    y_true = np.concatenate(y_true, axis=0)
    y_pred_logits = np.concatenate(y_pred_logits, axis=0)
    
    return y_true, y_pred_logits


def plot_roc_curves(results_dict, output_plot):
    """
    Args:
        results_dict: Dictionary with format:
        {'Model Name': (y_true, y_pred_logits), ...}
        output_plot: Path to save plot
    """
    sns.set_style("whitegrid")
    plt.figure(figsize=(10, 8))
    
    colors = ['darkorange', 'green', 'red', 'purple', 'brown']
    
    for idx, (model_name, (y_true, y_pred_logits)) in enumerate(results_dict.items()):
        # Convert logits to probabilities
        y_pred_probs = 1 / (1 + np.exp(-y_pred_logits))
        
        # Compute ROC curve
        fpr, tpr, _ = roc_curve(y_true, y_pred_probs)
        roc_auc = auc(fpr, tpr)
        
        logging.info(f"{model_name} AUC: {roc_auc:.4f}")
        
        # Plot ROC curve
        color = colors[idx % len(colors)]
        plt.plot(fpr, tpr, color=color, lw=2, 
                 label=f'{model_name} (AUC = {roc_auc:.4f})')
    
    # Plot random classifier
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
             label='Random classifier')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=14)
    plt.ylabel('True Positive Rate', fontsize=14)
    plt.title('ROC Curves - Tornado Detection', fontsize=16, fontweight='bold')
    plt.legend(loc="lower right", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(output_plot, dpi=300, bbox_inches='tight')
    logging.info(f"ROC curves saved to {output_plot}")
    plt.close()


def evaluate_models(models, dataloader, ensemble=False):
    """
    Evaluate models and return metrics.
    """
    from_logits = True
    metric_instances = [
        keras.metrics.AUC(from_logits=from_logits, name='AUC', num_thresholds=2000),
        keras.metrics.AUC(from_logits=from_logits, curve='PR', name='AUCPR', num_thresholds=2000),
        tfm.BinaryAccuracy(from_logits=from_logits, name='BinaryAccuracy'),
        tfm.Precision(from_logits=from_logits, name='Precision'),
        tfm.Recall(from_logits=from_logits, name='Recall'),
        tfm.F1Score(from_logits=from_logits, name='F1')
    ]
    
    # Reset metrics
    for metric in metric_instances:
        metric.reset_state()

    for batch in tqdm.tqdm(dataloader):
        x, y = batch
        
        if ensemble and len(models) > 1:
            # Ensemble prediction (average logits)
            predictions = []
            for model in models:
                pred = model(x, training=False)
                predictions.append(pred)
            y_pred = keras.ops.mean(keras.ops.stack(predictions, axis=0), axis=0)
        else:
            # Single model
            y_pred = models[0](x, training=False)
        
        # Update metrics
        for metric in metric_instances:
            metric.update_state(y, y_pred)
    
    # Get results
    results = {metric.name: float(metric.result()) for metric in metric_instances}
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Compare baseline and ensemble models with ROC curves"
    )
    parser.add_argument(
        "--baseline_model",
        help="Path to baseline model (.keras file)",
        required=True
    )
    parser.add_argument(
        "--ensemble_models",
        help="Path to directory containing ensemble .keras files",
        required=True
    )
    parser.add_argument(
        "--dataloader",
        help='Which data loader to use for loading test data',
        default="torch",
        choices=["keras", "tensorflow", "tensorflow-tfds", "torch", "torch-tfds"],
    )
    parser.add_argument(
        "--output_plot",
        help="Path to save ROC curve comparison plot",
        default="roc_comparison.png"
    )
    args = parser.parse_args()

    logging.info(f"Using {keras.config.backend()} backend")
    logging.info(f"Using {args.dataloader} dataloader\n")

    # Load baseline model
    logging.info("loading baseline model")
    baseline_models = load_models_from_path(args.baseline_model)
    
    # Load ensemble models
    logging.info("loading ens models")
    ensemble_models = load_models_from_path(args.ensemble_models)

    # Set up data loader
    test_years = range(2013, 2023)

    # Collect predictions for ROC curves
    results_dict = {}
    
    # Baseline predictions
    logging.info("Baseline pred")
    
    ds_test_baseline = get_dataloader(
        args.dataloader, data_root, test_years, "test", 64,
        select_keys=list(baseline_models[0].input.keys())
    )
    y_true_baseline, y_pred_baseline = get_predictions(baseline_models, ds_test_baseline, ensemble=False)
    results_dict['Baseline'] = (y_true_baseline, y_pred_baseline)
    
    # Ensemble predictions
    logging.info(f"Ens pred, ({len(ensemble_models)} models)")
    
    ds_test_ensemble = get_dataloader(
        args.dataloader, data_root, test_years, "test", 64,
        select_keys=list(ensemble_models[0].input.keys())
    )
    y_true_ensemble, y_pred_ensemble = get_predictions(ensemble_models, ds_test_ensemble, ensemble=True)
    results_dict[f'Ensemble ({len(ensemble_models)} models)'] = (y_true_ensemble, y_pred_ensemble)

    # Plot ROC curves
    plot_roc_curves(results_dict, args.output_plot)
    
    # Baseline metrics
    ds_test_baseline2 = get_dataloader(
        args.dataloader, data_root, test_years, "test", 64,
        select_keys=list(baseline_models[0].input.keys())
    )
    baseline_scores = evaluate_models(baseline_models, ds_test_baseline2, ensemble=False)
    
    logging.info("Baseline metrics")
    for metric_name, value in baseline_scores.items():
        logging.info(f"  {metric_name:20s}: {value:.4f}")
    
    # Ensemble metrics
    ds_test_ensemble2 = get_dataloader(
        args.dataloader, data_root, test_years, "test", 64,
        select_keys=list(ensemble_models[0].input.keys())
    )
    ensemble_scores = evaluate_models(ensemble_models, ds_test_ensemble2, ensemble=True)\
    
    logging.info(f"Ensemble metrics")
    logging.info("-"*70)
    for metric_name, value in ensemble_scores.items():
        logging.info(f"  {metric_name:20s}: {value:.4f}")

if __name__ == '__main__':
    main()