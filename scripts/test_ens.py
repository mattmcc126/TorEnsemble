import os
import keras
import numpy as np
from tqdm import tqdm
from tornet.data.loader import get_dataloader
from tornet.metrics.keras import metrics as tfm
from tornet.models.keras.layers import CoordConv2D
import argparse
import logging
logging.basicConfig(level=logging.INFO)
data_root = os.environ['TORNET_ROOT']
logging.info('TORNET_ROOT=' + data_root)


def load_models_from_directory(model_path):
    """
    Load all .keras model files from directory or single model file.
    Args:
        model_path: Path to directory containing .keras files or single .keras file
    Returns:
        List of loaded Keras models
    """
    models = []
    
    # Check if path is a directory or single file
    if os.path.isdir(model_path):
        # Load all .keras files from directory
        model_files = sorted([f for f in os.listdir(model_path) if f.endswith('.keras')])
        
        if len(model_files) == 0:
            raise ValueError(f"No .keras files found in directory: {model_path}")
        
        logging.info(f"Found {len(model_files)} model(s) in {model_path}")
        
        for model_file in model_files:
            full_path = os.path.join(model_path, model_file)
            logging.info(f"Loading model: {model_file}")
            model = keras.saving.load_model(
                full_path,
                compile=False
            )
            models.append(model)
    
    elif os.path.isfile(model_path):
        # Single model file
        logging.info(f"Loading single model: {model_path}")
        model = keras.saving.load_model(
            model_path,
            compile=False
        )
        models.append(model)
    
    else:
        raise FileNotFoundError(f"Model path not found: {model_path}")
    
    logging.info(f"Successfully loaded {len(models)} model(s)")
    return models


def ensemble_predict(models, x):
    """
    Get ensemble prediction by averaging logits from all models.
    Args:
        models: List of Keras models
        x: Input data (dict or tensor)
    Returns:
        Averaged predictions (logits)
    """
    predictions = []
    for model in models:
        pred = model(x, training=False)
        predictions.append(pred)
    # Average the logits (before sigmoid activation)
    ensemble_pred = keras.ops.mean(keras.ops.stack(predictions, axis=0), axis=0)
    return ensemble_pred


def evaluate_ensemble(models, dataloader, from_logits=True):
    """
    Evaluate ensemble by averaging predictions across all models.
    Args:
        models: List of Keras models
        dataloader: Test data loader
        from_logits: Whether predictions are logits
    Returns:
        Dictionary of metric results
    """
    # Initialize metrics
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
    
    # Iterate through test set
    logging.info("Evaluating ensemble on test set")
    num_batches = 0
    
    for batch in tqdm(dataloader):
        x, y = batch
        
        # Get ensemble predictions (averaged logits)
        y_pred = ensemble_predict(models, x)
        
        # Update metrics with ensemble predictions
        for metric in metric_instances:
            metric.update_state(y, y_pred)
        
        num_batches += 1
    
    logging.info(f"Processed {num_batches} batches")
    
    # Get final results
    results = {metric.name: float(metric.result()) for metric in metric_instances}
    
    return results


def main():

    parser = argparse.ArgumentParser(
        description="Test tornado detection model(s). Supports single model or ensemble."
    )
    parser.add_argument(
        "--model_path",
        help="Path to pretrained model (.keras file) or directory of models for ensemble",
        default=None
    )
    parser.add_argument(
        "--dataloader",
        help='Which data loader to use for loading test data',
        default="keras",
        choices=["keras", "tensorflow", "tensorflow-tfds", "torch", "torch-tfds"],
    )
    args = parser.parse_args()
    trained_model_path = args.model_path
    dataloader = args.dataloader

    logging.info(f"Using {keras.config.backend()} backend")
    logging.info(f"Using {dataloader} dataloader")

    if ("tfds" in dataloader) and ('TFDS_DATA_DIR' in os.environ):
        logging.info('Using TFDS dataset location at ' + os.environ['TFDS_DATA_DIR'])
    
    # Load model(s) - automatically handles single model or directory of models
    models = load_models_from_directory(trained_model_path)
    
    # Determine if we're using an ensemble
    is_ensemble = len(models) > 1
    
    if is_ensemble:
        logging.info(f"Running ens evaluation with {len(models)} models")
    else:
        logging.info("Running single model evaluation")

    ## Set up data loader
    test_years = range(2013, 2023)
    ds_test = get_dataloader(
        dataloader,
        data_root,
        test_years,
        "test",
        64,
        select_keys=list(models[0].input.keys())
    )

    # Compute metrics
    from_logits = True
    
    if is_ensemble:
        # Use ensemble evaluation (averages predictions)
        scores = evaluate_ensemble(models, ds_test, from_logits=from_logits)
    else:
        # Use standard single model evaluation
        metrics_list = [
            keras.metrics.AUC(from_logits=from_logits, name='AUC', num_thresholds=2000),
            keras.metrics.AUC(from_logits=from_logits, curve='PR', name='AUCPR', num_thresholds=2000),
            tfm.BinaryAccuracy(from_logits=from_logits, name='BinaryAccuracy'),
            tfm.Precision(from_logits=from_logits, name='Precision'),
            tfm.Recall(from_logits=from_logits, name='Recall'),
            tfm.F1Score(from_logits=from_logits, name='F1')
        ]
        models[0].compile(metrics=metrics_list)
        
        eval_scores = models[0].evaluate(ds_test)
        scores = {m.name: eval_scores[k+1] for k, m in enumerate(metrics_list)}

    # Print results
    if is_ensemble:
        logging.info(f"Ensemble results ({len(models)} models)")
    else:
        logging.info("Single model results")
    for metric_name, value in scores.items():
        logging.info(f"{metric_name}: {value:.4f}")

 
if __name__ == '__main__':
    main()