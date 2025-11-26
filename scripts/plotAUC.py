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
data_root=os.environ['TORNET_ROOT']
logging.info('TORNET_ROOT='+data_root)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path",
                        help="Pretrained model to test (.keras)",
                        default=None)
    parser.add_argument(
        "--dataloader",
        help='Which data loader to use for loading test data',
        default="torch", 
        choices=["keras", "tensorflow", "tensorflow-tfds", "torch", "torch-tfds"],
    )
    parser.add_argument("--output_plot",
                        help="Path to save ROC curve plot",
                        default="roc_curve.png")
    args = parser.parse_args()

    trained_model = args.model_path
    if trained_model is None:
        logging.error(f"No trained model provided")
        exit(2)
        
    dataloader = args.dataloader

    logging.info(f"Using {keras.config.backend()} backend")
    logging.info(f"Using {dataloader} dataloader")

    if ("tfds" in dataloader) and ('TFDS_DATA_DIR' in os.environ):
        logging.info('Using TFDS dataset location at '+os.environ['TFDS_DATA_DIR'])
    
    # load model with custom objects
    model = keras.saving.load_model(trained_model, compile=False)

    ## Set up data loader
    test_years = range(2013,2023)
    ds_test = get_dataloader(dataloader, 
                             data_root, 
                             test_years, 
                             "test", 
                             64,
                             select_keys=list(model.input.keys()))

    # Collect predictions and true labels
    y_true = []
    y_pred_logits = []
    
    logging.info("Collecting preds")
    for batch in tqdm.tqdm(ds_test):
        x_batch, y_batch = batch
        predictions = model.predict_on_batch(x_batch)
        
        y_true.append(y_batch.numpy() if hasattr(y_batch, 'numpy') else y_batch)
        y_pred_logits.append(predictions)
    
    # Concatenate all batches
    y_true = np.concatenate(y_true, axis=0)
    y_pred_logits = np.concatenate(y_pred_logits, axis=0)
    
    # Convert logits to probabilities
    y_pred_probs = 1 / (1 + np.exp(-y_pred_logits))
    
    # Compute ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_probs)
    roc_auc = auc(fpr, tpr)
    
    logging.info(f"AUC: {roc_auc:.4f}")
    
    # Plot using seaborn style
    sns.set_style("whitegrid")
    plt.figure(figsize=(8, 6))
    
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
             label='Random classifier')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve - Tornado Detection', fontsize=14)
    plt.legend(loc="lower right", fontsize=11)
    plt.tight_layout()
    
    plt.savefig(args.output_plot, dpi=300, bbox_inches='tight')
    logging.info(f"ROC curve saved to {args.output_plot}")
    plt.close()

    # Original metrics calculation
    from_logits=True
    metrics = [ keras.metrics.AUC(from_logits=from_logits,name='AUC',num_thresholds=2000),
                keras.metrics.AUC(from_logits=from_logits,curve='PR',name='AUCPR',num_thresholds=2000), 
                tfm.BinaryAccuracy(from_logits=from_logits,name='BinaryAccuracy'), 
                tfm.Precision(from_logits=from_logits,name='Precision'), 
                tfm.Recall(from_logits=from_logits,name='Recall'),
                tfm.F1Score(from_logits=from_logits,name='F1')]
    model.compile(metrics=metrics)

    scores = model.evaluate(ds_test) 
    scores = {m.name:scores[k+1] for k,m in enumerate(metrics)}

    logging.info(scores)

 
if __name__=='__main__':
    main()