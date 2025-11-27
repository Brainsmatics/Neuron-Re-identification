# utils.py

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from oml.inference import inference
from oml.retrieval import RetrievalResults

def calculate_recall_at_k(model, val_dataset, device, top_k_values=(1, 5, 10)):
    """
    Calculates the Recall@K metric for the given model and validation set.

    Returns:
        A list of Recall@K values for each k in top_k_values.
    """
    model.eval()
    with torch.no_grad():
        embeddings = inference(model, val_dataset, batch_size=64, num_workers=0, device=device)
    
    rr = RetrievalResults.from_embeddings(embeddings, val_dataset, n_items=max(top_k_values))

    res = []
    for i, r0 in enumerate(rr.retrieved_ids):
        index = (r0 == i).nonzero(as_tuple=False)
        res.append(int(index[0][0]) if index.shape[0] > 0 else -1)

    recall_at_k = []
    for k in top_k_values:
        count = sum(1 for num in res if 0 <= num < k)
        recall_at_k.append(count / len(res))
    
    return recall_at_k

def plot_recall_curve(recall_values, top_k_values, save_path):
    """
    Plots and saves the Recall@K curve.
    """
    plt.figure(figsize=(8, 6))
    plt.plot(top_k_values, recall_values, marker='o', linestyle='-')
    plt.xlabel('Top K')
    plt.ylabel('Recall Rate')
    plt.ylim(0, 1)
    plt.title('Recall @ K Curve')
    plt.grid(True)
    plt.xticks(top_k_values)
    plt.savefig(save_path)
    plt.show()
    print(f"Recall curve plot saved to {save_path}")

def save_checkpoint(model, optimizer, epoch, is_best, checkpoint_dir):
    """
    Saves the model checkpoint.
    """
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)
        
    state = {
        'epoch': epoch,
        'state_dict': model.state_dict(),
        'optimizer': optimizer.state_dict(),
    }
    
    filename = os.path.join(checkpoint_dir, 'last_checkpoint.pth')
    torch.save(state, filename)
    
    if is_best:
        best_filename = os.path.join(checkpoint_dir, 'best_model.pth')
        torch.save(state, best_filename)