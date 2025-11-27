# train.py

import os
import torch
from torch.utils.data import DataLoader
from torch.optim import Adam
from tqdm import tqdm
import argparse
import warnings

# Suppress a specific warning from oml
warnings.filterwarnings("ignore", message="torch.utils.checkpoint: please pass in use_reentrant")

# Import from our custom modules
import config
from model import CrossModalViT
from dataset import create_df, get_datasets
from utils import calculate_recall_at_k, plot_recall_curve, save_checkpoint

# Import OML/PML components
from oml.registry import get_transforms_for_pretrained
from oml.samplers import BalanceSampler
from oml.losses import TripletLossWithMiner
from oml.miners import HardTripletsMiner
from pytorch_metric_learning.losses import CircleLoss
from pytorch_metric_learning import miners

def train_one_epoch(model, loader, loss_fn, miner, optimizer, device):
    """Performs one full training pass over the dataset."""
    model.train()
    total_loss = 0.0
    
    progress_bar = tqdm(loader, desc="Training", leave=False)
    for batch in progress_bar:
        inputs = batch["input_tensors"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        
        embeddings = model(inputs)
        miner_output = miner(embeddings, labels)
        loss = loss_fn(embeddings, labels, miner_output)
        
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        progress_bar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / len(loader)


def main(args):
    """Main function to orchestrate the training and evaluation process."""
    print(f"Using device: {args.device}")
    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Setup Data
    transform, _ = get_transforms_for_pretrained(args.base_model)
    df_train, df_val = create_df(args.data_dir, args.n_train_pairs, args.n_val_pairs)
    train_dataset, val_dataset = get_datasets(df_train, df_val, transform)
    
    sampler = BalanceSampler(train_dataset.get_labels(), n_labels=args.n_labels, n_instances=args.n_instances)
    train_loader = DataLoader(train_dataset, batch_sampler=sampler, num_workers=args.num_workers)

    # 2. Setup Model
    model = CrossModalViT(
        base_model_name=args.base_model,
        local_size=args.local_size,
        dropout_p=args.dropout
    ).to(args.device)

    # 3. Setup Optimizer, Loss, and Miner
    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    
    if args.loss_fn == "CircleLoss":
        loss_fn = CircleLoss(m=args.circle_m, gamma=args.circle_gamma)
    else: # TripletLossWithMiner
        loss_fn = TripletLossWithMiner(margin=args.triplet_margin)

    if args.miner_fn == "MultiSimilarityMiner":
        miner = miners.MultiSimilarityMiner()
    else: # HardTripletsMiner
        miner = HardTripletsMiner()

    # 4. Training Loop
    best_recall_at_1 = 0.0
    top_k = (1, 5, 10)

    for epoch in range(args.epochs):
        avg_loss = train_one_epoch(model, train_loader, loss_fn, miner, optimizer, args.device)
        
        recall_values = calculate_recall_at_k(model, val_dataset, args.device, top_k)
        
        print(
            f"Epoch [{epoch+1}/{args.epochs}] | "
            f"Avg Loss: {avg_loss:.4f} | "
            f"Recall@1: {recall_values[0]:.4f} | "
            f"Recall@5: {recall_values[1]:.4f} | "
            f"Recall@10: {recall_values[2]:.4f}"
        )

        # Save checkpoint
        is_best = recall_values[0] > best_recall_at_1
        if is_best:
            best_recall_at_1 = recall_values[0]
            print(f"🎉 New best model found with Recall@1: {best_recall_at_1:.4f}")
            
        save_checkpoint(model, optimizer, epoch, is_best, checkpoint_dir=args.output_dir)

    # 5. Final Evaluation and Plotting
    print("\nTraining finished. Evaluating best model...")
    best_model_path = os.path.join(args.output_dir, 'best_model.pth')
    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path)
        model.load_state_dict(checkpoint['state_dict'])
        
        final_recall_values = calculate_recall_at_k(model, val_dataset, args.device, top_k)
        print("\n--- Final Performance on Best Model ---")
        for k, recall in zip(top_k, final_recall_values):
            print(f"Recall@{k}: {recall:.4f}")
        
        plot_path = os.path.join(args.output_dir, 'recall_curve.png')
        plot_recall_curve(final_recall_values, top_k, plot_path)
    else:
        print("No best model checkpoint found to evaluate.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train Cross-Modal Retrieval Model")
    
    # Get arguments from the config file
    args_from_config = {k: v for k, v in config.__dict__.items() if not k.startswith('__')}
    
    for arg, value in args_from_config.items():
        # Convert argument name to command-line style (e.g., LEARNING_RATE -> --learning_rate)
        arg_name = f'--{arg.lower()}'
        parser.add_argument(arg_name, type=type(value), default=value, help=f'Default: {value}')

    args = parser.parse_args()
    main(args)