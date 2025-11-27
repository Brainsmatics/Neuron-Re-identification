import warnings
warnings.filterwarnings("ignore", message="torch.utils.checkpoint: please pass in use_reentrant")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import Adam

import pandas as pd
import numpy as np
from matplotlib import pyplot as plt

from torchvision import transforms

from oml import datasets as d
from oml.inference import inference
from oml.losses import TripletLossWithMiner
from oml.metrics import calc_retrieval_metrics_rr
from oml.miners import AllTripletsMiner, HardTripletsMiner
from oml.models import ViTUnicomExtractor
from oml.registry import get_transforms_for_pretrained
from oml.retrieval import RetrievalResults
from oml.samplers import BalanceSampler
from pytorch_metric_learning.losses import CircleLoss
from pytorch_metric_learning import miners


class LocalSpatialAttention(nn.Module):
    def __init__(self, in_channels=3):
        super().__init__()
        # 3x3 + 1x1 convolution structure to enhance attention learning ability
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 1, kernel_size=1)
        self.relu = nn.ReLU()

    def forward(self, x):
        attn = self.conv1(x)
        attn = self.relu(attn)
        attn = self.conv2(attn)
        attn = torch.sigmoid(attn)
        return x * attn


class CrossModalViT_LocalOnly(nn.Module):
    """
    Local branch only: keep local_attn + local_vit to test the contribution of the local branch
    """
    def __init__(self, base_model_name="vitb16_unicom", local_size=60):
        super().__init__()
        self.local_size = local_size

        self.local_attn = LocalSpatialAttention(in_channels=3)
        self.local_vit  = ViTUnicomExtractor.from_pretrained(base_model_name)

        self.embedding_dim = 768  # Output dimension of ViTUnicomExtractor

        # Normalization & Dropout
        self.norm    = nn.LayerNorm(self.embedding_dim)
        self.dropout = nn.Dropout(p=0.2)  # Adjustable

    def forward(self, x):
        B, C, H, W = x.shape

        # Local feature extraction (crop a region of local_size from the image center)
        start_h = (H - self.local_size) // 2
        start_w = (W - self.local_size) // 2
        local_x = x[:, :, start_h:start_h+self.local_size, start_w:start_w+self.local_size]

        # Local attention & upsample back to original size
        local_x = self.local_attn(local_x)
        local_x = F.interpolate(local_x, size=(H, W), mode='bilinear', align_corners=False)

        # ViT encoding
        local_emb = self.local_vit(local_x)  # [B, 768]

        # Normalization & Dropout
        local_emb = self.norm(local_emb)
        local_emb = self.dropout(local_emb)

        return local_emb


if __name__ == '__main__':
    # ============ Construct train/validation set examples, replace with your own paths and labels ============
    n_train = 220
    n_val   = 53
    data_train = {
        'label': [i // 2 for i in range(2 * n_train)],
        'path': [
            f"D:\\item\\open-metric-learning\\image_data\\{'t' if i % 2 == 0 else 'f'}_{i // 2}.jpg"
            for i in range(2 * n_train)
        ],
        'split': ['train'] * (2 * n_train),
        'is_query': [np.nan] * (2 * n_train),
        'is_gallery': [np.nan] * (2 * n_train),
        'modality': ['T' if i % 2 == 0 else 'F' for i in range(2 * n_train)]
    }

    data_val = {
        'label': [i // 2 for i in range(2 * n_train, 2 * (n_train + n_val))],
        'path': [
            f"D:\\item\\open-metric-learning\\image_data\\{'t' if i % 2 == 0 else 'f'}_{i // 2}.jpg"
            for i in range(2 * n_train, 2 * (n_train + n_val))
        ],
        'split': ['validation'] * (2 * n_val),
        'is_query': [True if i % 2 == 0 else False for i in range(2 * n_val)],
        'is_gallery': [False if i % 2 == 0 else True for i in range(2 * n_val)],
        'modality': ['T' if i % 2 == 0 else 'F' for i in range(2 * n_val)]
    }

    df_train = pd.DataFrame(data_train)
    df_val   = pd.DataFrame(data_val)

    # ============ Instantiate model, data, optimizer, Loss ============
    model = CrossModalViT_LocalOnly(base_model_name="vitb16_unicom", local_size=40)
    model = model.train().cuda()

    transform, _ = get_transforms_for_pretrained("vitb16_unicom")

    train_dataset = d.ImageLabeledDataset(df_train, transform=transform)
    val_dataset   = d.ImageQueryGalleryLabeledDataset(df_val, transform=transform)

    optimizer = Adam(model.parameters(), lr=1e-4)
    loss_f = CircleLoss(m=0.25, gamma=256)
    # miner = miners.HardTripletMiner(pos_strategy="semihard", neg_strategy="semihard")
    # miner = miners.BatchHardMiner()
    miner = miners.MultiSimilarityMiner()
    # sampler = BalanceSampler(train_dataset.get_labels(), n_labels=5, n_instances=4)
    sampler = BalanceSampler(train_dataset.get_labels(), n_labels=10, n_instances=10)
    # loss_f = TripletLossWithMiner(0.2, miner=HardTripletsMiner(), need_logs=True)
    # # BalanceSampler: sample by class
    # sampler = BalanceSampler(train_dataset.get_labels(), n_labels=5, n_instances=4)

    # ============ Training loop ============
    num_epochs = 10
    for epoch in range(num_epochs):
        total_loss = 0.0
        model.train()
        for batch in DataLoader(train_dataset, batch_sampler=sampler):
            inputs = batch["input_tensors"].cuda()  # => [B, 3, 224, 224]
            labels = batch["labels"].cuda()

            embeddings = model(inputs)              # => [B, 768]
            miner_output = miner(embeddings, labels)
        
            # Pass hard triplet indices to the loss function to calculate loss
            loss_triplet = loss_f(embeddings, labels, miner_output)
            # loss_triplet = loss_f(embeddings, labels)

            optimizer.zero_grad()
            loss_triplet.backward()
            optimizer.step()

            total_loss += loss_triplet.item()

        print(f"[LocalOnly] Epoch [{epoch+1}/{num_epochs}] Training Loss: {total_loss:.4f}")

    # ============ Model saving & validation ============
    torch.save(model, 'model_x/local_model.pth')
    torch.save(model.state_dict(), 'model_x/local_model_state_dict.pth')
    
    model.eval()
    embeddings = inference(model, val_dataset, batch_size=4, num_workers=0)
    rr = RetrievalResults.from_embeddings(embeddings, val_dataset, n_items=10)

    res = []
    for i, r0 in enumerate(rr.retrieved_ids):
        index = (r0 == i).nonzero(as_tuple=False)
        if index.shape[0] == 0:
            res.append(-1)
        else:
            res.append(int(index[0][0]))

    count_list = []
    for i in range(1, 11):
        count = sum(1 for num in res if num >= 0 and num < i)
        count_list.append(count)

    normalized_count_list = [count / len(res) for count in count_list]

    plt.plot(range(1, 11), normalized_count_list, marker='o')
    plt.xlabel('Top K')
    plt.ylabel('Normalized Count')
    plt.ylim(0, 1)
    plt.title('Normalized Count vs Top K (LocalOnly)')
    plt.show()
