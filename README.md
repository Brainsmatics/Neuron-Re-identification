# NeuroBridge: Cross-Modal Neuron Re-identification via Dual-Channel Deep Metric Learning

[![Conference](https://img.shields.io/badge/WACV-2026-blue.svg)](https://wacv2026.thecvf.com/)

This repository contains the official PyTorch implementation and dataset for the paper **"NeuroBridge: Cross-Modal Neuron Re-identification via Dual-Channel Deep Metric Learning"**, submitted to the WACV 2026 Applications Track.

![NeuroBridge Architecture](background.jpg)

---

## Abstract

Associating the *in-vivo* function of neurons with their *ex-vivo* anatomical structure is a central challenge in neuroscience. However, progress in this area has long been hampered by data scarcity due to the extreme experimental difficulty of acquiring paired data, making neuron re-identification a classic few-shot, fine-grained visual recognition task.

To address this challenge, we propose **NeuroBridge**, a deep metric learning framework specifically designed for this data-limited problem. The core of NeuroBridge is a dual-channel network architecture that explicitly disentangles and fuses local morphological information from the neuron's soma with the global topological context of its dendritic arbor. This allows it to learn robust, modality-invariant feature representations for single neurons. We combine Circle Loss with a Multi-Similarity Miner to efficiently optimize the embedding space, enabling it to distinguish between morphologically similar neurons.

Our experiments show that NeuroBridge achieves excellent performance on a newly curated cross-modal neuron dataset, establishing a strong new baseline for this critical and data-constrained biomedical application.

## Key Contributions

-   **NeuroBridge Framework**: A novel dual-channel deep metric learning framework tailored for the few-shot, cross-modal neuron re-identification task.
-   **Public Dataset**: The release of the first public benchmark dataset for this task, containing paired *in-vivo* and *ex-vivo* images, to facilitate community research.
-   **Strong Baseline**: Our method significantly outperforms various baselines on the new dataset and serves as a complementary module to enhance the performance of existing SOTA graph-matching methods.
-   **Open-Source Code and Models**: We provide the complete codebase and pre-trained models to allow other researchers to reproduce and build upon our work.

---

---

## Dataset

You can download our **curated cross-modal neuron dataset** from the following link:
[**Download Link**](http://atlas.brainsmatics.org/a/li2404)

After downloading, please unzip the dataset into the `data/` directory.

**Note on Data Structure:**
The link above provides the **complete functional and structural imaging data**. The processed and cropped **paired neuron data** is located within the `image_data/` folder.

## Reproducing Our Results

### Pre-trained Models & Evaluation

You can download the pre-trained models and parameters from the following link to quickly reproduce the results reported in our paper:
[**Google Drive Link**](https://drive.google.com/drive/folders/1JJbsKVr06AT-Y9g9YJWyEMxFRVal2tBV?usp=drive_link)

The download includes two parts:
-   `abondon-saved-models`: Contains the network weights for all ablation studies.
-   `finetuning-saved-models`: Contains the network weights for all classic fine-tuned models used for comparison.

