import os
import glob

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ranking_ft.data.splits import create_splits


class ProteinGymDataset(Dataset):
    """Dataset for ProteinGym DMS variants with fitness scores."""

    def __init__(self, sequences, fitness_values):
        """
        Args:
            sequences: List of protein sequence strings.
            fitness_values: numpy array of DMS fitness scores.
        """
        self.sequences = sequences
        self.fitness_values = fitness_values

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.fitness_values[idx]


def load_proteingym_csv(csv_path):
    """Load a ProteinGym substitutions CSV.

    Returns:
        sequences: list of str
        fitness_values: numpy array of float
        mutant_ids: list of str
    """
    df = pd.read_csv(csv_path)
    sequences = df["mutated_sequence"].astype(str).str.upper().tolist()
    fitness_values = df["DMS_score"].values.astype(np.float32)
    mutant_ids = df["mutant"].astype(str).tolist() if "mutant" in df.columns else [f"seq_{i}" for i in range(len(df))]
    return sequences, fitness_values, mutant_ids


def find_msa_for_dataset(dataset_name, msa_dir):
    """Find the filtered MSA FASTA file corresponding to a ProteinGym dataset.

    The MSA files are named like: BLAT_ECOLX_Jacquier_2013_filtered.fasta
    The dataset CSVs are named like: BLAT_ECOLX_Jacquier_2013.csv

    Returns:
        Path to the MSA FASTA file, or None if not found.
    """
    # Try exact match first
    msa_path = os.path.join(msa_dir, f"{dataset_name}_filtered.fasta")
    if os.path.exists(msa_path):
        return msa_path

    # Try glob with prefix matching
    pattern = os.path.join(msa_dir, f"{dataset_name}*_filtered.fasta")
    matches = glob.glob(pattern)
    if matches:
        return matches[0]

    # Try matching by UniProt ID (first two parts of the name)
    parts = dataset_name.split("_")
    if len(parts) >= 2:
        uniprot_prefix = "_".join(parts[:2])
        pattern = os.path.join(msa_dir, f"{uniprot_prefix}*_filtered.fasta")
        matches = glob.glob(pattern)
        if matches:
            return matches[0]

    return None


def prepare_dataset_splits(
    csv_path, n_train, n_val=128, n_test=2000, seed=42
):
    """Load a ProteinGym CSV and split into train/val/test datasets.

    Returns:
        train_dataset, val_dataset, test_dataset (ProteinGymDataset instances)
    """
    sequences, fitness_values, _ = load_proteingym_csv(csv_path)
    train_idx, val_idx, test_idx = create_splits(
        len(sequences), n_train, n_val, n_test, seed
    )

    def make_dataset(indices):
        seqs = [sequences[i] for i in indices]
        fitvals = fitness_values[indices]
        return ProteinGymDataset(seqs, fitvals)

    return make_dataset(train_idx), make_dataset(val_idx), make_dataset(test_idx)
