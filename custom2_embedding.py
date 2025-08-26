import argparse
import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from data_utils.data_dir import DataDir
from data_utils.utils import load_with_properties
from baseline.aggregated_features_baseline.constants import EVENT_TYPE_TO_COLUMNS


def exponential_decay_weights(timestamps: pd.Series, half_life_days: float) -> np.ndarray:
    """
    Compute exponential decay weights for a series of timestamps.
    """
    timestamps = pd.to_datetime(timestamps)
    max_time = timestamps.max()
    deltas = (max_time - timestamps).dt.total_seconds() / (3600 * 24)
    return np.exp(-np.log(2) * deltas / half_life_days)


class UserCohortRepresentation(nn.Module):
    """
    Simple cohort embedding via MLP on user_features.
    """
    def __init__(
        self,
        user_features_size: int,
        embedding_dim: int,
        hidden_dim: int = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        hidden_dim = hidden_dim or embedding_dim
        self.net = nn.Sequential(
            nn.Linear(user_features_size, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
            nn.ReLU(),
        )

    def forward(
        self,
        user_id: torch.LongTensor,        # [B]
        user_features: torch.FloatTensor   # [B, user_features_size]
    ) -> torch.FloatTensor:
        return self.net(user_features)


class UserMORepresentations(nn.Module):
    """
    Mixture-of-Experts user embedding:
      emb = k * lookup_emb + (1 - k) * cohort_emb
    where k = sigmoid( Linear(user_features) ).
    Enforces embedding_dim <= 2048.
    """
    def __init__(
        self,
        user_id_hash_size: int,
        embedding_dim: int,
        user_features_size: int,
        cohort_hidden_dim: int = None,
        cohort_dropout: float = 0.0,
        gate_dropout: float = 0.0,
    ):
        super().__init__()
        if embedding_dim > 2048:
            raise ValueError(f"embedding_dim={embedding_dim} exceeds 2048 limit")
        # ID lookup
        self.id_embeddings = nn.Embedding(user_id_hash_size, embedding_dim)
        # Cohort MLP
        self.cohort_model = UserCohortRepresentation(
            user_features_size=user_features_size,
            embedding_dim=embedding_dim,
            hidden_dim=cohort_hidden_dim,
            dropout=cohort_dropout,
        )
        # Gate network
        self.gate_net = nn.Sequential(
            nn.Dropout(gate_dropout),
            nn.Linear(user_features_size, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        user_id: torch.LongTensor,        # [B]
        user_features: torch.FloatTensor   # [B, user_features_size]
    ) -> torch.FloatTensor:
        lookup_emb = self.id_embeddings(user_id)                # [B, D]
        cohort_emb = self.cohort_model(user_id, user_features)  # [B, D]
        k = self.gate_net(user_features)                        # [B, 1]
        return k * lookup_emb + (1.0 - k) * cohort_emb          # [B, D]


def create_embeddings(
    data_dir: DataDir,
    embedding_dim: int,
    half_life: int,
    top_n: int,
    relevant_client_ids: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    hybrid embeddings for each user in relevant_client_ids.
    
    """
    # 1 Initialize features DataFrame indexed by relevant clients
    features_df = pd.DataFrame(index=relevant_client_ids)

    # 2 Aggregate decayed, weighted counts for each event column
    for event_type, cols in EVENT_TYPE_TO_COLUMNS.items():
        df = load_with_properties(data_dir=data_dir, event_type=event_type.value)
        df = df[df.client_id.isin(relevant_client_ids)]
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        weights = exponential_decay_weights(df['timestamp'], half_life)
        for col in cols:
            top_vals = df[col].value_counts().index[:top_n]
            tmp = (
                df[df[col].isin(top_vals)]
                  .assign(weight=weights)
                  .groupby(['client_id', col])['weight']
                  .sum()
                  .unstack(fill_value=0)
            )
            tmp = tmp.reindex(columns=top_vals, fill_value=0)
            tmp.columns = [f"{event_type.value}_{col}_{v}" for v in tmp.columns]
            features_df = features_df.join(tmp, how='left').fillna(0)

    # 3 Extract client_ids and feature matrix
    client_ids = features_df.index.to_numpy(dtype=np.int64)
    embeddings = features_df.to_numpy(dtype=np.float16)

    return client_ids, embeddings


def save_embeddings(
    client_ids: np.ndarray,
    embeddings: np.ndarray,
    embeddings_dir: Path
) -> None:
    """
    Save client_ids.npy and embeddings.npy to embeddings_dir.
    """
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    np.save(embeddings_dir / 'client_ids.npy', client_ids)
    np.save(embeddings_dir / 'embeddings.npy', embeddings)


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate hybrid Mixture-of-Experts user embeddings"
    )
    parser.add_argument(
        "--data-dir", type=str, required=True,
        help="Path to data_new folder"
    )
    parser.add_argument(
        "--embeddings-dir", type=str, required=True,
        help="Directory to save client_ids.npy and embeddings.npy"
    )
    parser.add_argument(
        "--embed-dim", type=int, default=128,
        help="Dimension of final embeddings (<=2048)"
    )
    parser.add_argument(
        "--half-life", type=int, default=7,
        help="Half-life in days for recency weighting"
    )
    parser.add_argument(
        "--top-n", type=int, default=50,
        help="Number of top values per feature"
    )
    return parser


def main(params):
    logging.basicConfig(level=logging.INFO)
    data_dir = DataDir(Path(params.data_dir))
    embeddings_dir = Path(params.embeddings_dir)
    relevant_client_ids = np.load(data_dir.input_dir / 'relevant_clients.npy')
    client_ids, embeddings = create_embeddings(
        data_dir=data_dir,
        embedding_dim=params.embed_dim,
        half_life=params.half_life,
        top_n=params.top_n,
        relevant_client_ids=relevant_client_ids,
    )
    save_embeddings(
        client_ids=client_ids,
        embeddings=embeddings,
        embeddings_dir=embeddings_dir,
    )
    logging.info(
        f"Saved embeddings for {len(client_ids)} users of dim {embeddings.shape[1]} to {embeddings_dir}"
    )

if __name__ == "__main__":
    parser = get_parser()
    params = parser.parse_args()
    main(params)
