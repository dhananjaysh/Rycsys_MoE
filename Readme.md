# User Mixture-of-Experts Embedding Architecture

## System Overview

This architecture implements a hybrid user embedding system that combines personalized ID embeddings with generalized cohort-based embeddings through an adaptive gating mechanism.

## Architecture Flow

```
User ID [B] ──────────────────────┐
                                  │
                                  ▼
                        ┌─────────────────┐
                        │  ID Embedding   │
                        │  Lookup Table   │
                        └─────────────────┘
                                  │
                                  ▼ ID_emb [B, embed_dim]
                                  │
User Features ───────────────────┐│
[B, features_size]               ││
        │                        ││
        ├────────────────────────┼┼─────────┐
        │                        ││         │
        ▼                        ││         ▼
┌─────────────────┐               ││  ┌─────────────────┐
│   Cohort MLP    │               ││  │  Gate Network   │
│ Linear → ReLU → │               ││  │ Linear+Sigmoid  │
│ Dropout→Linear→ │               ││  └─────────────────┘
│      ReLU       │               ││         │
└─────────────────┘               ││         ▼ k [B, 1]
        │                         ││         │
        ▼ Cohort_emb              ││         │
    [B, embed_dim]                ││         │
        │                         ││         │
        └─────────────────────────┼┼─────────┘
                                  ││
                                  ▼▼
                        ┌─────────────────┐
                        │ Mixture Formula │
                        │ k×ID + (1-k)×   │
                        │    Cohort       │
                        └─────────────────┘
                                  │
                                  ▼
                    Final User Embedding
                      [B, embed_dim ≤ 2048]
```

## Component Details

### 1. Input Layer
- **User ID**: `[B]` - User identifier tensor for embedding lookup
- **User Features**: `[B, features_size]` - Aggregated event features with exponential decay weighting

### 2. Embedding Paths

#### ID Embedding Path
```python
lookup_emb = self.id_embeddings(user_id)  # [B, embed_dim]
```
- Direct lookup from learned embedding table
- Provides personalized representations
- Captures user-specific patterns

#### Cohort Embedding Path  
```python
cohort_emb = self.cohort_model(user_id, user_features)  # [B, embed_dim]
```
- MLP processing of user features:
  - `Linear(user_features_size, hidden_dim)`
  - `ReLU()` 
  - `Dropout(dropout)`
  - `Linear(hidden_dim, embedding_dim)`
  - `ReLU()`
- Provides generalized representations based on behavior patterns

### 3. Gating Mechanism
```python
k = self.gate_net(user_features)  # [B, 1]
```
- Gate Network Architecture:
  - `Dropout(gate_dropout)`
  - `Linear(user_features_size, 1)`
  - `Sigmoid()` → outputs weight `k` ∈ [0,1]

### 4. Mixture Combination
```python
final_embedding = k * lookup_emb + (1.0 - k) * cohort_emb
```
- **k**: Weight for ID embedding (personalization)
- **(1-k)**: Weight for cohort embedding (generalization)
- Adaptive balance based on user features

## Key Features

### Data Processing
- **Exponential Decay Weighting**: Recent events weighted more heavily
  ```python
  weights = exp(-log(2) * time_delta / half_life_days)
  ```
- **Top-N Feature Selection**: Only most frequent values per event type retained
- **Multi-Event Aggregation**: Features from different event types combined

### Architecture Constraints
- **Embedding Dimension Limit**: `embedding_dim ≤ 2048`
- **Efficient Computation**: Single gate weight instead of dual weights
- **Flexible Architecture**: Configurable hidden dimensions and dropout rates

### Model Parameters
```python
UserMORepresentations(
    user_id_hash_size: int,      # Size of ID embedding table
    embedding_dim: int,          # Final embedding dimension (≤2048)
    user_features_size: int,     # Input feature dimension
    cohort_hidden_dim: int,      # Hidden layer size (default: embedding_dim)
    cohort_dropout: float,       # Dropout in cohort MLP
    gate_dropout: float,         # Dropout in gate network
)
```

## Mathematical Foundation

The final embedding combines two complementary representations:

**ID Embedding**: `E_id(u)` - Learned personalized vector for user `u`

**Cohort Embedding**: `E_cohort(f_u)` - MLP transformation of user features `f_u`

**Gate Weight**: `k_u = σ(W_g · f_u + b_g)` - Adaptive mixing coefficient

**Final Representation**: 
```
E_final(u) = k_u · E_id(u) + (1 - k_u) · E_cohort(f_u)
```

This architecture enables:
- **Cold Start Handling**: New users rely more on cohort embeddings
- **Personalization**: Established users get more weight from ID embeddings  
- **Generalization**: Cohort embeddings capture broad behavioral patterns
- **Adaptivity**: Gate network learns optimal mixing per user