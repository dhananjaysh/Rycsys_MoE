## MoE Embedding Architecture


           +------------------+
           |  Activity Vector |
           +------------------+
                    |
                    ▼
          +--------------------------+
          |     Gating Network       |
          |     (MLP + Softmax)      |
          +--------------------------+
            |                  |
         w₁ ▼                  ▼ w₂
     +-------------+    +-----------------+
     | ID Embedding|    | Cohort Embedding|
     +-------------+    +-----------------+
            \                /
             \              /
              \            /
               ▼          ▼
        Final Embedding = w₁ · ID + w₂ · Cohort