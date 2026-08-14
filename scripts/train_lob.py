#!/usr/bin/env python3
"""CLI wrapper for LOB training."""

from atlas.research.train import TrainConfig, train_lob_model

if __name__ == "__main__":
    print(train_lob_model(TrainConfig(epochs=3)))
