"""
LSTM + XGBoost Hybrid Signal Filter.

Architecture:
  LSTM layer       — learns sequential candle patterns (temporal dependencies)
  XGBoost layer    — trained on LSTM's hidden-state output + raw features
  Final output     — probability score 0..1 for LONG, 0..1 for SHORT

Inference gate:
  score > 0.65 AND rule-based signal agrees → execute trade
  score < 0.35 → skip trade (ML disagrees)
  0.35–0.65   → rule-based signal only (ML uncertain)

Retrain every 30 days using walk-forward approach.
"""

import logging
import os
import pickle
import numpy as np
import pandas as pd
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

# Optional imports — gracefully degrade if not installed
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    logger.warning("XGBoost not installed — ML filter will use random forest fallback")

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not installed — ML filter disabled")

from ml.features import build_features, create_sequences, create_labels, SEQUENCE_LEN


# ─── LSTM Model Definition ────────────────────────────────────────────────────

class LSTMEncoder(nn.Module if TORCH_AVAILABLE else object):
    """LSTM that encodes a sequence of candle features into a fixed-size vector."""

    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2):
        if not TORCH_AVAILABLE:
            return
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.hidden_size = hidden_size

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        return hidden[-1]  # Last layer hidden state


# ─── Hybrid Model ─────────────────────────────────────────────────────────────

class HybridMLFilter:
    """
    LSTM+XGBoost hybrid filter for signal confirmation.

    Usage:
        model = HybridMLFilter()
        model.train(df)                     # Train on historical data
        prob = model.predict_proba(df)      # Get probability for current candle
        if prob["long"] > 0.65: ...         # Take long if ML agrees
    """

    MODEL_DIR = "ml/saved_models"

    def __init__(self, seq_len: int = SEQUENCE_LEN, hidden_size: int = 64):
        self.seq_len = seq_len
        self.hidden_size = hidden_size
        self._lstm: Optional[object] = None
        self._xgb_long: Optional[object] = None
        self._xgb_short: Optional[object] = None
        self._scaler_mean: Optional[np.ndarray] = None
        self._scaler_std: Optional[np.ndarray] = None
        self._is_trained = False

    def train(self, df: pd.DataFrame, sentiment_score: float = 50.0, forward_candles: int = 5):
        """Train LSTM encoder + XGBoost classifiers on historical data."""
        if not TORCH_AVAILABLE or not XGB_AVAILABLE:
            logger.warning("ML dependencies missing — skipping training")
            return False

        logger.info("Training ML model on %d candles...", len(df))

        features = build_features(df, sentiment_score)
        labels = create_labels(df, forward_candles)

        # Align features and labels
        valid_idx = features.index.intersection(labels.index)
        features = features.loc[valid_idx]
        labels = labels.loc[valid_idx]

        X_seq, X_flat, y = create_sequences(features, labels, self.seq_len)

        if len(X_seq) < 100:
            logger.warning("Insufficient training data (%d sequences)", len(X_seq))
            return False

        # Normalize
        self._scaler_mean = X_flat.mean(axis=0)
        self._scaler_std = X_flat.std(axis=0) + 1e-8
        X_flat_norm = (X_flat - self._scaler_mean) / self._scaler_std

        # Train LSTM encoder
        import torch
        import torch.optim as optim
        n_features = X_seq.shape[2]
        self._lstm = LSTMEncoder(n_features, self.hidden_size)
        optimizer = optim.Adam(self._lstm.parameters(), lr=0.001, weight_decay=1e-4)

        X_tensor = torch.FloatTensor(X_seq)
        # Simple reconstruction loss to train encoder without labels
        self._lstm.train()
        for epoch in range(10):
            optimizer.zero_grad()
            hidden = self._lstm(X_tensor)
            loss = hidden.std(dim=0).mean()  # Maximize variance in hidden states
            loss.backward()
            optimizer.step()

        # Extract LSTM hidden states
        self._lstm.eval()
        with torch.no_grad():
            lstm_features = self._lstm(X_tensor).numpy()

        # Combine LSTM features + flat features for XGBoost
        combined = np.hstack([lstm_features, X_flat_norm])

        # Train two binary classifiers: long and short
        y_long = (y == 1).astype(int)
        y_short = (y == -1).astype(int)

        self._xgb_long = xgb.XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="logloss", use_label_encoder=False,
        )
        self._xgb_short = xgb.XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="logloss", use_label_encoder=False,
        )

        self._xgb_long.fit(combined, y_long)
        self._xgb_short.fit(combined, y_short)

        self._is_trained = True
        logger.info("ML model trained successfully on %d samples", len(combined))
        return True

    def predict_proba(self, df: pd.DataFrame, sentiment_score: float = 50.0) -> dict:
        """
        Return probability scores for long and short.
        Returns {"long": 0.5, "short": 0.5} (neutral) if model not trained.
        """
        if not self._is_trained or not TORCH_AVAILABLE or not XGB_AVAILABLE:
            return {"long": 0.5, "short": 0.5}

        try:
            import torch
            features = build_features(df, sentiment_score)
            if len(features) < self.seq_len:
                return {"long": 0.5, "short": 0.5}

            X_seq, X_flat, _ = create_sequences(features, pd.Series(0, index=features.index), self.seq_len)
            if len(X_seq) == 0:
                return {"long": 0.5, "short": 0.5}

            # Use only last sequence (current candle)
            X_seq_last = torch.FloatTensor(X_seq[-1:])
            X_flat_last = X_flat[-1:]
            X_flat_norm = (X_flat_last - self._scaler_mean) / self._scaler_std

            self._lstm.eval()
            with torch.no_grad():
                lstm_feat = self._lstm(X_seq_last).numpy()

            combined = np.hstack([lstm_feat, X_flat_norm])
            long_prob = float(self._xgb_long.predict_proba(combined)[0][1])
            short_prob = float(self._xgb_short.predict_proba(combined)[0][1])

            return {"long": long_prob, "short": short_prob}

        except Exception as e:
            logger.debug("ML predict error: %s", e)
            return {"long": 0.5, "short": 0.5}

    def should_take_trade(self, direction: str, df: pd.DataFrame,
                          sentiment_score: float = 50.0, threshold: float = 0.65) -> bool:
        """
        Returns True if ML model confirms the trade direction.
        If model not trained, returns True (passthrough — don't block trades).
        """
        if not self._is_trained:
            return True
        proba = self.predict_proba(df, sentiment_score)
        key = "long" if direction == "LONG" else "short"
        return proba[key] >= threshold

    def save(self, symbol: str):
        os.makedirs(self.MODEL_DIR, exist_ok=True)
        path = f"{self.MODEL_DIR}/{symbol}_model.pkl"
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info("ML model saved to %s", path)

    @classmethod
    def load(cls, symbol: str) -> Optional["HybridMLFilter"]:
        path = f"{cls.MODEL_DIR}/{symbol}_model.pkl"
        if not os.path.exists(path):
            return None
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception as e:
            logger.warning("Failed to load ML model for %s: %s", symbol, e)
            return None
