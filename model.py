"""LSTM model for frequency extraction."""

import torch
import torch.nn as nn
from config import INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, OUTPUT_SIZE


class LSTMExtractor(nn.Module):
    """
    Single-step LSTM (L=1) that extracts a pure sinusoid from a noisy mixed signal.

    Input  x : (batch, seq_len, INPUT_SIZE)
    Output   : via model.fc(lstm_out)

    Hidden state (h, c) is managed externally so the caller can persist it
    across consecutive time steps within the same frequency sequence.
    """

    def __init__(self):
        super().__init__()
        self.input_norm = nn.LayerNorm(INPUT_SIZE)
        self.lstm = nn.LSTM(
            input_size=INPUT_SIZE,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            batch_first=True,
            dropout=0.1,
        )
        self.fc = nn.Linear(HIDDEN_SIZE, OUTPUT_SIZE)

    def forward(self, x: torch.Tensor, hidden=None):
        """
        Parameters
        ----------
        x      : (batch, seq_len, INPUT_SIZE)
        hidden : tuple (h, c) or None

        Returns
        -------
        lstm_out : (batch, seq_len, HIDDEN_SIZE)  — raw LSTM output, fc applied outside
        hidden   : updated (h, c)
        """
        x = self.input_norm(x)
        lstm_out, hidden = self.lstm(x, hidden)
        return lstm_out, hidden
