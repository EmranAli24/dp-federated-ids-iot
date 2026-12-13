"""fl_ids_lib.py -- Shared Attention-BiLSTM-CNN model builder (PyTorch).
Import: from fl_ids_lib import build_model, AttBiLSTMCNN, BahdanauAttention
"""
import torch
import torch.nn as nn


class BahdanauAttention(nn.Module):
    """Additive (Bahdanau-style) self-attention over BiLSTM output."""

    def __init__(self, units):
        super().__init__()
        self.W = nn.Linear(units, units, bias=False)
        self.V = nn.Linear(units, 1,     bias=False)

    def forward(self, x):
        # x: (batch, seq_len, units)
        score   = self.V(torch.tanh(self.W(x)))   # (batch, seq_len, 1)
        weights = torch.softmax(score, dim=1)      # (batch, seq_len, 1)
        context = torch.sum(weights * x, dim=1)   # (batch, units)
        return context, weights


class AttBiLSTMCNN(nn.Module):
    """Attention-Enhanced Bidirectional LSTM-CNN for IoT intrusion detection."""

    def __init__(self, input_dim, num_classes, config):
        super().__init__()
        filters     = config["CNN_FILTERS"]
        kernel_size = config["CNN_KERNEL_SIZE"]
        lstm_units  = config["LSTM_UNITS"]
        dropout     = config["DROPOUT_RATE"]
        dense_units = config["DENSE_UNITS"]

        self.conv      = nn.Conv1d(1, filters, kernel_size,
                                   padding=kernel_size // 2)
        self.bn_conv   = nn.BatchNorm1d(filters)
        self.bilstm    = nn.LSTM(filters, lstm_units,
                                 batch_first=True, bidirectional=True)
        self.ln_lstm   = nn.LayerNorm(lstm_units * 2)
        self.attention = BahdanauAttention(lstm_units * 2)
        self.dense     = nn.Linear(lstm_units * 2, dense_units)
        self.dropout   = nn.Dropout(dropout)
        self.out       = nn.Linear(dense_units, num_classes)

    def forward(self, x):
        # x: (batch, input_dim) float32 tensor
        x = x.unsqueeze(1)                     # (batch, 1, input_dim)
        x = torch.relu(self.conv(x))           # (batch, filters, input_dim)
        x = self.bn_conv(x)
        x = x.permute(0, 2, 1)                 # (batch, input_dim, filters)
        x, _ = self.bilstm(x)                  # (batch, input_dim, lstm_units*2)
        x = self.ln_lstm(x)
        context, _ = self.attention(x)         # (batch, lstm_units*2)
        x = torch.relu(self.dense(context))
        x = self.dropout(x)
        return self.out(x)                     # logits: (batch, num_classes)


def build_model(input_dim, num_classes, config):
    """Instantiate AttBiLSTMCNN (randomly initialised weights)."""
    return AttBiLSTMCNN(input_dim, num_classes, config)
