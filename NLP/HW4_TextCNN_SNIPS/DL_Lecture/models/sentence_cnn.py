import torch
import torch.nn as nn
import numpy as np

class ConvFeatures(nn.Module):
    def __init__(self, word_dimension, filter_lengths, filter_counts, dropout_rate):
        super().__init__()
        conv = []
        for size, num in zip(filter_lengths, filter_counts):
            conv2d = nn.Conv2d(1, num, (size, word_dimension))
            nn.init.kaiming_normal_(conv2d.weight, mode='fan_out', nonlinearity='relu')
            nn.init.zeros_(conv2d.bias)
            conv.append(nn.Sequential(conv2d, nn.ReLU(inplace=True)))
        self.conv = nn.ModuleList(conv)
        self.filter_sizes = filter_lengths
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, embedded_words):
        features = []
        for filter_size, conv in zip(self.filter_sizes, self.conv):
            conv_output = conv(embedded_words)  # [batch, num_filters, seq_len - filter_size + 1, 1]
            conv_output = conv_output.squeeze(-1).max(dim=-1)[0]  # max-over-time pooling
            features.append(conv_output)
        features = torch.cat(features, dim=1)
        return self.dropout(features)

class SentenceCnn(nn.Module):
    def __init__(self, nb_classes, word_embedding_numpy, filter_lengths, filter_counts, dropout_rate,
                 model_type="rand"):
        super().__init__()

        vocab_size = word_embedding_numpy.shape[0]
        word_dimension = word_embedding_numpy.shape[1]
        self.model_type = model_type

        if model_type == "rand":
            self.word_embedding = nn.Embedding(vocab_size, word_dimension, padding_idx=0)
            # 랜덤 초기화 (학습 가능)

        elif model_type == "static":
            self.word_embedding = nn.Embedding(vocab_size, word_dimension, padding_idx=0)
            self.word_embedding.weight = nn.Parameter(
                torch.tensor(word_embedding_numpy.astype(np.float32)), requires_grad=False
            )

        elif model_type == "multichannel":
            self.word_embedding_static = nn.Embedding(vocab_size, word_dimension, padding_idx=0)
            self.word_embedding_static.weight = nn.Parameter(
                torch.tensor(word_embedding_numpy.astype(np.float32)), requires_grad=False
            )
            self.word_embedding_trainable = nn.Embedding(vocab_size, word_dimension, padding_idx=0)
            self.word_embedding_trainable.weight = nn.Parameter(
                torch.tensor(word_embedding_numpy.astype(np.float32)), requires_grad=True
            )

        # Convolution layer
        nb_total_filters = sum(filter_counts)
        self.features = ConvFeatures(word_dimension, filter_lengths, filter_counts, dropout_rate)
        self.linear = nn.Linear(nb_total_filters, nb_classes)
        nn.init.kaiming_normal_(self.linear.weight, mode='fan_out', nonlinearity='relu')
        torch.nn.init.zeros_(self.linear.bias)

    def forward(self, input_x):
        if self.model_type == "multichannel":
            static_emb = self.word_embedding_static(input_x).unsqueeze(1)  # [B, 1, L, D]
            trainable_emb = self.word_embedding_trainable(input_x).unsqueeze(1)  # [B, 1, L, D]

            static_feat = self.features(static_emb)
            trainable_feat = self.features(trainable_emb)
            x = static_feat + trainable_feat  # 또는 concat도 가능: torch.cat([static_feat, trainable_feat], dim=1)
        else:
            x = self.word_embedding(input_x).unsqueeze(1)  # [B, 1, L, D]
            x = self.features(x)

        logits = self.linear(x)
        return logits

