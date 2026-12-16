"""Learn shared card identities while retaining the baseline MLP policy heads."""

import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from . import combat_observation_v2 as v2, combat_observation_v3 as v3

HAND = 217 + 8 + 6 * len(v2.POWER_NAMES)
PILES = HAND + 80
CHOICES = PILES + 6 * len(v2.CARD_NAMES)
PURPOSE = CHOICES + 115 * 4


class CardEmbeddingExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, embedding_dim=16):
        if observation_space.shape != (v3.OBS_SIZE,):
            raise ValueError("Card embeddings require observation v3")
        size = v3.OBS_SIZE - 125 - 6 * len(v2.CARD_NAMES) + 131 * embedding_dim
        super().__init__(observation_space, features_dim=size)
        self.card_ids = nn.Embedding(len(v2.CARD_NAMES) + 1, embedding_dim, padding_idx=0)

    def cards(self, raw):
        ids = (raw[..., 1] * (len(v2.CARD_NAMES) + 1)).round().long()
        ids = ids.clamp(0, len(v2.CARD_NAMES))
        embedded = self.card_ids(ids) * raw[..., :1]
        return torch.cat((raw[..., :1], embedded, raw[..., 2:]), dim=-1).flatten(1)

    def forward(self, observations):
        n = observations.shape[0]
        counts = observations[:, PILES:CHOICES].reshape(n, 6, len(v2.CARD_NAMES))
        piles = counts @ self.card_ids.weight[1:]
        piles = piles / counts.sum(-1, keepdim=True).clamp_min(1e-6)
        return torch.cat((observations[:, :HAND],
                          self.cards(observations[:, HAND:PILES].reshape(n, 10, 8)),
                          piles.flatten(1),
                          self.cards(observations[:, CHOICES:PURPOSE].reshape(n, 115, 4)),
                          observations[:, PURPOSE:]), dim=1)
