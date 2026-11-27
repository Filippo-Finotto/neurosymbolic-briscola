# external_bots/ppo_agent.py
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class NNAgent(nn.Module):
    def __init__(self, observation_shape, action_size, obs_transform=lambda x: x,
                 name="NN-Agent", hidden_size=256, activation=nn.Mish):
        super().__init__()
        self.observation_shape = observation_shape
        self.action_size = action_size
        self.name = name
        self.obs_transform = obs_transform
        in_dim = int(np.array(observation_shape).prod())

        self.critic = nn.Sequential(
            layer_init(nn.Linear(in_dim, hidden_size)),
            activation(),
            layer_init(nn.Linear(hidden_size, hidden_size)),
            activation(),
            layer_init(nn.Linear(hidden_size, 1), std=1.0),
        )
        self.actor = nn.Sequential(
            layer_init(nn.Linear(in_dim, hidden_size)),
            activation(),
            layer_init(nn.Linear(hidden_size, hidden_size)),
            activation(),
            layer_init(nn.Linear(hidden_size, action_size), std=0.01),
        )

    def get_probs(self, observations, action_masks):
        observations = self.obs_transform(observations)
        logits = self.actor(observations)
        if action_masks is not None:
            logits = logits.masked_fill(~action_masks.bool(), -1e8)
        return Categorical(logits=logits)


class BriscolaBotPPOAdapter:
    SEED_MAP = {"Bastoni": 0, "Coppe": 1, "Danari": 2, "Spade": 3}
    RANK_MAP = {
        "Asso": 0, "Due": 1, "Tre": 2, "Quattro": 3, "Cinque": 4,
        "Sei": 5, "Sette": 6, "Fante": 7, "Cavallo": 8, "Re": 9
    }

    def __init__(self, model_path="external_bots/briscola-bot-v3.pt",
                 device=None, deterministic=True):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.deterministic = deterministic

        ckpt = torch.load(model_path, map_location=self.device)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            ckpt = ckpt["model_state_dict"]

        # Rileva automaticamente hidden_size dai pesi caricati (es. 256 o 128)
        hidden_size = ckpt["actor.0.weight"].shape[0]
        self.policy = NNAgent((162,), 40, hidden_size=hidden_size).to(self.device)
        self.policy.load_state_dict(ckpt)
        self.policy.eval()

    @classmethod
    def card_to_id(cls, card_str: str) -> int:
        val_str, seme_str = card_str.split("_")
        return cls.SEED_MAP[seme_str] * 10 + cls.RANK_MAP[val_str]

    @torch.no_grad()
    def choose_card(self, hand: list, table_card: str, briscola_card: str,
                    thrown_cards: list, my_points: int, opp_points: int) -> str:
        obs = np.zeros((4, 40), dtype=np.float32)

        if thrown_cards:
            obs[0, [self.card_to_id(c) for c in thrown_cards]] = 1.0
        if briscola_card:
            obs[1, self.card_to_id(briscola_card)] = 1.0
        if table_card is not None:
            obs[2, self.card_to_id(table_card)] = 1.0
        obs[3, [self.card_to_id(c) for c in hand]] = 1.0

        obs_vec = np.concatenate([
            obs.ravel(),
            np.array([my_points / 120.0, opp_points / 120.0], dtype=np.float32)
        ])

        obs_t = torch.from_numpy(obs_vec).unsqueeze(0).to(self.device)
        mask_t = torch.zeros((1, 40), dtype=torch.int64, device=self.device)
        mask_t[0, [self.card_to_id(c) for c in hand]] = 1

        dist = self.policy.get_probs(obs_t, mask_t)
        if self.deterministic:
            action_id = int(torch.argmax(dist.probs, dim=-1).item())
        else:
            action_id = int(dist.sample().item())

        for c in hand:
            if self.card_to_id(c) == action_id:
                return c
        return hand[0]