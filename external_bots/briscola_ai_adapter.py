# external_bots/briscola_ai_adapter.py
import os
import random
import sys
from dataclasses import fields
from pathlib import Path

def _resolve_briscola_ai_root() -> Path:
    candidates = []
    if env_dir := os.environ.get("BRISCOLA_AI_DIR"):
        candidates.append(Path(env_dir))
    candidates.append(Path(__file__).resolve().parents[2] / "briscola.ai")
    candidates.append(Path.home() / "briscola.ai")

    for path in candidates:
        if (path / "src").exists():
            return path

    raise FileNotFoundError(
        "Repository esterno 'briscola.ai' non trovato. "
        "Clona https://github.com/ilCapo77/briscola.ai accanto a questo progetto "
        "oppure imposta la variabile d'ambiente BRISCOLA_AI_DIR."
    )


BRISCOLA_AI_ROOT = _resolve_briscola_ai_root()
BRISCOLA_AI_SRC = BRISCOLA_AI_ROOT / "src"
BRISCOLA_AI_MODELS = BRISCOLA_AI_ROOT / "data" / "models"

if str(BRISCOLA_AI_SRC) not in sys.path:
    sys.path.insert(0, str(BRISCOLA_AI_SRC))

from briscola_ai.domain.models import Card, Rank, Suit
from briscola_ai.domain.observation import PlayerObservation
from briscola_ai.domain.state import TrickRecord
from briscola_ai.ai.models.bc_model import BCModelAgent



SUIT_TO_ENUM = {
    "Bastoni": Suit.CLUBS,
    "Coppe": Suit.CUPS,
    "Danari": Suit.COINS,
    "Spade": Suit.SWORDS,
}
ENUM_TO_SUIT = {v: k for k, v in SUIT_TO_ENUM.items()}

RANK_TO_ENUM = {
    "Asso": Rank.ACE,
    "Due": Rank.TWO,
    "Tre": Rank.THREE,
    "Quattro": Rank.FOUR,
    "Cinque": Rank.FIVE,
    "Sei": Rank.SIX,
    "Sette": Rank.SEVEN,
    "Fante": Rank.JACK,
    "Cavallo": Rank.KNIGHT,
    "Re": Rank.KING,
}
ENUM_TO_RANK = {v: k for k, v in RANK_TO_ENUM.items()}

_TRICK_FIELDS = {f.name for f in fields(TrickRecord)}


def to_card(card_str: str) -> Card:
    val_str, seme_str = card_str.split("_")
    return Card(suit=SUIT_TO_ENUM[seme_str], rank=RANK_TO_ENUM[val_str])


def from_card(card: Card) -> str:
    return f"{ENUM_TO_RANK[card.rank]}_{ENUM_TO_SUIT[card.suit]}"


def card_to_id_canonical(card: Card) -> int:
    suit_idx = {Suit.CLUBS: 0, Suit.CUPS: 1, Suit.COINS: 2, Suit.SWORDS: 3}[card.suit]
    return suit_idx * 10 + (int(card.rank.number) - 1)


def make_trick_record(lead_card_str: str, lead_player_idx: int,
                      resp_card_str: str, resp_player_idx: int,
                      winner_idx: int, points: int, trick_idx: int) -> TrickRecord:
    kwargs = {
        "cards": (
            (to_card(lead_card_str), lead_player_idx),
            (to_card(resp_card_str), resp_player_idx),
        ),
        "winner_index": winner_idx,
        "points": points,
    }
    if "trick_index" in _TRICK_FIELDS:
        kwargs["trick_index"] = trick_idx
    if "lead_player" in _TRICK_FIELDS:
        kwargs["lead_player"] = lead_player_idx
    if "leader_index" in _TRICK_FIELDS:
        kwargs["leader_index"] = lead_player_idx
    return TrickRecord(**kwargs)


class BriscolaAIAdapter:
    """
    Wrapper per far giocare gli agenti di `ilCapo77/briscola.ai` dentro BriscolaGame.
    Convenzione indici seat:
      0 = tuo agente (player)
      1 = agente esterno briscola.ai (opponent)
    """

    def __init__(self, mode: str = "pimc_belief", seed: int = 42):
        self.rng = random.Random(seed)
        a2c_path = BRISCOLA_AI_MODELS / "best_a2c_v15.npz"
        belief_path = BRISCOLA_AI_MODELS / "belief_v0_h128_50k_seed20260702.npz"

        a2c_agent = BCModelAgent.from_npz(a2c_path)
        if mode == "a2c":
            self.agent = a2c_agent
            self.label = "briscola.ai (best_a2c_v15)"
        elif mode == "pimc_belief":
            from briscola_ai.ai.models.belief_model import load_belief_model_npz
            from briscola_ai.ai.agents.pimc import PIMCAgent

            belief_model = load_belief_model_npz(belief_path)
            self.agent = PIMCAgent(
                rollout_agent=a2c_agent,
                fallback=a2c_agent,
                num_determinizations=12,
                max_unknown_cards=8,
                use_endgame_solver=True,
                belief_model=belief_model,
                use_numba_search=False,
                name="bc_model_pimc_belief_12x8",
            )
            self.label = "briscola.ai (PIMC+Belief 12x8)"
        else:
            raise ValueError(f"Mode non valido: {mode}")

    def choose_card(
        self,
        hand: list[str],
        table_card: str | None,
        briscola_card: str,
        deck_size: int,
        captured_cards: list[str],
        trick_history: list[TrickRecord],
        my_points: int,
        opp_points: int,
        opp_hand_size: int,
        first_player_idx: int,
    ) -> str:
        hand_cards = tuple(to_card(c) for c in hand)
        trump = to_card(briscola_card)
        table_tuple = ((to_card(table_card), 0),) if table_card is not None else ()

        out_of_play = [0] * 40
        for c_str in captured_cards:
            out_of_play[card_to_id_canonical(to_card(c_str))] = 1
        if table_card is not None:
            out_of_play[card_to_id_canonical(to_card(table_card))] = 1

        seen = list(out_of_play)
        seen[card_to_id_canonical(trump)] = 1

        obs = PlayerObservation(
            num_players=2,
            is_team_game=False,
            teams=None,
            player_index=1,
            player_name="BriscolaAI",
            hand=hand_cards,
            trump_card=trump,
            deck_size=deck_size,
            table_cards=table_tuple,
            current_turn=1,
            first_player=first_player_idx,
            game_over=False,
            winner_index=None,
            winning_team=None,
            players_points=(opp_points, my_points),
            players_hand_sizes=(opp_hand_size, len(hand)),
            seen_cards_onehot=tuple(seen),
            out_of_play_cards_onehot=tuple(out_of_play),
            trick_history=tuple(trick_history),
        )

        idx = self.agent.choose_card_index(obs, rng=self.rng)
        return hand[idx]