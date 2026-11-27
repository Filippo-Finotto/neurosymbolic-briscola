# benchmark_vs_briscola_ai.py
import argparse
import os
import random
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.constants import evaluate_winner
from src.game_engine.game_manager import BriscolaGame
from src.logic_engine.logic_engine import BriscolaLogic
from src.neuro.neuro_logic_engine import NeuroLogicEngine
from src.neuro.seq_neuro_logic_engine import SeqNeuroLogicEngine
from external_bots.briscola_ai_adapter import BriscolaAIAdapter, make_trick_record


class RandomBot:
    def get_best_move(self, hand, mossa_u=None, mazzo_residuo=34, deck_reale=None):
        return random.choice(hand)


def run_matchup(name: str, ai_factory, ext_bot: BriscolaAIAdapter,
                n_partite: int = 1000, seed: int = 42):
    wins = losses = draws = 0
    tot_pts_ai = tot_pts_ext = 0

    for p_idx in range(n_partite):
        random.seed(seed + p_idx)
        game = BriscolaGame()
        ai = ai_factory(game.seme_briscola)
        is_logic_agent = isinstance(ai, BriscolaLogic)

        if hasattr(ai, "reset_history"):
            ai.reset_history()
        if is_logic_agent:
            for c in game.player_hand:
                ai.add_my_card(c)
            ai.set_briscola_card(game.briscola_card)

        captured_cards = []
        trick_history = []
        leader = random.choice([1, 2])  # 1 = tuo AI (seat 0), 2 = briscola.ai (seat 1)
        ha_aggiorna_punteggi = hasattr(ai, "aggiorna_punteggi")
        trick_idx = 0

        while game.player_hand:
            mazzo_res = len(game.deck)
            first_seat = 0 if leader == 1 else 1

            if leader == 1:
                if ha_aggiorna_punteggi:
                    ai.aggiorna_punteggi(game.player_points, game.opponent_points, sono_di_mano=True)
                m_ai = ai.get_best_move(game.player_hand, None, mazzo_res, deck_reale=game.deck)
                game.player_hand.remove(m_ai)
                if is_logic_agent:
                    ai.ia_plays_card(m_ai)

                m_ext = ext_bot.choose_card(
                    hand=game.opponent_hand,
                    table_card=m_ai,
                    briscola_card=game.briscola_card,
                    deck_size=mazzo_res,
                    captured_cards=captured_cards,
                    trick_history=trick_history,
                    my_points=game.opponent_points,
                    opp_points=game.player_points,
                    opp_hand_size=len(game.player_hand),
                    first_player_idx=first_seat,
                )
                game.opponent_hand.remove(m_ext)

                esito = evaluate_winner(m_ai, m_ext, game.seme_briscola)
                punti = game.get_card_points(m_ai) + game.get_card_points(m_ext)
                winner_seat = 0 if esito == 1 else 1

                captured_cards.extend([m_ai, m_ext])
                trick_history.append(
                    make_trick_record(m_ai, 0, m_ext, 1, winner_seat, punti, trick_idx)
                )

                if is_logic_agent:
                    ai.opponent_plays_card(m_ext)
                    ai.analyze_opponent_move(m_ext, m_ai, 2, punti)

                if esito == 1:
                    game.player_points += punti
                    leader = 1
                else:
                    game.opponent_points += punti
                    leader = 2
            else:
                m_ext = ext_bot.choose_card(
                    hand=game.opponent_hand,
                    table_card=None,
                    briscola_card=game.briscola_card,
                    deck_size=mazzo_res,
                    captured_cards=captured_cards,
                    trick_history=trick_history,
                    my_points=game.opponent_points,
                    opp_points=game.player_points,
                    opp_hand_size=len(game.player_hand),
                    first_player_idx=first_seat,
                )
                game.opponent_hand.remove(m_ext)

                if ha_aggiorna_punteggi:
                    ai.aggiorna_punteggi(game.player_points, game.opponent_points, sono_di_mano=False)
                m_ai = ai.get_best_move(game.player_hand, m_ext, mazzo_res, deck_reale=game.deck)
                game.player_hand.remove(m_ai)
                if is_logic_agent:
                    ai.ia_plays_card(m_ai)

                esito = evaluate_winner(m_ext, m_ai, game.seme_briscola)
                punti = game.get_card_points(m_ext) + game.get_card_points(m_ai)
                winner_seat = 1 if esito == 1 else 0

                captured_cards.extend([m_ext, m_ai])
                trick_history.append(
                    make_trick_record(m_ext, 1, m_ai, 0, winner_seat, punti, trick_idx)
                )

                if is_logic_agent:
                    ai.opponent_plays_card(m_ext)
                    ai.analyze_opponent_move(m_ext, m_ai, 1, punti)

                if esito == 1:
                    game.opponent_points += punti
                    leader = 2
                else:
                    game.player_points += punti
                    leader = 1

            trick_idx += 1
            if game.deck:
                if is_logic_agent and len(game.deck) == 2:
                    ai.track_last_card(leader)
                c_ai = game.deck.pop(0) if leader == 1 else game.deck.pop(1)
                c_ext = game.deck.pop(0)
                game.player_hand.append(c_ai)
                game.opponent_hand.append(c_ext)
                if is_logic_agent:
                    ai.add_my_card(c_ai)
                    ai.reset_behavioral_knowledge()

        tot_pts_ai += game.player_points
        tot_pts_ext += game.opponent_points
        if game.player_points > game.opponent_points:
            wins += 1
        elif game.player_points < game.opponent_points:
            losses += 1
        else:
            draws += 1

    print(f"{name:<22} | Win: {wins/n_partite*100:5.1f}% | "
          f"Loss: {losses/n_partite*100:5.1f}% | Draw: {draws/n_partite*100:4.1f}% | "
          f"Avg Pts: {tot_pts_ai/n_partite:5.1f} vs {tot_pts_ext/n_partite:5.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["a2c", "pimc_belief", "both"], default="both")
    parser.add_argument("--partite", type=int, default=1000)
    args = parser.parse_args()

    modes = ["a2c", "pimc_belief"] if args.mode == "both" else [args.mode]

    mlp_path = os.path.join(BASE_DIR, "models", "briscola_mlp_best.pt")
    tr_path = os.path.join(BASE_DIR, "models", "briscola_transformer_v2_best.pt")


    for mode in modes:
        ext = BriscolaAIAdapter(mode=mode, seed=42)
        print(f"\n=== SANITY CHECK (200 partite vs RandomBot) — {ext.label} ===")
        run_matchup("RandomBot (check)", lambda sb: RandomBot(), ext, n_partite=200, seed=42)

        print(f"\n=== TORNEO CONTRO {ext.label} — {args.partite} partite ===")
        run_matchup("Pure Symbolic", lambda sb: BriscolaLogic(sb), ext, n_partite=args.partite, seed=42)
        run_matchup("NS-MLP", lambda sb: NeuroLogicEngine(sb, mlp_path), ext, n_partite=args.partite, seed=42)
        run_matchup("NS-Transformer", lambda sb: SeqNeuroLogicEngine(sb, tr_path), ext, n_partite=args.partite, seed=42)