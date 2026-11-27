"""
test_pruning_rq3.py — Misurazione del Filtraggio Logico Z3 e Funnel (RQ3)

Intercetta le predizioni neurali reali tramite wrapper su _stima_prob_mano
e calcola esattamente:
  1. Riduzione combinatoria della soglia probabilistica al 3% (Fase 1)
  2. Percentuale di potatura delle ipotesi non valide tramite Z3 (Fase 2)
  3. Evoluzione turno per turno (1-18) e nelle 3 macro-fasi

Esegui con:
    python test_pruning_rq3.py [--agent transformer|mlp|both] [--partite N] [--seed N]
"""

import argparse
import math
import os
import random
import sys
from collections import defaultdict
from itertools import combinations
from z3 import *

# Percorsi di root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.constants import MAZZO, VALORI, evaluate_winner
from src.game_engine.game_manager import BriscolaGame
from src.neuro.neuro_logic_engine import NeuroLogicEngine
from src.neuro.seq_neuro_logic_engine import SeqNeuroLogicEngine


# =============================================================================
#  BOT AVVERSARIO SMART
# =============================================================================

def _punti(c): return VALORI[c.split('_')[0]][0]
def _forza(c): return VALORI[c.split('_')[0]][1]
def _seme(c):  return c.split('_')[1]

class BotSmart:
    def choose_card(self, hand, carta_avversario, seme_briscola, mazzo_residuo):
        fase = mazzo_residuo / 34.0
        briscole = [c for c in hand if _seme(c) == seme_briscola]
        non_bris = [c for c in hand if _seme(c) != seme_briscola]
        lisci    = [c for c in non_bris if _punti(c) == 0]
        carichi  = [c for c in non_bris if _punti(c) > 0]

        if carta_avversario:
            p_avv = _punti(carta_avversario)
            nb_vin = [c for c in non_bris if evaluate_winner(carta_avversario, c, seme_briscola) == 2]
            if nb_vin:
                return min(nb_vin, key=_forza)
            if briscole and p_avv >= 10:
                b_vin = [c for c in briscole if evaluate_winner(carta_avversario, c, seme_briscola) == 2]
                if b_vin:
                    return min(b_vin, key=_forza)
            for pool in [lisci, carichi, briscole]:
                if pool:
                    return min(pool, key=lambda c: (_punti(c), _forza(c)))
        else:
            if fase < 0.3 and carichi:
                return max(carichi, key=_punti)
            for pool in [lisci, carichi, briscole]:
                if pool:
                    return min(pool, key=lambda c: (_punti(c), _forza(c)))
        return hand[0]


# =============================================================================
#  WRAPPER PULITO PER INTERCETTARE LE PROBABILITA REALI
# =============================================================================

class NeuralProbIntercepter:
    """
    Intercetta esattamente il vettore a 40 probabilita restituito da _stima_prob_mano
    (evitando il bug dell'indice di padding sui tensori 3D del Transformer).
    """
    def __init__(self, ai_engine):
        self.latest_probs = {}
        self.ai_engine = ai_engine
        self._orig_fn = ai_engine._stima_prob_mano

        def wrapped_stima(*args, **kwargs):
            probs = self._orig_fn(*args, **kwargs)
            self.latest_probs = {MAZZO[i]: float(probs[i]) for i in range(40)}
            return probs

        ai_engine._stima_prob_mano = wrapped_stima

    def reset(self):
        self.latest_probs = {}

    def close(self):
        self.ai_engine._stima_prob_mano = self._orig_fn


# =============================================================================
#  MISURAZIONE DEL FUNNEL (PROBABILISTICO + LOGICO Z3)
# =============================================================================

def calcola_metrica_funnel(ai_engine, probs_dict, hand_size: int, soglia_prob: float = 0.03) -> dict:
    fatti_certi = set(ai_engine.fatti_certi)
    n_ignote_reali = len([c for c in MAZZO if c not in fatti_certi])
    comb_grezze_teoriche = math.comb(n_ignote_reali, hand_size) if n_ignote_reali >= hand_size else 1

    # 1. Filtro probabilistico al 3% su TUTTE le 40 carte
    if probs_dict:
        candidate_cards = [c for c, p in probs_dict.items() if p >= soglia_prob]
    else:
        candidate_cards = [c for c in MAZZO if c not in fatti_certi]

    if len(candidate_cards) >= hand_size:
        comb_candidate = list(combinations(candidate_cards, hand_size))
    else:
        comb_candidate = [candidate_cards] if candidate_cards else []

    n_candidate = len(comb_candidate)

    # 2. Filtro Logico con Z3 (Verifica vincoli di disgiunzione)
    solver = Solver()
    opp_has = {c: Bool(f"h_{c}") for c in MAZZO}
    solver.add(PbEq([(opp_has[c], 1) for c in MAZZO], hand_size))
    for c in fatti_certi:
        solver.add(opp_has[c] == False)

    n_valide_sat = 0
    for combo in comb_candidate:
        solver.push()
        for c in combo:
            solver.add(opp_has[c] == True)
        if solver.check() == sat:
            n_valide_sat += 1
        solver.pop()

    prune_z3_pct = (1.0 - (n_valide_sat / n_candidate)) * 100.0 if n_candidate > 0 else 0.0

    return {
        "raw_comb": comb_grezze_teoriche,
        "n_candidate_3pct": n_candidate,
        "n_valid_sat": n_valide_sat,
        "prune_z3_pct": prune_z3_pct
    }


def esegui_benchmark_pruning(engine_name: str, engine_factory, n_partite: int, seed: int = 42):
    print(f"\n{'='*75}")
    print(f"  MISURAZIONE PRUNING RQ3 — Agente: {engine_name.upper()}")
    print(f"  Partite analizzate: {n_partite} | Seed: {seed}")
    print(f"{'='*75}\n")

    bot = BotSmart()
    stats_per_turno = defaultdict(lambda: {"raw": [], "cand": [], "sat": [], "prune": []})

    for p_idx in range(n_partite):
        random.seed(seed + p_idx)
        game = BriscolaGame()
        ai = engine_factory(game.seme_briscola)

        if hasattr(ai, "reset_history"):
            ai.reset_history()

        intercepter = NeuralProbIntercepter(ai)

        for c in game.player_hand:
            ai.add_my_card(c)
        ai.set_briscola_card(game.briscola_card)

        leader = random.choice([1, 2])
        turno = 0
        ha_aggiorna_punteggi = hasattr(ai, "aggiorna_punteggi")

        while game.player_hand and turno < 18:
            turno += 1
            mazzo_res = len(game.deck)
            h_size = len(game.player_hand)
            intercepter.reset()

            if leader == 1:
                if ha_aggiorna_punteggi:
                    ai.aggiorna_punteggi(game.player_points, game.opponent_points, sono_di_mano=True)

                m_ia = ai.get_best_move(game.player_hand, None, mazzo_res, deck_reale=game.deck)

                # Nei turni finali (N <= 6) scatta l'Endgame Solver: chiamiamo _stima_prob_mano
                # esplicitamente per misurare comunque cosa avrebbe predetto la rete
                if not intercepter.latest_probs:
                    ai._stima_prob_mano(game.player_hand, mazzo_res, None)

                misure = calcola_metrica_funnel(ai, intercepter.latest_probs, h_size)

                game.player_hand.remove(m_ia)
                ai.ia_plays_card(m_ia)
                m_bot = bot.choose_card(game.opponent_hand, m_ia, game.seme_briscola, mazzo_res)
                game.opponent_hand.remove(m_bot)

                esito = evaluate_winner(m_ia, m_bot, game.seme_briscola)
                punti = game.get_card_points(m_ia) + game.get_card_points(m_bot)

                ai.opponent_plays_card(m_bot)
                ai.analyze_opponent_move(m_bot, m_ia, 2, punti)

                if esito == 1:
                    game.player_points += punti
                    leader = 1
                else:
                    game.opponent_points += punti
                    leader = 2
            else:
                m_bot = bot.choose_card(game.opponent_hand, None, game.seme_briscola, mazzo_res)
                game.opponent_hand.remove(m_bot)

                if ha_aggiorna_punteggi:
                    ai.aggiorna_punteggi(game.player_points, game.opponent_points, sono_di_mano=False)

                m_ia = ai.get_best_move(game.player_hand, m_bot, mazzo_res, deck_reale=game.deck)

                if not intercepter.latest_probs:
                    ai._stima_prob_mano(game.player_hand, mazzo_res, m_bot)

                misure = calcola_metrica_funnel(ai, intercepter.latest_probs, h_size)

                game.player_hand.remove(m_ia)
                ai.ia_plays_card(m_ia)

                esito = evaluate_winner(m_bot, m_ia, game.seme_briscola)
                punti = game.get_card_points(m_bot) + game.get_card_points(m_ia)

                ai.opponent_plays_card(m_bot)
                ai.analyze_opponent_move(m_bot, m_ia, 1, punti)

                if esito == 1:
                    game.opponent_points += punti
                    leader = 2
                else:
                    game.player_points += punti
                    leader = 1

            stats_per_turno[turno]["raw"].append(misure["raw_comb"])
            stats_per_turno[turno]["cand"].append(misure["n_candidate_3pct"])
            stats_per_turno[turno]["sat"].append(misure["n_valid_sat"])
            stats_per_turno[turno]["prune"].append(misure["prune_z3_pct"])

            if game.deck:
                if len(game.deck) == 2:
                    ai.track_last_card(leader)
                c_ia = game.deck.pop(0) if leader == 1 else game.deck.pop(1)
                c_bot = game.deck.pop(0)
                game.player_hand.append(c_ia)
                game.opponent_hand.append(c_bot)
                ai.add_my_card(c_ia)
                ai.reset_behavioral_knowledge()

        intercepter.close()

    # Stampa tabella dettagliata Turno per Turno
    print(f"{'Turno':<6} {'Mondi Grezzi':<14} {'Candidati (3%)':<16} {'Validi Z3 (SAT)':<18} {'Z3 Pruning (%)':<15}")
    print("-" * 72)

    macro_fasi = {
        "Iniziale (1-6)": {"cand": [], "sat": [], "prune": []},
        "Media (7-12)":   {"cand": [], "sat": [], "prune": []},
        "Finale (13-18)": {"cand": [], "sat": [], "prune": []}
    }

    for t in range(1, 19):
        avg_raw   = sum(stats_per_turno[t]["raw"]) / len(stats_per_turno[t]["raw"])
        avg_cand  = sum(stats_per_turno[t]["cand"]) / len(stats_per_turno[t]["cand"])
        avg_sat   = sum(stats_per_turno[t]["sat"]) / len(stats_per_turno[t]["sat"])
        avg_prune = sum(stats_per_turno[t]["prune"]) / len(stats_per_turno[t]["prune"])

        print(f"{t:<6} {avg_raw:>10.0f}    {avg_cand:>12.1f}    {avg_sat:>14.1f}    {avg_prune:>12.1f}%")

        if 1 <= t <= 6:
            macro_fasi["Iniziale (1-6)"]["cand"].extend(stats_per_turno[t]["cand"])
            macro_fasi["Iniziale (1-6)"]["sat"].extend(stats_per_turno[t]["sat"])
            macro_fasi["Iniziale (1-6)"]["prune"].extend(stats_per_turno[t]["prune"])
        elif 7 <= t <= 12:
            macro_fasi["Media (7-12)"]["cand"].extend(stats_per_turno[t]["cand"])
            macro_fasi["Media (7-12)"]["sat"].extend(stats_per_turno[t]["sat"])
            macro_fasi["Media (7-12)"]["prune"].extend(stats_per_turno[t]["prune"])
        else:
            macro_fasi["Finale (13-18)"]["cand"].extend(stats_per_turno[t]["cand"])
            macro_fasi["Finale (13-18)"]["sat"].extend(stats_per_turno[t]["sat"])
            macro_fasi["Finale (13-18)"]["prune"].extend(stats_per_turno[t]["prune"])

    print("\n" + "="*72)
    print("  RIEPILOGO MACRO-FASI (DATI PER LA TABELLA DELLA TESI)")
    print("="*72)
    print(f"  {'Fase di Gioco':<18} {'Candidati Medi (3%)':<22} {'Validi Medi Z3':<18} {'Prune Z3 (%)':<14}")
    print("  " + "-"*68)
    for fase, d in macro_fasi.items():
        m_cand  = sum(d["cand"]) / len(d["cand"])
        m_sat   = sum(d["sat"]) / len(d["sat"])
        m_prune = sum(d["prune"]) / len(d["prune"])
        print(f"  {fase:<18} {m_cand:>16.1f}      {m_sat:>14.1f}    {m_prune:>10.1f}%")
    print("="*72 + "\n")


# =============================================================================
#  ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test Pruning Z3 e Funnel per RQ3")
    parser.add_argument("--agent", type=str, default="transformer", choices=["mlp", "transformer", "both"],
                        help="Agente da valutare (default: transformer)")
    parser.add_argument("--partite", type=int, default=200, help="Partite per il test (default: 200)")
    parser.add_argument("--seed", type=int, default=42, help="Seed deterministico")
    args = parser.parse_args()

    models_to_test = []
    if args.agent in ["mlp", "both"]:
        mlp_path = os.path.join(BASE_DIR, "models", "briscola_mlp_best.pt")
        if os.path.exists(mlp_path):
            models_to_test.append(("ResMLP", lambda sb: NeuroLogicEngine(sb, mlp_path)))
        else:
            print(f"[WARN] Modello MLP non trovato in {mlp_path}")

    if args.agent in ["transformer", "both"]:
        tr_path = os.path.join(BASE_DIR, "models", "briscola_transformer_v2_best.pt")
        
        if os.path.exists(tr_path):
            models_to_test.append(("Transformer", lambda sb: SeqNeuroLogicEngine(sb, tr_path)))
        else:
            print(f"[WARN] Modello Transformer non trovato in models/")

    if not models_to_test:
        print("[ERRORE] Nessun modello trovato in models/.")
        sys.exit(1)

    for name, factory in models_to_test:
        esegui_benchmark_pruning(name, factory, args.partite, args.seed)