"""
test_ablation_rq1.py — Studio di Ablazione Progressivo a 5 Livelli per RQ1
==========================================================================
Isola individualmente:
    L0: Naive Minimax (Baseline unconstrained)
    Tier 1: + K_certain (Fatti certi e Z3)
    Tier 2: + B_soft (Comportamentale)
    Tier 3: + M_opp (Penalita info)
    Tier 4: + L4 Gerarchia Dinamica Briscole (senza endgame esatto)
    Tier 5: + Exact Endgame Solver (Z3 a fine partita, N <= 6)
"""

import argparse
import math
import os
import random
import sys
from itertools import combinations
from z3 import *

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.constants import MAZZO, VALORI, evaluate_winner
from src.game_engine.game_manager import BriscolaGame
from src.logic_engine.logic_engine import (
    BriscolaLogic, KBAvversario, _punti, _forza, _seme, _risposta_razionale,
    _gerarchia_briscole_residua, forza_effettiva_briscola,
    is_briscola_dominante, valore_strategico_briscola,
    N_MONDI, N_MONDI_MINIMAX, MINIMAX_DEPTH, SOGLIA_ENDGAME, PESO_INFO_PENALTY
)

class LogicAgentAblation(BriscolaLogic):
    def __init__(self, seme_briscola: str,
                 enable_l1: bool = True,
                 enable_l2: bool = True,
                 enable_l3: bool = True,
                 enable_l4: bool = True,
                 enable_endgame: bool = True):
        super().__init__(seme_briscola)
        self.enable_l1 = enable_l1
        self.enable_l2 = enable_l2
        self.enable_l3 = enable_l3
        self.enable_l4 = enable_l4
        self.enable_endgame = enable_endgame

        if not self.enable_l3:
            self._kb_avv = None

    def set_briscola_card(self, carta: str):
        super().set_briscola_card(carta)
        if not self.enable_l3:
            self._kb_avv = None

    def opponent_plays_card(self, carta: str):
        if self.enable_l1:
            super().opponent_plays_card(carta)

    def ia_plays_card(self, carta: str):
        if self.enable_l1:
            super().ia_plays_card(carta)
        else:
            if carta in self._mano_ia_snapshot:
                self._mano_ia_snapshot.remove(carta)

    def analyze_opponent_move(self, m_u: str, m_ia: str, leader: int, punti_tavolo: int):
        if self.enable_l2 and self.enable_l1:
            super().analyze_opponent_move(m_u, m_ia, leader, punti_tavolo)

    def _campiona_mondi(self, hand_size: int, n_max: int = N_MONDI) -> list:
        if not self.enable_l1:
            escluse = set(self._mano_ia_snapshot)
            if self.briscola_in_tavola:
                escluse.add(self.briscola_in_tavola)
            disponibili = [c for c in MAZZO if c not in escluse]
            if len(disponibili) < hand_size:
                return [disponibili[:]] if disponibili else []
            return [random.sample(disponibili, hand_size) for _ in range(n_max)]

        ignote = [c for c in MAZZO if c not in self.fatti_certi]
        if len(ignote) < hand_size:
            return [ignote[:]] if ignote else []

        mondi = []
        tentativi = 0
        while len(mondi) < n_max and tentativi < 80:
            tentativi += 1
            cand = random.sample(ignote, hand_size)
            if cand in mondi: continue
            self.solver.push()
            for c in cand: self.solver.add(self.opp_has[c] == True)
            if self.solver.check() == sat:
                mondi.append(cand)
            self.solver.pop()

        if not mondi:
            mondi.append(random.sample(ignote, hand_size))
        return mondi

    def get_best_move(self, ai_hand, mossa_u=None, mazzo_residuo=34, deck_reale=None):
        if self.enable_l1:
            self._rebuild_solver(hand_size=len(ai_hand))

        n_libere = len(self._carte_libere()) if self.enable_l1 else 30

        # L'Endgame Solver esatto Z3 scatta solo se abilitato esplicitamente
        if self.enable_endgame and self.enable_l1 and n_libere <= SOGLIA_ENDGAME:
            mossa_esatta = self._get_best_move_endgame(ai_hand, mossa_u, deck_reale)
            if mossa_esatta is not None:
                return mossa_esatta

        mondi = self._campiona_mondi(hand_size=len(ai_hand), n_max=N_MONDI)
        if not mondi:
            return ai_hand[0]

        fase_gioco = mazzo_residuo / 34.0
        deck_sim   = list(deck_reale) if deck_reale else []
        leader     = 2 if mossa_u else 1

        best_utility = float('-inf')
        best_card    = ai_hand[0]

        for mia_carta in ai_hand:
            s_m      = _seme(mia_carta)
            punti_m  = _punti(mia_carta)
            forza_m  = _forza(mia_carta)
            is_bris  = (s_m == self.seme_briscola)
            ai_senza = [c for c in ai_hand if c != mia_carta]

            val_strategico_bris = 0.0
            is_dominante        = False
            rango_effettivo     = -1
            if self.enable_l4 and is_bris:
                val_strategico_bris = valore_strategico_briscola(mia_carta, self.fatti_certi, self.seme_briscola)
                is_dominante        = is_briscola_dominante(mia_carta, self.fatti_certi, self.seme_briscola)
                rango_effettivo     = forza_effettiva_briscola(mia_carta, self.fatti_certi, self.seme_briscola)

            val_mm = self._valuta_con_minimax(mia_carta, ai_senza, mossa_u, mondi, deck_sim, leader)

            punti_netti = 0.0
            for mano_opp in mondi:
                if mossa_u:
                    vin = evaluate_winner(mossa_u, mia_carta, self.seme_briscola)
                    p   = _punti(mossa_u) + punti_m
                    punti_netti += p if vin == 2 else -p
                else:
                    risp = _risposta_razionale(mia_carta, mano_opp, self.seme_briscola)
                    vin  = evaluate_winner(mia_carta, risp, self.seme_briscola)
                    p    = punti_m + _punti(risp)
                    punti_netti += p if vin == 1 else -p
            avg_eur = punti_netti / len(mondi)

            peso_mm = 0.3 + 0.7 * (1.0 - fase_gioco)
            utility = peso_mm * val_mm + (1.0 - peso_mm) * avg_eur

            if self.enable_l3 and self._kb_avv is not None:
                info_rivelata = self._kb_avv.informazione_rivelata_da(mia_carta, ai_hand)
                utility -= PESO_INFO_PENALTY * info_rivelata * fase_gioco

            if self.enable_l2:
                if mossa_u and is_bris and self.opp_loaded_weight > 0.1:
                    if _punti(mossa_u) >= 10:
                        utility += 15.0 * self.opp_loaded_weight
                if self.punti_lasciati_di_fila >= 2 and not mossa_u and punti_m >= 10:
                    utility += 8.0 * min(self.punti_lasciati_di_fila / 3.0, 1.0)

            if self.enable_l4 and is_bris:
                if is_dominante and mossa_u:
                    p_avv = _punti(mossa_u)
                    if p_avv >= 3:
                        utility += 20.0 * (p_avv / 11.0)
                elif val_strategico_bris > 0.6 and not is_dominante:
                    if mossa_u and _punti(mossa_u) < 4:
                        utility -= 12.0 * val_strategico_bris * fase_gioco
                elif val_strategico_bris < 0.35 and not mossa_u:
                    utility += 8.0 * (1.0 - val_strategico_bris) * (1.0 - fase_gioco)
                if self._n_briscole_vive <= 3 and not is_dominante and not mossa_u:
                    utility -= 15.0 * (1.0 - val_strategico_bris)

            if not mossa_u:
                if punti_m > 0: utility -= (punti_m * 5.0) * fase_gioco
                if is_bris: utility -= 50.0 * fase_gioco * (1.0 + val_strategico_bris)
                utility -= forza_m * 1.5
            else:
                p_u = _punti(mossa_u)
                if avg_eur < 0: utility -= punti_m * 3.0
                if is_bris:
                    penalty_base = 25.0 + punti_m
                    if is_dominante: penalty_base *= 0.2
                    elif val_strategico_bris > 0.6: penalty_base *= 0.6
                    penalty = penalty_base * fase_gioco
                    if p_u >= 10: penalty *= 0.1
                    elif p_u >= 4: penalty *= 0.4
                    utility -= penalty
                utility -= forza_m * 0.5

            if utility > best_utility:
                best_utility = utility
                best_card    = mia_carta

        return best_card


L0_NAIVE = (
    "L0 (Naive Minimax)",
    lambda sb: LogicAgentAblation(sb, enable_l1=False, enable_l2=False, enable_l3=False, enable_l4=False, enable_endgame=False)
)

PROGRESSIVE_TIERS = [
    ("Tier 1 (+ K_certain & Z3)",
     lambda sb: LogicAgentAblation(sb, enable_l1=True,  enable_l2=False, enable_l3=False, enable_l4=False, enable_endgame=False)),

    ("Tier 2 (+ B_soft Beliefs)",
     lambda sb: LogicAgentAblation(sb, enable_l1=True,  enable_l2=True,  enable_l3=False, enable_l4=False, enable_endgame=False)),

    ("Tier 3 (+ M_opp Info Model)",
     lambda sb: LogicAgentAblation(sb, enable_l1=True,  enable_l2=True,  enable_l3=True,  enable_l4=False, enable_endgame=False)),

    ("Tier 4 (+ Dynamic Trumps L4)",
     lambda sb: LogicAgentAblation(sb, enable_l1=True,  enable_l2=True,  enable_l3=True,  enable_l4=True,  enable_endgame=False)),

    ("Tier 5 (+ Exact Z3 Endgame)",
     lambda sb: LogicAgentAblation(sb, enable_l1=True,  enable_l2=True,  enable_l3=True,  enable_l4=True,  enable_endgame=True)),
]


def gioca_partita(factory1, factory2) -> dict:
    game = BriscolaGame()
    p1 = factory1(game.seme_briscola)
    p2 = factory2(game.seme_briscola)

    for c in game.player_hand:   p1.add_my_card(c)
    p1.set_briscola_card(game.briscola_card)
    for c in game.opponent_hand: p2.add_my_card(c)
    p2.set_briscola_card(game.briscola_card)

    leader = random.choice([1, 2])

    while game.player_hand:
        mazzo_res = len(game.deck)
        if leader == 1:
            m1 = p1.get_best_move(game.player_hand, None, mazzo_res, deck_reale=game.deck)
            game.player_hand.remove(m1); p1.ia_plays_card(m1); p2.opponent_plays_card(m1)
            m2 = p2.get_best_move(game.opponent_hand, m1, mazzo_res, deck_reale=game.deck)
            game.opponent_hand.remove(m2); p2.ia_plays_card(m2); p1.opponent_plays_card(m2)
            esito = evaluate_winner(m1, m2, game.seme_briscola)
            punti = game.get_card_points(m1) + game.get_card_points(m2)
            p1_vince = (esito == 1)
            p1.analyze_opponent_move(m2, m1, 2, punti)
            p2.analyze_opponent_move(m1, m2, 1, punti)
        else:
            m2 = p2.get_best_move(game.opponent_hand, None, mazzo_res, deck_reale=game.deck)
            game.opponent_hand.remove(m2); p2.ia_plays_card(m2); p1.opponent_plays_card(m2)
            m1 = p1.get_best_move(game.player_hand, m2, mazzo_res, deck_reale=game.deck)
            game.player_hand.remove(m1); p1.ia_plays_card(m1); p2.opponent_plays_card(m1)
            esito = evaluate_winner(m2, m1, game.seme_briscola)
            punti = game.get_card_points(m2) + game.get_card_points(m1)
            p1_vince = (esito == 2)
            p1.analyze_opponent_move(m2, m1, 1, punti)
            p2.analyze_opponent_move(m1, m2, 2, punti)

        if p1_vince: game.player_points += punti; leader = 1
        else: game.opponent_points += punti; leader = 2

        if game.deck:
            if len(game.deck) == 2:
                p1.track_last_card(leader)
                p2.track_last_card(3 - leader)
            c1 = game.deck.pop(0) if leader == 1 else game.deck.pop(1)
            c2 = game.deck.pop(0)
            game.player_hand.append(c1); game.opponent_hand.append(c2)
            p1.add_my_card(c1); p1.reset_behavioral_knowledge()
            p2.add_my_card(c2); p2.reset_behavioral_knowledge()

    return {
        "p1_win": game.player_points > game.opponent_points,
        "p2_win": game.opponent_points > game.player_points,
        "draw":   game.player_points == game.opponent_points
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--partite", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    b_name, b_factory = L0_NAIVE
    print(f"\n{'='*75}\n  STUDIO DI ABLAZIONE RQ1 (5 TIER PROGRESSIVI)\n{'='*75}")
    for idx, (t_name, t_factory) in enumerate(PROGRESSIVE_TIERS, 1):
        l0_w = t_w = draws = 0
        for i in range(args.partite):
            random.seed(args.seed + (idx * args.partite) + i)
            res = gioca_partita(b_factory, t_factory)
            if res["p1_win"]: l0_w += 1
            elif res["p2_win"]: t_w += 1
            else: draws += 1
        print(f"[{idx}/5] {b_name} ({l0_w*100/args.partite:.1f}%) vs {t_name} ({t_w*100/args.partite:.1f}%) | Pareggi: {draws}")

if __name__ == "__main__":
    main()