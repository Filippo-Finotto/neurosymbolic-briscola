"""
test_head_to_head.py — Scontro Diretto: ResMLP vs Transformer (Neuro vs Neuro)

Esegui con:
    python test_head_to_head.py --partite 500 --seed 42

Caratteristiche:
- Scontro diretto puro tra NeuroLogicEngine (MLP) e SeqNeuroLogicEngine (Transformer).
- Entrambi usano lo stesso motore decisionale simbolico (Z3 + Minimax), differendo
  solo per il modello di credenza neurale.
- Modalità "Duplicate" (speculare): gioca ogni seed due volte invertendo chi parte per primo,
  eliminando il bias di apertura e la fortuna nelle pescate.
"""

import argparse
import os
import random
import sys
import time
from collections import defaultdict


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# --- IMPORT MODULI DI GIOCO E MOTORI NEURALI ---
try:
    from src.constants import MAZZO, VALORI, evaluate_winner
    from src.game_engine.game_manager import BriscolaGame
    from src.neuro.neuro_logic_engine import NeuroLogicEngine
    from src.neuro.seq_neuro_logic_engine import SeqNeuroLogicEngine
except ImportError:
    import importlib.util

    def _load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    base = os.path.dirname(os.path.abspath(__file__))
    _c = _load("constants", os.path.join(base, "constants.py"))
    _gm = _load("game_manager", os.path.join(base, "game_manager.py"))
    _ne = _load("neuro_logic_engine", os.path.join(base, "neuro_logic_engine.py"))
    _sne = _load("seq_neuro_logic_engine", os.path.join(base, "seq_neuro_logic_engine.py"))

    MAZZO = _c.MAZZO
    VALORI = _c.VALORI
    evaluate_winner = _c.evaluate_winner
    BriscolaGame = _gm.BriscolaGame
    NeuroLogicEngine = _ne.NeuroLogicEngine
    SeqNeuroLogicEngine = _sne.SeqNeuroLogicEngine


def gioca_singola_sfida(mlp_path: str, trans_path: str, initial_leader: int = 1,
                        verbose: bool = False, seed: int = None) -> dict:
    """
    Esegue una singola partita tra ResMLP (Player 1) e Transformer (Player 2).
    initial_leader: 1 se apre il ResMLP, 2 se apre il Transformer.
    """
    if seed is not None:
        random.seed(seed)

    game = BriscolaGame()

    # Inizializzazione dei due motori neurosimbolici
    agent_mlp = NeuroLogicEngine(game.seme_briscola, mlp_path)
    agent_trans = SeqNeuroLogicEngine(game.seme_briscola, trans_path)

    # Distribuzione delle mani iniziali
    # Player 1 = MLP, Player 2 = Transformer
    for c in game.player_hand:
        agent_mlp.add_my_card(c)
    agent_mlp.set_briscola_card(game.briscola_card)

    for c in game.opponent_hand:
        agent_trans.add_my_card(c)
    agent_trans.set_briscola_card(game.briscola_card)

    leader = initial_leader
    mano_n = 0

    if verbose:
        print(f"\n{'='*60}")
        print(f"SFIDA DIRETTA | Briscola: {game.briscola_card}")
        print(f"P1 (ResMLP):      {game.player_hand}")
        print(f"P2 (Transformer): {game.opponent_hand}")
        print(f"Primo di mano:    {'ResMLP' if leader == 1 else 'Transformer'}")
        print(f"{'='*60}")

    while game.player_hand and game.opponent_hand:
        mano_n += 1
        mazzo_res = len(game.deck)

        if leader == 1:
            # --- TURNO: ResMLP apre, Transformer risponde ---
            agent_mlp.aggiorna_punteggi(game.player_points, game.opponent_points, sono_di_mano=True)
            m_mlp = agent_mlp.get_best_move(game.player_hand, None, mazzo_res, deck_reale=game.deck)
            game.player_hand.remove(m_mlp)
            agent_mlp.ia_plays_card(m_mlp)
            agent_trans.opponent_plays_card(m_mlp)

            agent_trans.aggiorna_punteggi(game.opponent_points, game.player_points, sono_di_mano=False)
            m_trans = agent_trans.get_best_move(game.opponent_hand, m_mlp, mazzo_res, deck_reale=game.deck)
            game.opponent_hand.remove(m_trans)
            agent_trans.ia_plays_card(m_trans)
            agent_mlp.opponent_plays_card(m_trans)

            esito = evaluate_winner(m_mlp, m_trans, game.seme_briscola)
            punti = game.get_card_points(m_mlp) + game.get_card_points(m_trans)
            mlp_vince_mano = (esito == 1)

            agent_mlp.analyze_opponent_move(m_trans, m_mlp, 2, punti)
            agent_trans.analyze_opponent_move(m_mlp, m_trans, 1, punti)

        else:
            # --- TURNO: Transformer apre, ResMLP risponde ---
            agent_trans.aggiorna_punteggi(game.opponent_points, game.player_points, sono_di_mano=True)
            m_trans = agent_trans.get_best_move(game.opponent_hand, None, mazzo_res, deck_reale=game.deck)
            game.opponent_hand.remove(m_trans)
            agent_trans.ia_plays_card(m_trans)
            agent_mlp.opponent_plays_card(m_trans)

            agent_mlp.aggiorna_punteggi(game.player_points, game.opponent_points, sono_di_mano=False)
            m_mlp = agent_mlp.get_best_move(game.player_hand, m_trans, mazzo_res, deck_reale=game.deck)
            game.player_hand.remove(m_mlp)
            agent_mlp.ia_plays_card(m_mlp)
            agent_trans.opponent_plays_card(m_mlp)

            esito = evaluate_winner(m_trans, m_mlp, game.seme_briscola)
            punti = game.get_card_points(m_trans) + game.get_card_points(m_mlp)
            mlp_vince_mano = (esito == 2)

            agent_trans.analyze_opponent_move(m_mlp, m_trans, 2, punti)
            agent_mlp.analyze_opponent_move(m_trans, m_mlp, 1, punti)

        # Assegnazione punti e passaggio di mano
        if mlp_vince_mano:
            game.player_points += punti
            leader = 1
            tag = f"ResMLP      +{punti}"
        else:
            game.opponent_points += punti
            leader = 2
            tag = f"Transformer +{punti}"

        if verbose:
            print(f"  [{mano_n:02d}] MLP={m_mlp:<10} | TRANS={m_trans:<10} -> {tag}")

        # Pesca carte dal mazzo
        if game.deck:
            if len(game.deck) == 2:
                agent_mlp.track_last_card(leader)
                agent_trans.track_last_card(3 - leader)

            if leader == 1:
                c_mlp = game.deck.pop(0)
                c_trans = game.deck.pop(0)
            else:
                c_trans = game.deck.pop(0)
                c_mlp = game.deck.pop(0)

            game.player_hand.append(c_mlp)
            game.opponent_hand.append(c_trans)

            agent_mlp.add_my_card(c_mlp)
            agent_trans.add_my_card(c_trans)

            agent_mlp.reset_behavioral_knowledge()
            agent_trans.reset_behavioral_knowledge()

    # Risultato finale
    mlp_wins = game.player_points > game.opponent_points
    trans_wins = game.opponent_points > game.player_points
    draw = game.player_points == game.opponent_points

    if verbose:
        print(f"\n  FINALE: ResMLP {game.player_points} - Transformer {game.opponent_points}")
        esito_str = "MLP vince!" if mlp_wins else ("Transformer vince!" if trans_wins else "Pareggio!")
        print(f"  Esito: {esito_str}\n")

    return {
        "mlp_points": game.player_points,
        "trans_points": game.opponent_points,
        "mlp_wins": mlp_wins,
        "trans_wins": trans_wins,
        "draw": draw,
    }


def run_head_to_head_tournament(mlp_path: str, trans_path: str, n_partite: int,
                                mirrored: bool = True, base_seed: int = 42, verbose: bool = False):
    print(f"\n{'='*70}")
    print(f"  SCONTRO DIRETTO NEURO-SIMBOLICO: ResMLP vs TRANSFORMER")
    print(f"  Partite programmate: {n_partite} {'(x2 speculari = ' + str(n_partite*2) + ' totali)' if mirrored else ''}")
    print(f"  Modello ResMLP:      {mlp_path}")
    print(f"  Modello Transformer: {trans_path}")
    print(f"{'='*70}\n")

    stats = defaultdict(int)
    tot_pts_mlp = 0
    tot_pts_trans = 0
    t0 = time.time()

    total_matches = n_partite * 2 if mirrored else n_partite

    for i in range(n_partite):
        seed = base_seed + i if base_seed is not None else None

        if mirrored:
            # Gara A: MLP parte per primo
            res_a = gioca_singola_sfida(mlp_path, trans_path, initial_leader=1, verbose=verbose, seed=seed)
            # Gara B: Transformer parte per primo con lo stesso identico mazzo
            res_b = gioca_singola_sfida(mlp_path, trans_path, initial_leader=2, verbose=verbose, seed=seed)

            for res in [res_a, res_b]:
                if res["mlp_wins"]: stats["mlp_wins"] += 1
                elif res["trans_wins"]: stats["trans_wins"] += 1
                else: stats["draws"] += 1
                tot_pts_mlp += res["mlp_points"]
                tot_pts_trans += res["trans_points"]

            match_done = (i + 1) * 2
        else:
            initial_lead = random.choice([1, 2])
            res = gioca_singola_sfida(mlp_path, trans_path, initial_leader=initial_lead, verbose=verbose, seed=seed)
            if res["mlp_wins"]: stats["mlp_wins"] += 1
            elif res["trans_wins"]: stats["trans_wins"] += 1
            else: stats["draws"] += 1
            tot_pts_mlp += res["mlp_points"]
            tot_pts_trans += res["trans_points"]
            match_done = i + 1

        if match_done % 20 == 0 or match_done == total_matches:
            vel = match_done / (time.time() - t0)
            print(f"  [Progresso] {match_done:>4}/{total_matches} partite | "
                  f"Trans: {stats['trans_wins']} - MLP: {stats['mlp_wins']} - Pari: {stats['draws']} | "
                  f"Velocità: {vel:.1f} match/s", flush=True)

    elapsed = time.time() - t0
    win_mlp = (stats["mlp_wins"] / total_matches) * 100
    win_trans = (stats["trans_wins"] / total_matches) * 100
    draw_pct = (stats["draws"] / total_matches) * 100
    avg_mlp = tot_pts_mlp / total_matches
    avg_trans = tot_pts_trans / total_matches

    print(f"\n{'='*70}")
    print(f"  RISULTATI FINALI SCONTRO DIRETTO (Tempo: {elapsed/60:.1f} min)")
    print(f"{'='*70}")
    print(f"  Partite totali valide:  {total_matches}")
    print(f"  --------------------------------------------------")
    print(f"  Vittorie TRANSFORMER:   {stats['trans_wins']:>4} ({win_trans:>5.1f}%) | Media punti: {avg_trans:.2f}")
    print(f"  Vittorie ResMLP:        {stats['mlp_wins']:>4} ({win_mlp:>5.1f}%) | Media punti: {avg_mlp:.2f}")
    print(f"  Pareggi (60 a 60):      {stats['draws']:>4} ({draw_pct:>5.1f}%)")
    print(f"  --------------------------------------------------")
    diff = win_trans - win_mlp
    leader_mod = "TRANSFORMER" if diff > 0 else ("ResMLP" if diff < 0 else "PAREGGIO PERFETTO")
    print(f"  Vincitore scontro:      {leader_mod} (Margine netto: {abs(diff):+.1f}%)")
    print(f"{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(description="Test Head-to-Head: ResMLP vs Transformer")
    parser.add_argument("--partite", type=int, default=200, help="Numero di partite (o coppie di partite speculari)")
    parser.add_argument("--mlp_model", type=str, default=os.path.join(BASE_DIR, "models", "briscola_mlp_best.pt"), help="Path modello ResMLP")
    parser.add_argument("--trans_model", type=str, default=os.path.join(BASE_DIR, "models", "briscola_transformer_v2_best.pt"), help="Path modello Transformer")
    parser.add_argument("--no_mirror", action="store_true", help="Disattiva le partite speculari (mazzi duplicati)")
    parser.add_argument("--seed", type=int, default=42, help="Seed iniziale di riproducibilità")
    parser.add_argument("--verbose", action="store_true", help="Mostra log mossa per mossa")
    args = parser.parse_args()

    
    if not os.path.exists(args.mlp_model):
        print(f"[ERRORE] Modello MLP non trovato in: {args.mlp_model}")
        sys.exit(1)
    if not os.path.exists(args.trans_model):
        print(f"[ERRORE] Modello Transformer non trovato in: {args.trans_model}")
        sys.exit(1)

    run_head_to_head_tournament(
        mlp_path=args.mlp_model,
        trans_path=args.trans_model,
        n_partite=args.partite,
        mirrored=(not args.no_mirror),
        base_seed=args.seed,
        verbose=args.verbose
    )


if __name__ == "__main__":
    main()