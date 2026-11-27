"""
data_generator3.py — Generatore di Dataset Unico (100% Self-Play Simbolico)
===========================================================================

OBIETTIVO
---------
Generare un dataset unico e pulito basato esclusivamente su partite tra due 
istanze dell'Agente Simbolico (BriscolaLogic).

SCHEMA PULITO (99 colonne totali):
- Metadati (3): game_id, turn_id, is_leader
- Categoriche (5): briscola_id, my_card_0..2_id, played_card_id
- Numeriche (5): seme_briscola_id, mazzo_res, miei_punti, opp_punti, hand_pos
- Multi-Hot (40): pub_played_0..39 (carte giocate sul tavolo)
- Target principale (40): t_hand_0..39 (mano dell'avversario)
- Target ausiliari (6): t_suit_*, t_points, t_force
"""

import argparse
import csv
import os
import random
import time
import uuid
import multiprocessing as mp
from multiprocessing import Queue, Process

# --- UTILITY DI GIOCO ---
from src.game_engine.game_manager import BriscolaGame
from src.logic_engine.logic_engine import BriscolaLogic, _punti, _forza, _seme
from src.constants import evaluate_winner, MAZZO, SEMI

# --- COSTANTI GLOBALI ---
MAX_PUNTI_MANO = 33.0
MAX_FORZA_MANO = 36.0
NUM_CARTE_MANO = 3.0
TOKEN_PADDING = 40
MAX_RIGHE_PER_CHUNK = 100_000

# --- FUNZIONI PURE ---
def get_card_id(card):
    return MAZZO.index(card) if card in MAZZO else TOKEN_PADDING

def get_suit_counts(hand):
    counts = {"Danari": 0, "Coppe": 0, "Spade": 0, "Bastoni": 0}
    for c in hand:
        counts[_seme(c)] += 1
    return [counts[s] for s in SEMI]

def get_hand_stats(hand):
    pts = sum(_punti(c) for c in hand)
    force = sum(_forza(c) for c in hand)
    return pts, force

def genera_header_v3():
    meta = ["game_id", "turn_id", "is_leader"]
    cat_inputs = ["briscola_id", "my_card_0_id", "my_card_1_id", "my_card_2_id", "played_card_id"]
    num_inputs = ["seme_briscola_id", "mazzo_res", "miei_punti", "opp_punti", "hand_pos"]
    pub_inputs = [f"pub_played_{i}" for i in range(40)]
    target_hand = [f"t_hand_{i}" for i in range(40)]
    target_suits = [f"t_suit_{s}" for s in SEMI]
    target_meta = ["t_points", "t_force"]
    return meta + cat_inputs + num_inputs + pub_inputs + target_hand + target_suits + target_meta

def encode_row_v3(game, my_hand, opp_hand, turn_id, is_leader, carta_avv, pub_played, game_id):
    # Metadati puliti
    row = [game_id, turn_id, is_leader]
    
    # 1. Feature Categoriche (IDs)
    row.append(get_card_id(game.briscola_card))
    my_cards = [get_card_id(c) for c in my_hand]
    while len(my_cards) < 3:
        my_cards.append(TOKEN_PADDING)
    row.extend(my_cards)
    row.append(get_card_id(carta_avv) if carta_avv else TOKEN_PADDING)
    
    # 2. Feature Numeriche/Continue
    row.append(SEMI.index(game.seme_briscola) / 3.0)
    row.append(len(game.deck) / 34.0)
    row.append(game.player_points / 120.0)
    row.append(game.opponent_points / 120.0)
    row.append(1.0 if is_leader == 1 else 0.0)
    
    # 3. Carte Pubbliche sul Tavolo (Multi-Hot 40 bit)
    pub_vec = [0] * 40
    for c in pub_played:
        if c in MAZZO:
            pub_vec[MAZZO.index(c)] = 1
    row.extend(pub_vec)
    
    # 4. Target Principale: Mano Avversaria (Multi-Hot 40 bit)
    target_hand = [0] * 40
    if is_leader == 1:
        hidden_hand = list(opp_hand)
    else:
        hidden_hand = [c for c in opp_hand if c != carta_avv]
    
    for c in hidden_hand:
        if c in MAZZO:
            target_hand[MAZZO.index(c)] = 1
    row.extend(target_hand)
    
    # 5. Target Ausiliari (Semi e Meta-stats)
    suit_counts = get_suit_counts(hidden_hand)
    target_suits = [count / NUM_CARTE_MANO for count in suit_counts]
    row.extend(target_suits)
    
    pts, force = get_hand_stats(hidden_hand)
    row.append(pts / MAX_PUNTI_MANO)
    row.append(force / MAX_FORZA_MANO)
    
    return row

def esegui_partita_simbolica_singola(game_id):
    """Esegue una singola partita Simbolico vs Simbolico."""
    try:
        game = BriscolaGame()
        agente1 = BriscolaLogic(game.seme_briscola)
        agente2 = BriscolaLogic(game.seme_briscola)
        
        for c in game.player_hand:
            agente1.add_my_card(c)
        for c in game.opponent_hand:
            agente2.add_my_card(c)
            
        agente1.set_briscola_card(game.briscola_card)
        agente2.set_briscola_card(game.briscola_card)
        
        pub_played = set()
        leader = random.choice([1, 2])
        rows = []
        turn_id = 1
        
        while game.player_hand and game.opponent_hand:
            m1, m2 = None, None
            mazzo_res = len(game.deck)
            
            if leader == 1:
                m1 = agente1.get_best_move(game.player_hand, None, mazzo_res, deck_reale=game.deck)
                row = encode_row_v3(game, game.player_hand, game.opponent_hand, turn_id, 1, None, pub_played, game_id)
                rows.append(row)
                m2 = agente2.get_best_move(game.opponent_hand, m1, mazzo_res, deck_reale=game.deck)
            else:
                m2 = agente2.get_best_move(game.opponent_hand, None, mazzo_res, deck_reale=game.deck)
                row = encode_row_v3(game, game.player_hand, game.opponent_hand, turn_id, 0, m2, pub_played, game_id)
                rows.append(row)
                m1 = agente1.get_best_move(game.player_hand, m2, mazzo_res, deck_reale=game.deck)
            
            game.player_hand.remove(m1)
            game.opponent_hand.remove(m2)
            
            agente1.ia_plays_card(m1)
            agente1.opponent_plays_card(m2)
            agente2.ia_plays_card(m2)
            agente2.opponent_plays_card(m1)
            
            pub_played.add(m1)
            pub_played.add(m2)
            
            if leader == 1:
                esito = evaluate_winner(m1, m2, game.seme_briscola)
            else:
                esito = evaluate_winner(m2, m1, game.seme_briscola)
            
            punti = game.get_card_points(m1) + game.get_card_points(m2)
            
            if (leader == 1 and esito == 1) or (leader == 2 and esito == 2):
                if leader == 1:
                    game.player_points += punti
                else:
                    game.opponent_points += punti
            else:
                if leader == 1:
                    game.opponent_points += punti
                    leader = 2
                else:
                    game.player_points += punti
                    leader = 1
            
            # Pesca carte
            if game.deck:
                if len(game.deck) == 2:
                    agente1.track_last_card(leader)
                    agente2.track_last_card(3 - leader)
                
                if leader == 1:
                    if game.deck:
                        c1 = game.deck.pop(0)
                        game.player_hand.append(c1)
                        agente1.add_my_card(c1)
                    if game.deck:
                        c2 = game.deck.pop(0)
                        game.opponent_hand.append(c2)
                        agente2.add_my_card(c2)
                else:
                    if game.deck:
                        c2 = game.deck.pop(0)
                        game.opponent_hand.append(c2)
                        agente2.add_my_card(c2)
                    if game.deck:
                        c1 = game.deck.pop(0)
                        game.player_hand.append(c1)
                        agente1.add_my_card(c1)
                
                agente1.reset_behavioral_knowledge()
                agente2.reset_behavioral_knowledge()
            
            turn_id += 1
        
        return rows
    except Exception as e:
        return None

def worker_process(worker_id, task_queue, result_queue):
    """Worker process — gestisce i task di simulazione in parallelo."""
    while True:
        try:
            task = task_queue.get(timeout=1)
            if task is None:
                break
            
            game_id = task
            rows = esegui_partita_simbolica_singola(game_id)
            
            if rows:
                result_queue.put(('success', game_id, rows))
            else:
                result_queue.put(('empty', game_id, None))
        except Exception:
            continue

def writer_process(output_dir, result_queue, total_partite):
    """Writer process — salva i dati in file CSV suddivisi in chunk."""
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("Writer")
    
    header = genera_header_v3()
    chunk_id = 1
    rows_buffer = []
    partite_processate = 0
    righe_totali = 0
    start_time = time.time()
    
    chunk_file = os.path.join(output_dir, f"dataset_chunk_{chunk_id:04d}.csv")
    os.makedirs(output_dir, exist_ok=True)
    f = open(chunk_file, 'w', newline='', encoding='utf-8')
    writer = csv.writer(f)
    writer.writerow(header)
    
    logger.info(f"Writer avviato -> {chunk_file}")
    
    try:
        while True:
            try:
                result = result_queue.get(timeout=2)
            except Exception:
                if partite_processate >= total_partite:
                    break
                continue
            
            if result is None:
                break
            
            if result[0] == 'success':
                _, game_id, rows = result
                rows_buffer.extend(rows)
                partite_processate += 1
                righe_totali += len(rows)
                
                if len(rows_buffer) >= MAX_RIGHE_PER_CHUNK:
                    writer.writerows(rows_buffer)
                    f.flush()
                    rows_buffer = []
                    chunk_id += 1
                    f.close()
                    chunk_file = os.path.join(output_dir, f"dataset_chunk_{chunk_id:04d}.csv")
                    f = open(chunk_file, 'w', newline='', encoding='utf-8')
                    writer = csv.writer(f)
                    writer.writerow(header)
                    logger.info(f"Nuovo chunk creato: {chunk_file}")
            
            elif result[0] == 'empty':
                partite_processate += 1
            
            if partite_processate % 2500 == 0 or partite_processate == total_partite:
                elapsed = time.time() - start_time
                rate = partite_processate / elapsed if elapsed > 0 else 0
                remaining = (total_partite - partite_processate) / rate if rate > 0 else 0
                logger.info(f"Progresso: {partite_processate:,}/{total_partite:,} partite | "
                          f"Righe: {righe_totali:,} | Vel: {rate:.1f} p/s | "
                          f"ETA: {remaining/60:.1f} min")
        
        if rows_buffer:
            writer.writerows(rows_buffer)
            f.flush()
    finally:
        f.close()
    
    logger.info(f"Generazione completata: {partite_processate:,} partite, {righe_totali:,} righe totali.")

def main():
    parser = argparse.ArgumentParser(description="Generatore Dataset Unico v3 (Self-Play Simbolico)")
    parser.add_argument("--partite", type=int, default=100000, help="Numero di partite da generare (default: 100000)")
    parser.add_argument("--output_dir", type=str, default="data/dataset_v3", help="Directory di output per i chunk CSV")
    parser.add_argument("--workers", type=int, default=None, help="Numero di worker CPU")
    args = parser.parse_args()
    
    if args.workers is None:
        args.workers = max(1, mp.cpu_count() - 2)
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"{'='*70}")
    print(f"  GENERATORE DATASET UNICO V3 (100% SELF-PLAY SIMBOLICO)")
    print(f"  Partite totali: {args.partite:,}")
    print(f"  Directory output: {args.output_dir}")
    print(f"  Worker CPU usati: {args.workers}")
    print(f"{'='*70}\n")
    
    task_queue = Queue(maxsize=args.workers * 10)
    result_queue = Queue(maxsize=args.workers * 10)
    
    writer = Process(target=writer_process, args=(args.output_dir, result_queue, args.partite))
    writer.daemon = True
    writer.start()
    
    workers = []
    for i in range(args.workers):
        p = Process(target=worker_process, args=(i, task_queue, result_queue))
        p.daemon = True
        p.start()
        workers.append(p)
    
    print("Inizio invio task ai worker...")
    batch_size = 10000
    for i in range(0, args.partite, batch_size):
        end = min(i + batch_size, args.partite)
        for j in range(i, end):
            game_id = str(uuid.uuid4())[:8]
            task_queue.put(game_id)
    
    # Invio segnali di stop
    for _ in range(args.workers):
        task_queue.put(None)
    
    for p in workers:
        p.join()
    
    result_queue.put(None)
    writer.join()
    
    print(f"\n{'='*70}")
    print(f"  GENERAZIONE COMPLETATA CON SUCCESSO!")
    print(f"  Dataset salvato in: {args.output_dir}")
    print(f"{'='*70}")

if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()