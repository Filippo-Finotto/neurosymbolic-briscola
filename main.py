import sys
import os
import argparse
from src.game_engine.game_manager import BriscolaGame
from src.logic_engine.logic_engine import BriscolaLogic
from src.neuro.neuro_logic_engine import NeuroLogicEngine
from src.neuro.seq_neuro_logic_engine import SeqNeuroLogicEngine

def gioca(model_mlp_path="models/briscola_mlp_best.pt", 
          model_trans_path="models/briscola_transformer_v2_best.pt"):
    
    # 1. Inizializzazione del gioco (Verità del mazzo)
    game = BriscolaGame()
    
    # 2. Menu interattivo di selezione dell'avversario
    print("\n" + "="*50)
    print("          SELEZIONE AVVERSARIO DI GIOCO")
    print("="*50)
    print("Contro quale Intelligenza Artificiale vuoi giocare?")
    print("  [1] IA Simbolica Pura (Regole e euristica logica)")
    print("  [2] IA Neuro-Simbolica MLP (Rete standard non sequenziale)")
    print("  [3] IA Neuro-Simbolica Transformer (Modello sequenziale avanzato)")
    
    scelta = input("\nScegli il tuo avversario (1-3): ").strip()
    
    # 3. Configurazione del motore IA scelto
    if scelta == "1":
        ai_kb = BriscolaLogic(game.seme_briscola)
        tipo_ia = "SIMBOLICA PURA"
    elif scelta == "2":
        if not os.path.exists(model_mlp_path):
            print(f"\n[ERRORE] Modello MLP non trovato in: {model_mlp_path}")
            return
        ai_kb = NeuroLogicEngine(game.seme_briscola, model_mlp_path)
        tipo_ia = "NEURO-SIMBOLICA (MLP)"
    elif scelta == "3":
        if not os.path.exists(model_trans_path):
            print(f"\n[ERRORE] Modello Transformer non trovato in: {model_trans_path}")
            print("Verifica di aver completato l'addestramento sequenziale.")
            return
        # Inizializziamo il motore con Transformer sequenziale
        ai_kb = SeqNeuroLogicEngine(game.seme_briscola, model_trans_path)
        tipo_ia = "NEURO-SIMBOLICA (TRANSFORMER)"
    else:
        print("\nScelta non valida! Uscita dal gioco.")
        return

    # Se l'agente è di tipo sequenziale o necessita di reset della memoria temporale, azzeriamo lo storico
    if hasattr(ai_kb, 'reset_history'):
        ai_kb.reset_history()

    # Inizializzazione KB
    for c in game.opponent_hand:
        ai_kb.add_my_card(c)
    ai_kb.set_briscola_card(game.briscola_card)

    print("\n" + "="*50)
    print(f"       PARTITA UMANO vs IA {tipo_ia}")
    print("="*50)
    print(f"La briscola in tavola è: {game.briscola_card}")
    
    leader = 1 # 1: Umano, 2: IA
    ha_aggiorna_punteggi = hasattr(ai_kb, 'aggiorna_punteggi')

    while len(game.player_hand) > 0:
        print(f"\n>>> NUOVA MANO (Mazzo: {len(game.deck)} | Tu {game.player_points} - IA {game.opponent_points})")
        
        m_p, m_s = None, None

        if leader == 1:
            # --- UMANO DI MANO ---
            print(f"\nTua mano: {game.player_hand}")
            scelta_mano = input("Sei di mano. Scegli (1-3) o 'q': ").lower()
            if scelta_mano == 'q': return
            
            try:
                m_p = game.player_hand.pop(int(scelta_mano)-1)
            except:
                print("Scelta non valida!"); continue
            
            ai_kb.opponent_plays_card(m_p)

            # L'IA RISPONDE
            if ha_aggiorna_punteggi:
                ai_kb.aggiorna_punteggi(game.opponent_points, game.player_points, sono_di_mano=False)
            
            m_s = ai_kb.get_best_move(game.opponent_hand, m_p, len(game.deck), deck_reale=game.deck)
            print(f"IA risponde con: {m_s}")
            game.opponent_hand.remove(m_s)
            ai_kb.ia_plays_card(m_s)

        else:
            # --- IA DI MANO ---
            if ha_aggiorna_punteggi:
                ai_kb.aggiorna_punteggi(game.opponent_points, game.player_points, sono_di_mano=True)
            
            m_p = ai_kb.get_best_move(game.opponent_hand, None, len(game.deck), deck_reale=game.deck)
            print(f"\nIA è di mano e gioca: {m_p}")
            game.opponent_hand.remove(m_p)
            ai_kb.ia_plays_card(m_p)

            print(f"Tua mano: {game.player_hand}")
            scelta_mano = input(f"IA ha giocato {m_p}. Rispondi (1-3) o 'q': ").lower()
            if scelta_mano == 'q': return
            
            try:
                m_s = game.player_hand.pop(int(scelta_mano)-1)
            except:
                print("Scelta non valida!"); game.opponent_hand.append(m_p); continue # Rollback minimale
            
            ai_kb.opponent_plays_card(m_s)

        # Valutazione
        esito = game.evaluate_turn(m_p, m_s)
        punti = game.get_card_points(m_p) + game.get_card_points(m_s)
        
        m_u, m_ia = (m_p, m_s) if leader == 1 else (m_s, m_p)
        ai_kb.analyze_opponent_move(m_u, m_ia, leader, punti)

        if (leader == 1 and esito == 1) or (leader == 2 and esito == 2):
            print(f"** HAI VINTO LA MANO! (+{punti}) **")
            game.player_points += punti
            leader = 1
        else:
            print(f"** L'IA VINCE LA MANO! (+{punti}) **")
            game.opponent_points += punti
            leader = 2

        # Pesca
        if len(game.deck) > 0:
            if len(game.deck) == 2: ai_kb.track_last_card(leader)
            if leader == 1:
                u, a = game.deck.pop(0), game.deck.pop(0)
            else:
                a, u = game.deck.pop(0), game.deck.pop(0)
            game.player_hand.append(u)
            game.opponent_hand.append(a)
            ai_kb.add_my_card(a)
            ai_kb.reset_behavioral_knowledge()

    print(f"\nFINALE: Tu {game.player_points} - IA {game.opponent_points}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gioca a Briscola contro l'IA.")
    parser.add_argument("--model_mlp", type=str, default="models/briscola_mlp_best.pt", 
                        help="Percorso del modello MLP (.pt)")
    parser.add_argument("--model_trans", type=str, default="models/briscola_transformer_v2_best.pt", 
                        help="Percorso del modello Transformer (.pt)")
    
    args = parser.parse_args()
    
    try:
        gioca(model_mlp_path=args.model_mlp, model_trans_path=args.model_trans)
    except KeyboardInterrupt:
        print("\nPartita interrotta."); sys.exit()