"""
test_bots.py — Torneo automatico unificato per la Briscola

Esegui con:
    python test_bots.py --agent [symbolic|mlp|transformer] [--partite N] [--bot NOME] [--seed N] [--verbose]

Agente sotto test (--agent):
    symbolic     -> Agente Simbolico Puro (BriscolaLogic)
    mlp          -> Neuro MLP (NeuroLogicEngine)
    transformer  -> Neuro Transformer (SeqNeuroLogicEngine)

Bot avversari disponibili (--bot):
    random       -> gioca a caso
    greedy       -> massimizza sempre i punti immediati
    conservative -> evita carichi e briscole finche puo
    smart        -> euristica razionale (regole di buon gioco)
    symbolic     -> agente simbolico puro basato su Z3 (BriscolaLogic)
    all          -> affronta tutti i bot abilitati (default)
                    (se l'agente sotto test è neurale, include anche il bot symbolic)
"""

import argparse
import os
import random
import sys
from collections import defaultdict

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

try:
    from src.constants import MAZZO, VALORI, evaluate_winner
    from src.game_engine.game_manager import BriscolaGame
    from src.logic_engine.logic_engine import BriscolaLogic
    from src.neuro.neuro_logic_engine import NeuroLogicEngine
    from src.neuro.seq_neuro_logic_engine import SeqNeuroLogicEngine
except ImportError:
    import importlib.util, os

    def _load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod  = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    base = os.path.dirname(os.path.abspath(__file__))
    _c   = _load("constants",    os.path.join(base, "constants.py"))
    _gm  = _load("game_manager", os.path.join(base, "game_manager.py"))
    _le  = _load("logic_engine", os.path.join(base, "logic_engine.py"))
    _ne  = _load("neuro_logic_engine", os.path.join(base, "neuro_logic_engine.py"))
    _sne = _load("seq_neuro_logic_engine", os.path.join(base, "seq_neuro_logic_engine.py"))

    MAZZO = _c.MAZZO; VALORI = _c.VALORI; evaluate_winner = _c.evaluate_winner
    BriscolaGame         = _gm.BriscolaGame
    BriscolaLogic        = _le.BriscolaLogic
    NeuroLogicEngine     = _ne.NeuroLogicEngine
    SeqNeuroLogicEngine  = _sne.SeqNeuroLogicEngine


# ======================================================================
#  HELPER
# ======================================================================

def _punti(carta): return VALORI[carta.split('_')[0]][0]
def _forza(carta): return VALORI[carta.split('_')[0]][1]
def _seme(carta):  return carta.split('_')[1]


# ======================================================================
#  BOT AVVERSARI
# ======================================================================

class BotBase:
    name = "base"
    def choose_card(self, hand, carta_avversario, seme_briscola, mazzo_residuo):
        raise NotImplementedError


class BotRandom(BotBase):
    name = "random"
    def choose_card(self, hand, carta_avversario, seme_briscola, mazzo_residuo):
        return random.choice(hand)


class BotGreedy(BotBase):
    name = "greedy"
    def choose_card(self, hand, carta_avversario, seme_briscola, mazzo_residuo):
        if carta_avversario:
            vincenti = [c for c in hand
                        if evaluate_winner(carta_avversario, c, seme_briscola) == 2]
            pool = vincenti if vincenti else hand
            return max(pool, key=_punti)
        return max(hand, key=_punti)


class BotConservative(BotBase):
    name = "conservative"
    def choose_card(self, hand, carta_avversario, seme_briscola, mazzo_residuo):
        def peso(c):
            return (1 if _seme(c) == seme_briscola else 0, _punti(c), _forza(c))
        if carta_avversario:
            vincenti = [c for c in hand
                        if evaluate_winner(carta_avversario, c, seme_briscola) == 2]
            return min(vincenti if vincenti else hand, key=peso)
        return min(hand, key=peso)


class BotSmart(BotBase):
    name = "smart"
    def choose_card(self, hand, carta_avversario, seme_briscola, mazzo_residuo):
        fase = mazzo_residuo / 34.0
        briscole = [c for c in hand if _seme(c) == seme_briscola]
        non_bris = [c for c in hand if _seme(c) != seme_briscola]
        lisci    = [c for c in non_bris if _punti(c) == 0]
        carichi  = [c for c in non_bris if _punti(c) > 0]

        if carta_avversario:
            p_avv = _punti(carta_avversario)
            nb_vin = [c for c in non_bris
                      if evaluate_winner(carta_avversario, c, seme_briscola) == 2]
            if nb_vin:
                return min(nb_vin, key=_forza)
            if briscole and p_avv >= 10:
                b_vin = [c for c in briscole
                         if evaluate_winner(carta_avversario, c, seme_briscola) == 2]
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


class BotSymbolic(BotBase):
    name = "symbolic"
    def __init__(self):
        self.kb = None

    def init_kb(self, seme_briscola: str, hand: list, briscola_card: str):
        self.kb = BriscolaLogic(seme_briscola)
        for c in hand:
            self.kb.add_my_card(c)
        self.kb.set_briscola_card(briscola_card)

    def choose_card(self, hand, carta_avversario, seme_briscola, mazzo_residuo, deck_reale=None):
        return self.kb.get_best_move(hand, carta_avversario, mazzo_residuo, deck_reale=deck_reale)


BOTS = {
    "random":       BotRandom,
    "greedy":       BotGreedy,
    "conservative": BotConservative,
    "smart":        BotSmart,
    "symbolic":     BotSymbolic,
}


# ======================================================================
#  MOTORE DI GIOCO AUTOMATICO
# ======================================================================

def gioca_partita(bot: BotBase, verbose: bool = False,
                  engine_factory=None) -> dict:
    game  = BriscolaGame()

    if engine_factory is not None:
        ai_kb = engine_factory(game.seme_briscola)  # Carica l'agente neurale (MLP o Transformer)
    else:
        ai_kb = BriscolaLogic(game.seme_briscola)   # Carica il Simbolico Puro

    for c in game.opponent_hand:
        ai_kb.add_my_card(c)
    ai_kb.set_briscola_card(game.briscola_card)

    if hasattr(bot, "init_kb"):
        bot.init_kb(game.seme_briscola, game.opponent_hand, game.briscola_card)

    leader = random.choice([1, 2])

    if verbose:
        tipo_ia = "Neuro" if engine_factory else "Simbolico"
        print(f"\n{'='*52}")
        print(f"Bot: {bot.name.upper()} | IA: {tipo_ia} | Briscola: {game.briscola_card}")
        print(f"IA:  {game.player_hand}")
        print(f"BOT: {game.opponent_hand}")
        print(f"Leader iniziale: {'IA' if leader == 1 else 'BOT'}")

    ha_aggiorna_punteggi = hasattr(ai_kb, 'aggiorna_punteggi')

    mano_n = 0
    while game.player_hand:
        mano_n += 1
        mazzo_res = len(game.deck)

        if leader == 1:
            if ha_aggiorna_punteggi:
                ai_kb.aggiorna_punteggi(
                    game.player_points, game.opponent_points,
                    sono_di_mano=True
                )
            m_ia = ai_kb.get_best_move(
                game.player_hand, None, mazzo_res, deck_reale=game.deck
            )
            game.player_hand.remove(m_ia)
            ai_kb.ia_plays_card(m_ia)

            if hasattr(bot, "kb") and bot.kb is not None:
                bot.kb.opponent_plays_card(m_ia)

            if isinstance(bot, BotSymbolic):
                m_bot = bot.choose_card(
                    game.opponent_hand, m_ia, game.seme_briscola, mazzo_res, deck_reale=game.deck
                )
            else:
                m_bot = bot.choose_card(
                    game.opponent_hand, m_ia, game.seme_briscola, mazzo_res
                )
            game.opponent_hand.remove(m_bot)

            esito    = evaluate_winner(m_ia, m_bot, game.seme_briscola)
            punti    = game.get_card_points(m_ia) + game.get_card_points(m_bot)
            ia_vince = (esito == 1)

            ai_kb.opponent_plays_card(m_bot)
            ai_kb.analyze_opponent_move(m_bot, m_ia, 2, punti)

            if hasattr(bot, "kb") and bot.kb is not None:
                bot.kb.ia_plays_card(m_bot)
                bot.kb.analyze_opponent_move(m_ia, m_bot, 1, punti)

        else:
            if isinstance(bot, BotSymbolic):
                m_bot = bot.choose_card(
                    game.opponent_hand, None, game.seme_briscola, mazzo_res, deck_reale=game.deck
                )
            else:
                m_bot = bot.choose_card(
                    game.opponent_hand, None, game.seme_briscola, mazzo_res
                )
            game.opponent_hand.remove(m_bot)

            if hasattr(bot, "kb") and bot.kb is not None:
                bot.kb.ia_plays_card(m_bot)

            if ha_aggiorna_punteggi:
                ai_kb.aggiorna_punteggi(
                    game.player_points, game.opponent_points,
                    sono_di_mano=False
                )
            m_ia = ai_kb.get_best_move(
                game.player_hand, m_bot, mazzo_res, deck_reale=game.deck
            )
            game.player_hand.remove(m_ia)
            ai_kb.ia_plays_card(m_ia)

            esito    = evaluate_winner(m_bot, m_ia, game.seme_briscola)
            punti    = game.get_card_points(m_bot) + game.get_card_points(m_ia)
            ia_vince = (esito == 2)

            ai_kb.opponent_plays_card(m_bot)
            ai_kb.analyze_opponent_move(m_bot, m_ia, 1, punti)

            if hasattr(bot, "kb") and bot.kb is not None:
                bot.kb.opponent_plays_card(m_ia)
                bot.kb.analyze_opponent_move(m_ia, m_bot, 2, punti)

        if ia_vince:
            game.player_points += punti
            leader = 1
            tag = f"IA  +{punti}"
        else:
            game.opponent_points += punti
            leader = 2
            tag = f"BOT +{punti}"

        if verbose:
            print(f"  [{mano_n}] IA={m_ia} | BOT={m_bot} -> {tag}")

        # Pesca
        if game.deck:
            if len(game.deck) == 2:
                ai_kb.track_last_card(leader)
                if hasattr(bot, "kb") and bot.kb is not None:
                    bot.kb.track_last_card(3 - leader)

            if leader == 1:
                ai_new = game.deck.pop(0)
                p_new  = game.deck.pop(0)
            else:
                p_new  = game.deck.pop(0)
                ai_new = game.deck.pop(0)

            game.player_hand.append(ai_new)
            game.opponent_hand.append(p_new)
            
            ai_kb.add_my_card(ai_new)
            ai_kb.reset_behavioral_knowledge()

            if hasattr(bot, "kb") and bot.kb is not None:
                bot.kb.add_my_card(p_new)
                bot.kb.reset_behavioral_knowledge()

    ia_wins = game.player_points > game.opponent_points

    if verbose:
        print(f"\n  FINALE: IA {game.player_points} - BOT {game.opponent_points}")
        esito_finale = ('✅ IA vince' if ia_wins
                        else ('🤝 Pareggio' if game.player_points == game.opponent_points
                              else '❌ BOT vince'))
        print(f"  {esito_finale}")

    return {
        "ia_points":  game.player_points,
        "bot_points": game.opponent_points,
        "ia_wins":    ia_wins,
        "draw":       game.player_points == game.opponent_points,
    }


# ======================================================================
#  TORNEO
# ======================================================================

def run_tournament(bot_names: list, n_partite: int, verbose: bool,
                   engine_factory=None, seed: int = None):
    tipo_ia = "Neurosimbolico" if engine_factory else "Simbolico Puro"
    print(f"\n{'='*60}")
    print(f"  TORNEO BRISCOLA — IA {tipo_ia} vs Bot")
    print(f"  Partite per bot: {n_partite}")
    print(f"{'='*60}\n")

    global_results = {}

    for bot_idx, bot_name in enumerate(bot_names):
        bot   = BOTS[bot_name]()
        stats = defaultdict(int)
        ia_tot = bot_tot = 0

        print(f"--- vs {bot_name.upper()} ({n_partite} partite) ---")

        for i in range(n_partite):
            if seed is not None:
                # Seeding incrementale compensato per bot
                # Garantisce mazzi differenti per ogni bot, ma identici tra diverse esecuzioni dell'agente
                random.seed(seed + (bot_idx * n_partite) + i)

            if verbose:
                print(f"\n[Partita {i+1}]")
            try:
                res = gioca_partita(bot, verbose=verbose,
                                    engine_factory=engine_factory)
                if res["ia_wins"]:
                    stats["ia_wins"] += 1
                elif res["draw"]:
                    stats["draws"] += 1
                else:
                    stats["bot_wins"] += 1
                ia_tot  += res["ia_points"]
                bot_tot += res["bot_points"]
            except Exception as e:
                stats["errors"] += 1
                if verbose:
                    print(f"  [ERRORE partita {i+1}]: {e}")

        valide   = n_partite - stats["errors"]
        win_rate = stats["ia_wins"] / valide * 100 if valide else 0
        avg_ia   = ia_tot  / valide if valide else 0
        avg_bot  = bot_tot / valide if valide else 0

        print(f"  IA vince:   {stats['ia_wins']:>4} / {valide}  ({win_rate:.1f}%)")
        print(f"  BOT vince:  {stats['bot_wins']:>4} / {valide}  ({100-win_rate:.1f}%)")
        print(f"  Pareggi:    {stats['draws']:>4}")
        if stats["errors"]:
            print(f"  Errori:     {stats['errors']:>4}")
        print(f"  Media punti IA:  {avg_ia:.1f}")
        print(f"  Media punti BOT: {avg_bot:.1f}")
        print()

        global_results[bot_name] = {
            "win_rate": win_rate,
            "avg_ia":   avg_ia,
            "avg_bot":  avg_bot,
        }

    print(f"{'='*60}")
    print("  RIEPILOGO FINALE")
    print(f"{'='*60}")
    print(f"  {'Bot':<14} {'Win%':>6}  {'Pt IA':>7}  {'Pt BOT':>7}")
    print(f"  {'-'*42}")
    for bn, r in global_results.items():
        print(f"  {bn:<14} {r['win_rate']:>5.1f}%  {r['avg_ia']:>7.1f}  {r['avg_bot']:>7.1f}")

    overall = sum(r["win_rate"] for r in global_results.values()) / len(global_results)
    print(f"\n  Win rate media complessiva: {overall:.1f}%\n")


# ======================================================================
#  ENTRY POINT
# ======================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Torneo Briscola: IA simbolica, neuro MLP o neuro Transformer vs bot."
    )
    parser.add_argument("--agent", type=str, default="transformer",
                        choices=["symbolic", "mlp", "transformer"],
                        help="Agente da testare (default: transformer)")
    parser.add_argument("--partite", type=int, default=200,
                        help="Partite per bot (default: 200)")
    parser.add_argument("--bot", type=str, default="all",
                        choices=list(BOTS.keys()) + ["all"],
                        help="Bot da affrontare (default: all)")
    parser.add_argument("--verbose", action="store_true",
                        help="Mostra dettaglio ogni mano")
    parser.add_argument("--seed", type=int, default=None,
                        help="Seed per riproducibilita")
    parser.add_argument("--model", type=str, default=None,
                        help="Percorso modello .pt personalizzato (se non specificato, usa il default relativo all'agente)")
    args = parser.parse_args()

    # Se un seed globale viene impostato a livello di parser, lo registriamo
    if args.seed is not None:
        random.seed(args.seed)
        print(f"Seed di partenza impostato: {args.seed}")

    # Determina l'agente ed imposta i parametri appropriati
    if args.agent == "symbolic":
        engine_factory = None
        print("Modalità: Agente Simbolico Puro (BriscolaLogic)")
    else:
        import os
        # Determina il percorso del modello di default in base all'agente scelto
        if args.agent == "mlp":
            model_path = args.model if args.model else os.path.join(BASE_DIR, "models", "briscola_mlp_best.pt")
            if not os.path.exists(model_path):
                print(f"[ERRORE] Modello MLP non trovato in: {model_path}")
                sys.exit(1)
            engine_factory = lambda sb: NeuroLogicEngine(sb, model_path)
            print(f"Modalità: Neuro MLP | Modello: {model_path}")
        else:  # transformer
            model_path = args.model if args.model else os.path.join(BASE_DIR, "models", "briscola_transformer_v2_best.pt")
            if not os.path.exists(model_path):
                print(f"[ERRORE] Modello Transformer non trovato in: {model_path}")
                sys.exit(1)
            engine_factory = lambda sb: SeqNeuroLogicEngine(sb, model_path)
            print(f"Modalità: Neuro Transformer (Seq) | Modello: {model_path}")

    # Costruisce la lista dei bot in base alla scelta dell'agente sotto test
    if args.bot == "all":
        # Se testiamo l'agente simbolico, escludiamo lo scontro contro se stesso per evitare ridondanze
        if args.agent == "symbolic":
            bot_names = ["random", "greedy", "conservative", "smart"]
        else:
            bot_names = ["random", "greedy", "conservative", "smart", "symbolic"]
    else:
        bot_names = [args.bot]

    try:
        # Passiamo il seed per il controllo deterministico dei mazzi
        run_tournament(bot_names, args.partite, args.verbose, engine_factory, args.seed)
    except KeyboardInterrupt:
        print("\nTorneo interrotto.")
        sys.exit(0)


if __name__ == "__main__":
    main()