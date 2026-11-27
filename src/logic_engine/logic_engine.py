# logic_engine.py

import math
from itertools import combinations        # enumerazione combinazioni per endgame
from z3 import *                          # SMT solver per ragionamento epistemico
from src.constants import MAZZO, VALORI, evaluate_winner  # dati di gioco


# ---------------------------------------------------------------------------
#  COSTANTI DI CONFIGURAZIONE
# ---------------------------------------------------------------------------

N_MONDI         = 15   # mondi campionati per la valutazione euristica (metà partita)
N_MONDI_MINIMAX = 5    # mondi usati nel Minimax campionato
MINIMAX_DEPTH   = 2    # profondità Minimax in turni futuri (metà partita)

# Soglia per l'attivazione del gioco perfetto a fine partita.
SOGLIA_ENDGAME  = 6  # carte libere ≤ 12 → attiva il gioco perfetto

# Peso della penalità per informazione rivelata (livello L3)
PESO_INFO_PENALTY = 0.4


# ---------------------------------------------------------------------------
#  HELPER GLOBALI (funzioni pure, non dipendono dallo stato)
# ---------------------------------------------------------------------------

def _punti(carta: str) -> int:
    """Restituisce i punti-conteggio di una carta (es. Asso=11, Tre=10, lisci=0)."""
    return VALORI[carta.split('_')[0]][0]   # split su '_' separa valore e seme

def _forza(carta: str) -> int:
    """Restituisce la forza di presa di una carta (Asso=12, Due=3, ecc.)."""
    return VALORI[carta.split('_')[0]][1]   # indice 1 = forza nella tupla VALORI

def _seme(carta: str) -> str:
    """Restituisce il seme di una carta (es. 'Danari', 'Spade')."""
    return carta.split('_')[1]              # il seme è dopo il carattere '_'

def _risposta_razionale(carta_apertura: str, mano: list, seme_briscola: str) -> str:
    """
    Simula la risposta ottimale di un giocatore razionale a una carta di apertura.
    """
    # Filtra le carte della mano che batterebbero la carta di apertura
    vincenti = [c for c in mano if evaluate_winner(carta_apertura, c, seme_briscola) == 2]

    if vincenti:
        # Vince: usa la più debole (minimizza la forza = preserva le migliori)
        return min(vincenti, key=_forza)

    # Non può vincere: scarta la meno preziosa (prima i punti, poi la forza como tie-break)
    return min(mano, key=lambda c: (_punti(c), _forza(c)))


# ---------------------------------------------------------------------------
#  GERARCHIA DINAMICA DELLE BRISCOLE (Livello L4)
# ---------------------------------------------------------------------------

def _briscole_uscite(fatti_certi: set, seme_briscola: str) -> set:
    return {c for c in fatti_certi if _seme(c) == seme_briscola}


def _gerarchia_briscole_residua(fatti_certi: set, seme_briscola: str) -> list:
    tutte_briscole = [c for c in MAZZO if _seme(c) == seme_briscola]
    uscite = _briscole_uscite(fatti_certi, seme_briscola)
    vive = [c for c in tutte_briscole if c not in uscite]
    return sorted(vive, key=_forza)                     # ordine: più debole → più forte


def forza_effettiva_briscola(carta: str, fatti_certi: set, seme_briscola: str) -> int:
    if _seme(carta) != seme_briscola:
        return -1                                        # non è una briscola

    gerarchia = _gerarchia_briscole_residua(fatti_certi, seme_briscola)

    if carta not in gerarchia:
        return -1                                        # già uscita di gioco

    return gerarchia.index(carta)                        # posizione nella gerarchia residua


def is_briscola_dominante(carta: str, fatti_certi: set, seme_briscola: str) -> bool:
    if _seme(carta) != seme_briscola:
        return False                                     # non è una briscola

    gerarchia = _gerarchia_briscole_residua(fatti_certi, seme_briscola)

    if not gerarchia:
        return False                                     # nessuna briscola viva (anomalia)

    return gerarchia[-1] == carta


def valore_strategico_briscola(carta: str, fatti_certi: set,
                                seme_briscola: str) -> float:
    if _seme(carta) != seme_briscola:
        return 0.0                                       # non è una briscola: score zero

    gerarchia = _gerarchia_briscole_residua(fatti_certi, seme_briscola)
    n_vive = len(gerarchia)                              # quante briscole sono ancora in gioco

    if n_vive == 0 or carta not in gerarchia:
        return 0.0                                       # anomalia o carta già uscita

    rango = gerarchia.index(carta)                       # posizione: 0=più debole, N-1=più forte

    if n_vive == 1:
        return 1.0

    score_base = rango / (n_vive - 1)                    # 0.0=più debole, 1.0=più forte

    if rango == n_vive - 1:                              # è la dominante
        score_base = min(1.0, score_base + 0.2)          # bonus 0.2 per la dominante

    return score_base


# ---------------------------------------------------------------------------
#  MODELLO KB AVVERSARIO (Livello L3)
# ---------------------------------------------------------------------------

class KBAvversario:
    def __init__(self, mano_ia_iniziale: list, briscola: str, seme_briscola: str):
        self.seme_briscola = seme_briscola          # seme briscola (noto a tutti)
        self.briscola_visibile = briscola            # carta briscola (nota a tutti)
        self.ia_non_ha: set = {briscola}             # briscola: nessuno ce l'ha in mano
        self._mondi_cache: list = []                 # cache per evitare ricalcoli
        self._cache_valida: bool = False             # flag per invalidare la cache

    def ia_gioca_carta(self, carta: str):
        self.ia_non_ha.add(carta)       # carta giocata: l'IA non ce l'ha più
        self._cache_valida = False      # i mondi cambiano: invalida la cache

    def avversario_pesca(self, n_carte_mazzo: int):
        self._cache_valida = False      # la mano IA è cambiata: invalida la cache

    def calcola_entropia_nostra_mano(self, mano_ia_attuale: list) -> float:
        carte_possibili_per_avv = [
            c for c in MAZZO
            if c not in self.ia_non_ha       # non le ha viste giocare da noi
            and c not in mano_ia_attuale     # non sa che le abbiamo (non le ha viste)
        ]
        n = len(carte_possibili_per_avv)

        if n < 3:
            return 0.0                       # avversario sa quasi tutto: entropia minima

        from math import comb
        n_mondi_avv = comb(n, 3)
        MAX_MONDI = comb(33, 3)              # approssimazione del massimo realistico

        return min(1.0, (n_mondi_avv / MAX_MONDI) ** 0.5)

    def informazione_rivelata_da(self, carta: str, mano_ia: list) -> float:
        p = _punti(carta)                    # punti della carta candidata
        f = _forza(carta)                    # forza della carta candidata
        s = _seme(carta)                     # seme della carta candidata
        is_bris = (s == self.seme_briscola)  # è una briscola?

        info = 0.0                           # informazione rivelata (accumulatore)

        # Giocare un carico rivela che la nostra mano è "pesante"
        if p >= 10:
            info += 0.4                      # Asso o Tre: informazione alta

        elif p >= 3:
            info += 0.15                     # Re, Cavallo, Fante: informazione media

        # Giocare una briscola rivela quante ne abbiamo (info critica)
        if is_bris:
            info += 0.35                     # briscola: l'avversario aggiorna il conteggio

        carte_stesso_seme_in_mano = [
            c for c in mano_ia if _seme(c) == s and c != carta
        ]
        if not carte_stesso_seme_in_mano:
            info += 0.2                      # solitudine di seme: informazione aggiuntiva

        return min(1.0, info)                # cap a 1.0


# ---------------------------------------------------------------------------
#  CLASSE PRINCIPALE
# ---------------------------------------------------------------------------

class BriscolaLogic:
    def __init__(self, seme_briscola: str):
        self.seme_briscola = seme_briscola          # seme della briscola per tutta la partita
        self.briscola_in_tavola = None              # carta briscola visibile sul fondo
        self.fatti_certi: set = set()
        self.opp_loaded_weight: float = 0.0
        self.punti_lasciati_di_fila: int = 0
        self._kb_avv: KBAvversario = None           # modello di cosa sa l'avversario di noi
        self._mano_ia_snapshot: list = []           # snapshot della mano IA corrente per L3
        self._n_briscole_vive: int = 10             # all'inizio tutte e 10 le briscole sono vive

        # Costruisce il solver Z3 dalla configurazione iniziale
        self._rebuild_solver()

    # ------------------------------------------------------------------ #
    #  GESTIONE SOLVER Z3 (L1)                                             #
    # ------------------------------------------------------------------ #

    def _rebuild_solver(self, hand_size=3):
        self.solver = Solver()                      # crea un solver SAT/SMT fresco
        self.opp_has = {c: Bool(f"h_{c}") for c in MAZZO}
        self.solver.add(PbEq([(self.opp_has[c], 1) for c in MAZZO], hand_size))

        # L1: per ogni fatto certo, forza la variabile corrispondente a False
        for carta in self.fatti_certi:
            self.solver.add(self.opp_has[carta] == False)

    def _add_fact(self, carta: str):
        if carta not in self.fatti_certi:               # evita duplicati
            self.fatti_certi.add(carta)                 # aggiunge al set L1
            self.solver.add(self.opp_has[carta] == False)  # vincola Z3

            if _seme(carta) == self.seme_briscola:
                gerarchia = _gerarchia_briscole_residua(self.fatti_certi, self.seme_briscola)
                self._n_briscole_vive = len(gerarchia)  # aggiorna il contatore

    # ------------------------------------------------------------------ #
    #  API PUBBLICA: aggiornamento della conoscenza                        #
    # ------------------------------------------------------------------ #

    def add_my_card(self, carta: str):
        self._add_fact(carta)                           # L1
        self._mano_ia_snapshot.append(carta)            # aggiorna snapshot mano IA per L3

    def set_briscola_card(self, carta: str):
        self.briscola_in_tavola = carta                 # salva riferimento alla briscola
        self._add_fact(carta)                           # L1: nessuno l'ha in mano

        self._kb_avv = KBAvversario(
            mano_ia_iniziale=list(self._mano_ia_snapshot),  # copia della mano iniziale IA
            briscola=carta,                             # carta briscola
            seme_briscola=self.seme_briscola            # seme briscola
        )

    def opponent_plays_card(self, carta: str):
        self._add_fact(carta)                           # L1: carta fuori gioco

    def ia_plays_card(self, carta: str):
        self._add_fact(carta)                           # L1: carta fuori gioco

        if self._kb_avv is not None:
            self._kb_avv.ia_gioca_carta(carta)          # l'avversario sa che abbiamo giocato 'carta'

        if carta in self._mano_ia_snapshot:
            self._mano_ia_snapshot.remove(carta)        # aggiorna lo snapshot

    def track_last_card(self, leader: int):
        if self.briscola_in_tavola is None:
            return                                      # nessuna briscola da tracciare

        if leader == 1:
            try:
                self.solver.add(self.opp_has[self.briscola_in_tavola] == True)
            except Exception:
                pass                                    # ignora se il solver è in stato inconsistente
        else:
            self._add_fact(self.briscola_in_tavola)

    def reset_behavioral_knowledge(self):
        self.opp_loaded_weight *= 0.4                   # decadimento esponenziale del sospetto
        self.punti_lasciati_di_fila = max(0, self.punti_lasciati_di_fila - 1)  # decadimento lineare
        self._rebuild_solver()                          # ricostruisce solver con default (3 carte)

        if self._kb_avv is not None:
            self._kb_avv.avversario_pesca(n_carte_mazzo=0)  # invalida la cache L3

    # ------------------------------------------------------------------ #
    #  ANALISI COMPORTAMENTALE (L2)                                        #
    # ------------------------------------------------------------------ #

    def analyze_opponent_move(self, m_u: str, m_ia: str,
                               leader: int, punti_tavolo: int):
        punti_u  = _punti(m_u)                          # punti della carta avversario
        punti_ia = _punti(m_ia)                         # punti della carta IA

        if leader == 1 and punti_u >= 10 and _seme(m_u) != self.seme_briscola:
            self.opp_loaded_weight = min(1.0, self.opp_loaded_weight + 0.5)

        if leader == 2 and punti_ia >= 10:
            if evaluate_winner(m_ia, m_u, self.seme_briscola) == 1:
                self.punti_lasciati_di_fila += 1        # incrementa contatore trend
            else:
                self.punti_lasciati_di_fila = 0         # reset: ha risposto correttamente

        if self.punti_lasciati_di_fila >= 3:
            briscole_vive = [c for c in MAZZO
                             if _seme(c) == self.seme_briscola
                             and c not in self.fatti_certi]
            if briscole_vive:
                self.solver.add(
                    PbLe([(self.opp_has[c], 1) for c in briscole_vive], 1)
                )

    # ------------------------------------------------------------------ #
    #  CAMPIONAMENTO MONDI (Z3)                                            #
    # ------------------------------------------------------------------ #

    def _campiona_mondi(self, hand_size: int, n_max: int = N_MONDI) -> list:
        mondi = []
        self.solver.push()                              # salva lo stato del solver

        while self.solver.check() == sat and len(mondi) < n_max:
            model = self.solver.model()                 # ottieni un modello soddisfacente
            mano = [c for c in MAZZO if is_true(model[self.opp_has[c]])]

            if len(mano) == hand_size:                  # verifica sanità: taglia corretta
                mondi.append(mano)                      # aggiungi il mondo al campione
                self.solver.add(
                    Not(And([self.opp_has[c] == True for c in mano]))
                )

        self.solver.pop()                               # ripristina lo stato pre-campionamento
        return mondi

    # ------------------------------------------------------------------ #
    #  MINIMAX CON ALPHA-BETA (L1 + pianificazione)                        #
    # ------------------------------------------------------------------ #

    def _minimax(self, ai_hand, opp_hand, deck_sim, leader,
                 depth, alpha, beta, is_maximizing, carta_aperta=None):
        if depth == 0 or not ai_hand:
            return 0.0

        if carta_aperta is None:
            if is_maximizing:
                best = alpha                             # inizializza con la soglia alpha
                for carta in ai_hand:
                    ai_senza = [c for c in ai_hand if c != carta]  # rimuove la carta scelta
                    val = self._minimax(ai_senza, opp_hand, deck_sim,
                                        leader, depth, alpha, beta,
                                        False, carta_aperta=carta)
                    if val > best:
                        best = val                       # aggiorna il migliore trovato
                    alpha = max(alpha, best)             # aggiorna soglia alpha
                    if beta <= alpha:
                        break                            # potatura beta
                return best

            else:
                best = beta                              # inizializza con la soglia beta
                for carta in opp_hand:
                    opp_senza = [c for c in opp_hand if c != carta]  # rimuove la carta scelta
                    val = self._minimax(ai_hand, opp_senza, deck_sim,
                                        leader, depth, alpha, beta,
                                        True, carta_aperta=carta)
                    if val < best:
                        best = val                       # aggiorna il peggiore (per l'IA)
                    beta = min(beta, best)               # aggiorna soglia beta
                    if beta <= alpha:
                        break                            # potatura alpha
                return best

        else:
            p_apertura = _punti(carta_aperta)

            if is_maximizing:
                best = alpha
                for carta in ai_hand:
                    ai_senza = [c for c in ai_hand if c != carta]   # rimuove la carta risposta
                    esito    = evaluate_winner(carta_aperta, carta, self.seme_briscola)
                    p_mano   = p_apertura + _punti(carta)           # punti totali in palio
                    ia_vince = (esito == 2)                          # il secondo (IA) vince
                    guadagno = p_mano if ia_vince else -p_mano       # +/- per l'IA

                    nd = list(deck_sim)                              # copia del mazzo simulato
                    na = list(ai_senza)                              # copia mano IA
                    no = list(opp_hand)                              # copia mano avversario
                    if nd:
                        if ia_vince:
                            na.append(nd.pop(0))                     # IA pesca prima
                            if nd: no.append(nd.pop(0))              # avversario pesca dopo
                        else:
                            no.append(nd.pop(0))                     # avversario pesca prima
                            if nd: na.append(nd.pop(0))              # IA pesca dopo

                    fut = self._minimax(na, no, nd,
                                        1 if ia_vince else 2,        # il vincitore apre
                                        depth - 1,                   # un turno in meno
                                        alpha, beta,
                                        ia_vince,                    # massimizza se IA ha vinto (apre)
                                        None)                        # inizio turno nuovo
                    val = guadagno + fut                             # guadagno immediato + futuro
                    if val > best:
                        best = val
                    alpha = max(alpha, best)
                    if beta <= alpha:
                        break                                         # potatura beta
                return best

            else:
                best = beta
                for carta in opp_hand:
                    opp_senza = [c for c in opp_hand if c != carta]  # carta risposta dell'avversario
                    esito     = evaluate_winner(carta_aperta, carta, self.seme_briscola)
                    p_mano    = p_apertura + _punti(carta)           # punti totali in palio
                    ia_vince  = (esito == 1)                          # il primo (IA) vince
                    guadagno  = p_mano if ia_vince else -p_mano       # +/- per l'IA

                    nd = list(deck_sim)
                    na = list(ai_hand)
                    no = list(opp_senza)
                    if nd:
                        if ia_vince:
                            na.append(nd.pop(0))                     # IA vince: pesca prima
                            if nd: no.append(nd.pop(0))
                        else:
                            no.append(nd.pop(0))                     # avversario vince: pesca prima
                            if nd: na.append(nd.pop(0))

                    fut = self._minimax(na, no, nd,
                                        1 if ia_vince else 2,
                                        depth - 1,
                                        alpha, beta,
                                        ia_vince,
                                        None)
                    val = guadagno + fut
                    if val < best:
                        best = val
                    beta = min(beta, best)
                    if beta <= alpha:
                        break                                         # potatura alpha
                return best

    def _valuta_con_minimax(self, mia_carta, ai_senza, mossa_u,
                             mondi, deck_sim, leader):
        if not mondi:
            return 0.0                                  # nessun mondo: fallback neutrone

        totale = 0.0
        campione = mondi[:N_MONDI_MINIMAX]              # usa solo i primi N_MONDI_MINIMAX

        for mano_opp in campione:
            if mossa_u:
                esito    = evaluate_winner(mossa_u, mia_carta, self.seme_briscola)
                p_mano   = _punti(mossa_u) + _punti(mia_carta)  # punti totali in palio
                ia_vince = (esito == 2)                          # IA è il secondo giocatore
                guadagno = p_mano if ia_vince else -p_mano       # guadagno immediato

                opp_rest = [c for c in mano_opp if c != mossa_u]

                nd = list(deck_sim)
                na = list(ai_senza)
                no = list(opp_rest)
                if nd:
                    if ia_vince:
                        na.append(nd.pop(0))             # IA vince: pesca prima
                        if nd: no.append(nd.pop(0))
                    else:
                        no.append(nd.pop(0))             # avversario vince: pesca prima
                        if nd: na.append(nd.pop(0))

                fut = self._minimax(na, no, nd,
                                    1 if ia_vince else 2,
                                    MINIMAX_DEPTH - 1,
                                    float('-inf'), float('inf'),
                                    ia_vince, None)
                totale += guadagno + fut

            else:
                val = self._minimax(
                    ai_senza, mano_opp, list(deck_sim),
                    leader, MINIMAX_DEPTH,
                    float('-inf'), float('inf'),
                    False,                               # avversario risponde: minimizza
                    carta_aperta=mia_carta               # la nostra apertura è già fissata
                )
                totale += val

        return totale / len(campione)                   # media sui mondi campionati

    # ------------------------------------------------------------------ #
    #  ENDGAME ESATTO: ENUMERAZIONE + MINIMAX COMPLETO                     #
    # ------------------------------------------------------------------ #

    def _carte_libere(self) -> list:
        return [c for c in MAZZO if c not in self.fatti_certi]  # carta libera = non in fatti_certi

    def _enumerazione_esatta(self, mano_ia: list) -> list:
        carte_lib = self._carte_libere()                # carte ancora ignote per l'IA
        hand_size = len(mano_ia)                        # dimensione dinamica attuale

        if len(carte_lib) < hand_size:
            return []

        mondi_validi = []

        for combo in combinations(carte_lib, hand_size):
            mano_candidata = list(combo)

            self.solver.push()                          # salva stato solver
            for carta in mano_candidata:
                self.solver.add(self.opp_has[carta] == True)  # impone questa mano
            if self.solver.check() == sat:              # è compatibile con i vincoli?
                mondi_validi.append(mano_candidata)     # sì: mondo valido
            self.solver.pop()                           # ripristina stato solver

        return mondi_validi                             # tutti i mondi possibili

    def _minimax_esatto(self, ai_hand, opp_hand, deck_sim,
                         leader, is_maximizing, carta_aperta=None):
        if not ai_hand and not opp_hand:
            return 0.0

        if not ai_hand or not opp_hand:
            return 0.0

        if carta_aperta is None:
            if is_maximizing:
                best = float('-inf')
                for carta in ai_hand:
                    ai_senza = [c for c in ai_hand if c != carta]
                    val = self._minimax_esatto(
                        ai_senza, opp_hand, deck_sim,
                        leader, False, carta_aperta=carta   # avversario risponde
                    )
                    if val > best:
                        best = val
                return best
            else:
                best = float('inf')
                for carta in opp_hand:
                    opp_senza = [c for c in opp_hand if c != carta]
                    val = self._minimax_esatto(
                        ai_hand, opp_senza, deck_sim,
                        leader, True, carta_aperta=carta    # IA risponde
                    )
                    if val < best:
                        best = val
                return best

        else:
            p_apertura = _punti(carta_aperta)

            if is_maximizing:
                best = float('-inf')
                for carta in ai_hand:
                    ai_senza  = [c for c in ai_hand if c != carta]
                    esito     = evaluate_winner(carta_aperta, carta, self.seme_briscola)
                    p_mano    = p_apertura + _punti(carta)
                    ia_vince  = (esito == 2)                # IA è il secondo
                    guadagno  = p_mano if ia_vince else -p_mano

                    nd = list(deck_sim)
                    na = list(ai_senza)
                    no = list(opp_hand)
                    if nd:
                        if ia_vince:
                            na.append(nd.pop(0))
                            if nd: no.append(nd.pop(0))
                        else:
                            no.append(nd.pop(0))
                            if nd: na.append(nd.pop(0))

                    fut = self._minimax_esatto(
                        na, no, nd,
                        1 if ia_vince else 2,
                        ia_vince,                           # IA vince → IA apre → massimizza
                        None
                    )
                    val = guadagno + fut
                    if val > best:
                        best = val
                return best

            else:
                best = float('inf')
                for carta in opp_hand:
                    opp_senza = [c for c in opp_hand if c != carta]
                    esito     = evaluate_winner(carta_aperta, carta, self.seme_briscola)
                    p_mano    = p_apertura + _punti(carta)
                    ia_vince  = (esito == 1)                # IA è il primo
                    guadagno  = p_mano if ia_vince else -p_mano

                    nd = list(deck_sim)
                    na = list(ai_hand)
                    no = list(opp_senza)
                    if nd:
                        if ia_vince:
                            na.append(nd.pop(0))
                            if nd: no.append(nd.pop(0))
                        else:
                            no.append(nd.pop(0))
                            if nd: na.append(nd.pop(0))

                    fut = self._minimax_esatto(
                        na, no, nd,
                        1 if ia_vince else 2,
                        ia_vince,
                        None
                    )
                    val = guadagno + fut
                    if val < best:
                        best = val
                return best

    def _get_best_move_endgame(self, ai_hand, mossa_u, deck_reale) -> str:
        mondi_esatti = self._enumerazione_esatta(ai_hand)  # tutti i mondi possibili

        if not mondi_esatti:
            carte_lib = self._carte_libere()
            if len(carte_lib) == len(ai_hand):
                mondi_esatti = [carte_lib]
            else:
                return None                             # segnala al chiamante di usare il percorso normale

        deck_sim = list(deck_reale) if deck_reale else []
        leader   = 2 if mossa_u else 1

        best_val  = float('-inf')
        best_card = ai_hand[0]

        for mia_carta in ai_hand:
            ai_senza = [c for c in ai_hand if c != mia_carta]
            totale   = 0.0

            for mano_opp in mondi_esatti:
                if mossa_u:
                    esito    = evaluate_winner(mossa_u, mia_carta, self.seme_briscola)
                    p_mano   = _punti(mossa_u) + _punti(mia_carta)
                    ia_vince = (esito == 2)
                    guadagno = p_mano if ia_vince else -p_mano

                    opp_rest = [c for c in mano_opp if c != mossa_u]
                    nd = list(deck_sim)
                    na = list(ai_senza)
                    no = list(opp_rest)
                    if nd:
                        if ia_vince:
                            na.append(nd.pop(0))
                            if nd: no.append(nd.pop(0))
                        else:
                            no.append(nd.pop(0))
                            if nd: na.append(nd.pop(0))

                    fut = self._minimax_esatto(
                        na, no, nd,
                        1 if ia_vince else 2,
                        ia_vince, None
                    )
                    totale += guadagno + fut

                else:
                    val = self._minimax_esatto(
                        ai_senza, mano_opp, list(deck_sim),
                        leader, False,                      # avversario risponde
                        carta_aperta=mia_carta
                    )
                    totale += val

            val_atteso = totale / len(mondi_esatti)         # media su tutti i mondi
            if val_atteso > best_val:
                best_val  = val_atteso
                best_card = mia_carta

        return best_card

    # ------------------------------------------------------------------ #
    #  DECISIONE PRINCIPALE (tre modalità)                                 #
    # ------------------------------------------------------------------ #

    def get_best_move(self, ai_hand, mossa_u=None,
                      mazzo_residuo=34, deck_reale=None):
        self._rebuild_solver(hand_size=len(ai_hand))

        n_libere = len(self._carte_libere())              # carte ancora ignote

        if n_libere <= SOGLIA_ENDGAME:
            mossa_esatta = self._get_best_move_endgame(ai_hand, mossa_u, deck_reale)
            if mossa_esatta is not None:
                return mossa_esatta                       # gioco perfetto

        mondi = self._campiona_mondi(hand_size=len(ai_hand), n_max=N_MONDI)
        if not mondi:
            return ai_hand[0]                             # fallback

        fase_gioco = mazzo_residuo / 34.0
        deck_sim   = list(deck_reale) if deck_reale else []
        leader     = 2 if mossa_u else 1

        best_utility = float('-inf')
        best_card    = ai_hand[0]

        for mia_carta in ai_hand:
            # Proprietà della carta candidata
            s_m      = _seme(mia_carta)                 # seme
            punti_m  = _punti(mia_carta)                # punti-conteggio
            forza_m  = _forza(mia_carta)                # forza di presa statica
            is_bris  = (s_m == self.seme_briscola)      # è una briscola?
            ai_senza = [c for c in ai_hand if c != mia_carta]  # mano senza questa carta

            val_strategico_bris = 0.0                   # valore strategico L4 (0 se non è briscola)
            is_dominante        = False                 # è la briscola imbattibile?
            rango_effettivo     = -1                    # posizione nella gerarchia residua

            if is_bris:
                val_strategico_bris = valore_strategico_briscola(
                    mia_carta, self.fatti_certi, self.seme_briscola
                )
                is_dominante    = is_briscola_dominante(
                    mia_carta, self.fatti_certi, self.seme_briscola
                )
                rango_effettivo = forza_effettiva_briscola(
                    mia_carta, self.fatti_certi, self.seme_briscola
                )

            val_mm = self._valuta_con_minimax(
                mia_carta, ai_senza, mossa_u, mondi, deck_sim, leader
            )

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
            avg_eur = punti_netti / len(mondi)          # media euristica

            peso_mm = 0.3 + 0.7 * (1.0 - fase_gioco)
            utility = peso_mm * val_mm + (1.0 - peso_mm) * avg_eur

            if self._kb_avv is not None:
                info_rivelata = self._kb_avv.informazione_rivelata_da(
                    mia_carta, ai_hand
                )
                utility -= PESO_INFO_PENALTY * info_rivelata * fase_gioco

            # ── Bonus comportamentali (L2) ───────────────────────────────
            if mossa_u and is_bris and self.opp_loaded_weight > 0.1:
                if _punti(mossa_u) >= 10:               # avversario ha messo un carico
                    utility += 15.0 * self.opp_loaded_weight

            if self.punti_lasciati_di_fila >= 2 and not mossa_u and punti_m >= 10:
                utility += 8.0 * min(self.punti_lasciati_di_fila / 3.0, 1.0)

            # ── [L4] Bonus/penalità gerarchia dinamica briscole ──────────
            if is_bris:
                if is_dominante and mossa_u:
                    p_avv = _punti(mossa_u)              # punti messi dall'avversario
                    if p_avv >= 3:                       # vale la pena prenderli (anche Re, Cavallo)
                        utility += 20.0 * (p_avv / 11.0)  # normalizzato su max=11 (Asso)

                elif val_strategico_bris > 0.6 and not is_dominante:
                    if mossa_u and _punti(mossa_u) < 4:  # avversario ha messo poco (liscio)
                        utility -= 12.0 * val_strategico_bris * fase_gioco

                elif val_strategico_bris < 0.35 and not mossa_u:
                    utility += 8.0 * (1.0 - val_strategico_bris) * (1.0 - fase_gioco)

                if self._n_briscole_vive <= 3 and not is_dominante:
                    if not mossa_u:
                        utility -= 15.0 * (1.0 - val_strategico_bris)

            # ── Penalità standard ────────────────────────────────────────
            if not mossa_u:
                if punti_m > 0:
                    utility -= (punti_m * 5.0) * fase_gioco    # penalizza carichi in apertura
                if is_bris:
                    penalty_bris = 50.0 * fase_gioco * (1.0 + val_strategico_bris)
                    utility -= penalty_bris                     # penalizza briscole in apertura
                utility -= forza_m * 1.5                       # preferisce carte deboli in apertura
            else:
                if avg_eur < 0:
                    utility -= punti_m * 3.0                   # penalizza mettere punti se stiamo perdendo
                if is_bris:
                    p_u = _punti(mossa_u)                      # punti della carta avversario
                    penalty_base = 25.0 + punti_m              # penalità base (invariata)
                    if is_dominante:
                        penalty_base *= 0.2                    # dominante: penalità quasi azzerata
                    elif val_strategico_bris > 0.6:
                        penalty_base *= 0.6                    # briscola forte: penalità ridotta
                    penalty = penalty_base * fase_gioco
                    if p_u >= 10:
                        penalty *= 0.1                         # quasi azzerata: vale briscolare su carico
                    elif p_u >= 4:
                        penalty *= 0.4                         # ridotta: potrebbe valere la pena
                    utility -= penalty
                utility -= forza_m * 0.5                       # lieve preferenza per carte più deboli

            # ── Aggiornamento migliore carta ─────────────────────────────
            if utility > best_utility:
                best_utility = utility                          # nuova utility migliore
                best_card    = mia_carta                       # nuova carta migliore

        return best_card                                        