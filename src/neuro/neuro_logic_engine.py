"""
neuro_logic_engine.py — Motore neurosimbolico per la Briscola
=============================================================

STRUTTURA DEL MOTORE
--------------------
Estende l'agente simbolico BriscolaLogic introducendo la stima statistica 
della mano dell'avversario operata dalla BriscolaMLP (rete neurale).

INTEGRAZIONE: BEAM SEARCH VINCOLATO
-----------------------------------
Invece di generare mondi uniformi con Z3 e poi pesarli (molte chiamate Z3 
sprecate su combinazioni improbabili), questo approccio genera DIRETTAMENTE 
i mondi più probabili e logicamente possibili:

  1. La rete calcola P(carta_i | stato) per ogni carta del mazzo
  2. Le carte vengono ordinate per probabilità decrescente
  3. Si costruiscono combinazioni di hand_size carte partendo dalle più probabili
     (beam search sull'albero delle combinazioni)
  4. Ogni combinazione viene verificata con Z3 (è logicamente possibile?)
  5. Si raccolgono le prime N combinazioni valide → i mondi più probabili

FLUSSO DI DECISIONE:
  1. Rete → P(carta_i) per 40 carte
  2. Beam search vincolato → N mondi ad alta probabilità e logicamente validi
  3. Minimax sui mondi (i più probabili prima → migliore potatura Alpha-Beta)
  4. Euristica pesata per probabilità del mondo
  5. Scelta della mossa con utility massima
"""

import math                             # Operazioni matematiche e combinatorie
import torch                            # framework deep learning
import numpy as np                      # operazioni numeriche
from itertools import combinations      # generazione combinazioni

from src.constants import MAZZO, VALORI, evaluate_winner
from src.logic_engine.logic_engine import (
    BriscolaLogic,
    _punti, _forza, _seme,
    _risposta_razionale,
    valore_strategico_briscola,
    is_briscola_dominante,
    N_MONDI, N_MONDI_MINIMAX, MINIMAX_DEPTH, PESO_INFO_PENALTY, SOGLIA_ENDGAME
)
from src.neuro.train_model import BriscolaMLP, N_INPUT, N_TARGET


# ---------------------------------------------------------------------------
#  COSTANTI
# ---------------------------------------------------------------------------

N_MONDI_NS      = 12              # mondi da trovare con il beam search
N_BEAM_CANDIDATI = 25                # quante combinazioni esplorare al massimo
                                       # (limite di sicurezza per non essere lenti)
SOGLIA_PROB_CARTA = 0.03               # scarta carte con P < 3% dalla ricerca
                                       # (troppo improbabili per stare in mano)


# ---------------------------------------------------------------------------
#  ENCODING DELLO STATO PER LA RETE
# ---------------------------------------------------------------------------

def encode_stato_per_rete(
    kb: BriscolaLogic,                  # KB simbolica (per leggere lo stato)
    mia_mano: list,                     # carte in mano al giocatore corrente
    seme_briscola: str,                 # seme briscola
    briscola_card: str,                 # carta briscola specifica
    miei_punti: int,                    # punti del giocatore corrente
    punti_avversario: int,              # punti dell'avversario
    mazzo_residuo: int,                 # carte rimaste nel mazzo
    sono_di_mano: bool,                 # True se apriamo il turno
    carta_avversario: str               # carta già giocata (None se siamo di mano)
) -> torch.Tensor:
    """
    Costruisce il tensore di input per la BriscolaMLP dallo stato corrente.

    Replica la stessa codifica usata in data_generator3.py e train_model.py.
    Restituisce un tensore float32 di shape (1, 86) pronto per la rete.
    """
    SEMI = ['Danari', 'Coppe', 'Spade', 'Bastoni']
    PUNTI_TOTALI  = 120.0
    MAZZO_INIZIALE = 34.0

    # 1. Feature scalari (5 colonne, identiche a data_generator3.py)
    seme_idx   = SEMI.index(seme_briscola) / 3.0
    mazzo_norm = mazzo_residuo / MAZZO_INIZIALE
    pt_miei    = miei_punti / PUNTI_TOTALI
    pt_avv     = punti_avversario / PUNTI_TOTALI
    mano_flag  = 1.0 if sono_di_mano else 0.0
    scalari    = [seme_idx, mazzo_norm, pt_miei, pt_avv, mano_flag]

    # 2. Vettore played: multi-hot delle carte uscite pubblicamente (40 colonne)
    carte_uscite_pub = set(kb.fatti_certi) - set(mia_mano) - ({briscola_card} if briscola_card else set())
    if carta_avversario:
        carte_uscite_pub.discard(carta_avversario)
    played_vec = [0.0] * 40
    for c in carte_uscite_pub:
        if c in MAZZO:
            played_vec[MAZZO.index(c)] = 1.0

    # 3. Vettore myhand: multi-hot delle mie carte (40 colonne)
    myhand_vec = [0.0] * 40
    for c in mia_mano:
        if c in MAZZO:
            myhand_vec[MAZZO.index(c)] = 1.0

    # 4. Carta avversario giocata normalizzata (1 colonna, 0 se siamo di mano)
    carta_avv_idx = (MAZZO.index(carta_avversario) / 39.0) if (
        carta_avversario and carta_avversario in MAZZO
    ) else 0.0

    # Concatena tutto in un array numpy (86 colonne)
    feature = np.array(
        scalari
        + played_vec
        + myhand_vec
        + [carta_avv_idx],
        dtype=np.float32
    )

    # Converti in tensore PyTorch con dimensione batch = 1
    return torch.from_numpy(feature).unsqueeze(0)  # shape: (1, 86)


# ---------------------------------------------------------------------------
#  CLASSE PRINCIPALE: NeuroLogic
# ---------------------------------------------------------------------------

class NeuroLogicEngine(BriscolaLogic):
    """
    Estende BriscolaLogic aggiungendo la componente neurale.

    Eredita tutta la logica simbolica (L1-L4, Minimax, KB avversario)
    e aggiunge l'inference e il beam search vincolato.
    """

    _model_cache = {}

    def __init__(self, seme_briscola: str, model_path: str,
                 device: str = None):
        """
        Inizializza il motore neurosimbolico.
        """
        # Inizializza la parte simbolica (eredità completa da BriscolaLogic)
        super().__init__(seme_briscola)

        # ── Caricamento della rete neurale ───────────────────────────────
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Cache per caricare la rete solo una volta
        if model_path in NeuroLogicEngine._model_cache:
            self.rete = NeuroLogicEngine._model_cache[model_path].to(self.device)
        else:
            # Carica il checkpoint del modello
            checkpoint = torch.load(model_path, map_location=self.device)

            # Ricostruisce la rete con la stessa architettura del training
            self.rete = BriscolaMLP(
                n_input  = checkpoint.get('n_input',  N_INPUT),
                n_output = checkpoint.get('n_output', N_TARGET)
            ).to(self.device)

            # Carica i pesi addestrati
            self.rete.load_state_dict(checkpoint['model_state_dict'])
            self.rete.eval()                            # modalità inference (no dropout)
            
            # Salva in cache
            NeuroLogicEngine._model_cache[model_path] = self.rete

            print(f"Rete caricata da {model_path} "
                  f"(epoch {checkpoint.get('epoch','?')}, "
                  f"val_loss={checkpoint.get('val_loss',0):.4f}, "
                  f"top3={checkpoint.get('val_top3',0):.3f})")

        # Stato per l'inference (aggiornato a ogni turno)
        self._punti_miei:       int = 0             # punti accumulati dall'IA
        self._punti_avversario: int = 0             # punti accumulati dall'avversario
        self._sono_di_mano:     bool = True         # chi apre il turno corrente

    def aggiorna_punteggi(self, punti_miei: int, punti_avversario: int,
                           sono_di_mano: bool):
        """
        Aggiorna i punteggi correnti e il flag di mano.
        Chiamare prima di get_best_move ad ogni turno.
        """
        self._punti_miei       = punti_miei
        self._punti_avversario = punti_avversario
        self._sono_di_mano     = sono_di_mano

    # ------------------------------------------------------------------ #
    #  INFERENZA NEURALE                                                   #
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def _stima_prob_mano(self, mia_mano: list, mazzo_residuo: int,
                          carta_avversario: str = None) -> np.ndarray:
        """
        Usa la rete per stimare P(carta_i in mano avversario) per ogni carta.
        """
        x = encode_stato_per_rete(
            kb               = self,
            mia_mano         = mia_mano,
            seme_briscola    = self.seme_briscola,
            briscola_card    = self.briscola_in_tavola or "",
            miei_punti       = self._punti_miei,
            punti_avversario = self._punti_avversario,
            mazzo_residuo    = mazzo_residuo,
            sono_di_mano     = self._sono_di_mano,
            carta_avversario = carta_avversario
        ).to(self.device)

        prob = self.rete(x)
        return prob.squeeze(0).cpu().numpy()

    # ------------------------------------------------------------------ #
    #  BEAM SEARCH VINCOLATO                                               #
    # ------------------------------------------------------------------ #

    def _genera_mondi_beam(self, prob_neurale: np.ndarray,
                            hand_size: int,
                            n_target: int = N_MONDI_NS) -> list:
        """
        Genera direttamente i mondi più probabili usando beam search
        vincolato dai constraint Z3, adattandosi alla dimensione attuale della mano.

        prob_neurale : array (40,) di probabilità per ogni carta [0,1]
        hand_size    : dimensione della mano (3, 2, 1) su cui calcolare le combinazioni
        n_target     : quanti mondi validi raccogliere
        """
        # ── Step 1: filtra e ordina le carte candidate ───────────────────
        carte_candidate = []
        for i, carta in enumerate(MAZZO):
            p = float(prob_neurale[i])              # probabilità dalla rete
            if p >= SOGLIA_PROB_CARTA and carta not in self.fatti_certi:
                carte_candidate.append((carta, p))

        # Ordina per probabilità decrescente: le più probabili prima
        carte_candidate.sort(key=lambda x: -x[1])

        # Fallback: se rimangono meno carte candidate della taglia richiesta, non possiamo formare mani
        if len(carte_candidate) < hand_size:
            return []                               # segnala fallback al simbolico puro

        # ── Step 2: genera combinazioni in ordine di probabilità prodotto ─
        k = min(len(carte_candidate), N_BEAM_CANDIDATI)
        top_k = carte_candidate[:k]                 # prime k carte per probabilità

        # Genera tutte le combinazioni di 'hand_size' tra le top-k e calcola il peso
        combinazioni = []
        for combo in combinations(top_k, hand_size):
            mano  = [c for c, _ in combo]
            # Calcola il prodotto delle probabilità di tutte le carte nella combinazione
            peso = 1.0
            for _, p in combo:
                peso *= p
            combinazioni.append((mano, peso))

        # Ordina per peso decrescente (combinazioni più probabili prima)
        combinazioni.sort(key=lambda x: -x[1])

        # ── Step 3: verifica Z3 e raccoglie i mondi validi ───────────────
        mondi_validi = []
        for mano, peso in combinazioni:
            if len(mondi_validi) >= n_target:
                break                               # abbiamo abbastanza mondi

            # Verifica con Z3 che questa combinazione sia logicamente possibile
            if self._e_mondo_possibile(mano):
                mondi_validi.append((mano, peso))  # mondo valido: lo teniamo

        # ── Step 4: normalizza i pesi ────────────────────────────────────
        if not mondi_validi:
            return []                               # nessun mondo trovato: fallback

        peso_max = max(w for _, w in mondi_validi)
        if peso_max > 0:
            mondi_validi = [(m, w / peso_max) for m, w in mondi_validi]

        return mondi_validi                         # già ordinati per peso decrescente

    def _e_mondo_possibile(self, mano: list) -> bool:
        """
        Verifica con Z3 se una specifica mano è logicamente possibile.
        """
        from z3 import sat
        self.solver.push()
        for carta in mano:
            self.solver.add(self.opp_has[carta] == True)
        risultato = self.solver.check()
        self.solver.pop()
        return risultato == sat


    # ------------------------------------------------------------------ #
    #  OVERRIDE DI get_best_move                                           #
    # ------------------------------------------------------------------ #

    def get_best_move(self, ai_hand: list, mossa_u: str = None,
                      mazzo_residuo: int = 34, deck_reale: list = None) -> str:
        """
        Override del metodo simbolico: integra l'inferenza neurale con
        l'architettura a 4 livelli dinamica.
        """
        # Ricostruisce il solver Z3 calibrato sul numero di carte correnti in mano all'IA
        self._rebuild_solver(hand_size=len(ai_hand))

        # ── Controlla se siamo in endgame ───────────────────────────────
        n_libere = len(self._carte_libere())              # carte ancora ignote

        if n_libere <= SOGLIA_ENDGAME:
            # MODALITÀ 1: endgame esatto
            mossa_esatta = self._get_best_move_endgame(ai_hand, mossa_u, deck_reale)
            if mossa_esatta is not None:
                return mossa_esatta                       # gioco perfetto

        # ── MODALITÀ 2: metà partita con campionamento pesato ───────────
        prob_neurale = self._stima_prob_mano(
            mia_mano         = ai_hand,
            mazzo_residuo    = mazzo_residuo,
            carta_avversario = mossa_u
        )

        # Beam search vincolato: genera direttamente i mondi più probabili
        mondi_pesati = self._genera_mondi_beam(prob_neurale, hand_size=len(ai_hand), n_target=N_MONDI_NS)

        # Fallback al simbolico puro se il beam search non trova mondi
        if not mondi_pesati:
            return super().get_best_move(
                ai_hand, mossa_u, mazzo_residuo, deck_reale
            )

        # Estrai solo le mani per il Minimax
        mondi_solo_mani = [mano for mano, _ in mondi_pesati]

        fase_gioco = mazzo_residuo / 34.0           # fase: 1.0=inizio, 0.0=fine
        deck_sim   = list(deck_reale) if deck_reale else []
        leader     = 2 if mossa_u else 1

        best_utility = float('-inf')
        best_card    = ai_hand[0]

        # --- Calcolo probabilistico del possesso di briscole dell'avversario ---
        carte_ignote = self._carte_libere()
        U = len(carte_ignote)
        H = len(ai_hand)
        
        # Conta le briscole ancora ignote
        briscole_ignote = [c for c in carte_ignote if _seme(c) == self.seme_briscola]
        T = len(briscole_ignote)
        
        if U >= H:
            comb_totali = math.comb(U, H)
            non_briscole_ignote = U - T
            if non_briscole_ignote >= H:
                comb_senza_briscola = math.comb(non_briscole_ignote, H)
            else:
                comb_senza_briscola = 0
            prob_opp_ha_briscola = 1.0 - (comb_senza_briscola / comb_totali)
        else:
            prob_opp_ha_briscola = 1.0

        for mia_carta in ai_hand:
            s_m      = _seme(mia_carta)
            punti_m  = _punti(mia_carta)
            forza_m  = _forza(mia_carta)
            is_bris  = (s_m == self.seme_briscola)
            ai_senza = [c for c in ai_hand if c != mia_carta]

            # [L4] Proprietà dinamiche briscola
            val_strategico_bris = 0.0
            is_dominante        = False
            if is_bris:
                val_strategico_bris = valore_strategico_briscola(
                    mia_carta, self.fatti_certi, self.seme_briscola
                )
                is_dominante = is_briscola_dominante(
                    mia_carta, self.fatti_certi, self.seme_briscola
                )

            # ── [M1] Minimax pesato neuralmente ─────────────────────────
            # Valuta prima i mondi più probabili secondo la rete
            val_mm = self._valuta_con_minimax(
                mia_carta, ai_senza, mossa_u,
                mondi_solo_mani,                    # già ordinati per peso
                deck_sim, leader
            )

            # ── Euristica PESATA neuralmente ─────────────────────────────
            punti_netti_pesati = 0.0
            peso_totale        = 0.0

            for mano, peso in mondi_pesati:
                if mossa_u:
                    vin = evaluate_winner(mossa_u, mia_carta, self.seme_briscola)
                    p   = _punti(mossa_u) + punti_m
                    contributo = p if vin == 2 else -p
                else:
                    risp = _risposta_razionale(mia_carta, mano, self.seme_briscola)
                    vin  = evaluate_winner(mia_carta, risp, self.seme_briscola)
                    p    = punti_m + _punti(risp)
                    contributo = p if vin == 1 else -p

                punti_netti_pesati += contributo * peso
                peso_totale        += peso

            # Media pesata
            avg_eur = (punti_netti_pesati / peso_totale) if peso_totale > 0 else 0.0

            # ── Combinazione Minimax + euristica ─────────────────────────
            peso_mm = 0.3 + 0.7 * (1.0 - fase_gioco)
            utility = peso_mm * val_mm + (1.0 - peso_mm) * avg_eur

            # ── [L3] Penalità informazione rivelata ───────────────────────
            if self._kb_avv is not None:
                info_rivelata = self._kb_avv.informazione_rivelata_da(
                    mia_carta, ai_hand
                )
                utility -= PESO_INFO_PENALTY * info_rivelata * fase_gioco

            # ── [L2] BONUS COMPORTAMENTALI CORRETTI E PROBABILISTICI ──
            # Bonus 1: Briscola piccola (o briscola se se ne hanno più di una) contro carico dell'avversario
            if mossa_u and is_bris and self.opp_loaded_weight > 0.15:
                if _punti(mossa_u) >= 10:               # l'avversario ha giocato un carico
                    briscole_in_mano = [c for c in ai_hand if _seme(c) == self.seme_briscola]
                    if _forza(mia_carta) <= 7 or len(briscole_in_mano) > 1:
                        utility += 15.0 * self.opp_loaded_weight

            # Bonus 2: Se l'avversario sembra senza briscole (probabilità combinatoria bassa), rischiamo di fare punti
            # provando prima con le figure, o con i carichi minori solo se siamo costretti (mano intasata).
            if not mossa_u:
                # Caso A: Rischiare una figura (Fante, Cavallo, Re) fuori briscola anziché giocare un liscio da 0 pt
                if _seme(mia_carta) != self.seme_briscola and 2 <= punti_m <= 4:
                    if prob_opp_ha_briscola < 0.35:
                        utility += 10.0 * (1.0 - prob_opp_ha_briscola)
                
                # Caso B: Se siamo intasati di carichi (almeno due in mano) e la probabilità che l'avversario
                # abbia briscole è molto bassa, rischiamo il nostro carico minore (Tre preferito all'Asso)
                if punti_m >= 10:
                    carichi_in_mano = [c for c in ai_hand if _seme(c) != self.seme_briscola and _punti(c) >= 10]
                    if len(carichi_in_mano) >= 2 and prob_opp_ha_briscola < 0.25:
                        coeff_carico_minore = 12 - punti_m
                        utility += 8.0 * coeff_carico_minore * (1.0 - prob_opp_ha_briscola)

            # ── [L4] Bonus/penalità gerarchia dinamica briscole ───────────
            if is_bris:
                if is_dominante and mossa_u:
                    p_avv = _punti(mossa_u)
                    if p_avv >= 3:
                        utility += 20.0 * (p_avv / 11.0)
                elif val_strategico_bris > 0.6 and not is_dominante:
                    if mossa_u and _punti(mossa_u) < 4:
                        utility -= 12.0 * val_strategico_bris * fase_gioco
                elif val_strategico_bris < 0.35 and not mossa_u:
                    utility += 8.0 * (1.0 - val_strategico_bris) * (1.0 - fase_gioco)
                if self._n_briscole_vive <= 3 and not is_dominante:
                    if not mossa_u:
                        utility -= 15.0 * (1.0 - val_strategico_bris)

            # ── Penalità standard ─────────────────────────────────────────
            if not mossa_u:
                if punti_m > 0:
                    utility -= (punti_m * 5.0) * fase_gioco
                if is_bris:
                    penalty_bris = 50.0 * fase_gioco * (1.0 + val_strategico_bris)
                    utility -= penalty_bris
                utility -= forza_m * 1.5
            else:
                if avg_eur < 0:
                    utility -= punti_m * 3.0
                if is_bris:
                    p_u          = _punti(mossa_u)
                    penalty_base = 25.0 + punti_m
                    if is_dominante:
                        penalty_base *= 0.2
                    elif val_strategico_bris > 0.6:
                        penalty_base *= 0.6
                    penalty = penalty_base * fase_gioco
                    if p_u >= 10:
                        penalty *= 0.1
                    elif p_u >= 4:
                        penalty *= 0.4
                    utility -= penalty
                utility -= forza_m * 0.5

            if utility > best_utility:
                best_utility = utility
                best_card    = mia_carta

        return best_card