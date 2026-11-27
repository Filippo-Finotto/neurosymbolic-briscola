"""
seq_neuro_logic_engine.py — Motore Neurosimbolico con Transformer Sequenziale
=============================================================================

STRUTTURA DEL MOTORE
--------------------
Estende l'agente simbolico BriscolaLogic introducendo la stima probabilistica
sequenziale della mano dell'avversario tramite BriscolaMultiTransformer,
confermata e vincolata logicamente da Z3 tramite Beam Search.

Mantiene identica tutta la logica simbolica L1-L4 di BriscolaLogic,
variando unicamente il meccanismo di stima e ponderazione dei mondi.
"""

import os
import sys
import math                             # Operazioni matematiche e combinatorie
import torch
import numpy as np
from itertools import combinations

from src.constants import MAZZO, SEMI, evaluate_winner
from src.logic_engine.logic_engine import (
    BriscolaLogic,
    _punti, _forza, _seme,
    _risposta_razionale,
    valore_strategico_briscola,
    is_briscola_dominante,
    PESO_INFO_PENALTY,
    SOGLIA_ENDGAME
)

# Import del Transformer
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from neuro.train_model2 import BriscolaMultiTransformer


# ---------------------------------------------------------------------------
#  COSTANTI DI CONFIGURAZIONE
# ---------------------------------------------------------------------------

MAX_SEQ_LEN       = 20              # Lunghezza massima della sequenza temporale
N_MONDI_NS        = 12              # Numero di mondi da selezionare con il Beam Search
N_BEAM_CANDIDATI  = 25              # Massimo numero di carte candidate top-k
SOGLIA_PROB_CARTA = 0.03            # Scarta carte con P < 3% dalla combinazione


# ---------------------------------------------------------------------------
#  CLASSE PRINCIPALE: SeqNeuroLogicEngine
# ---------------------------------------------------------------------------

class SeqNeuroLogicEngine(BriscolaLogic):
    """
    Agente neurosimbolico sequenziale basato su Transformer.
    Combina l'architettura a 4 livelli L1-L4, Z3, Minimax e Beam Search Pesato.
    """

    _model_cache = {}

    def __init__(self, seme_briscola: str, model_path: str,
                 device: str = None):
        """
        Inizializza il motore neurosimbolico con memoria sequenziale.
        """
        super().__init__(seme_briscola)

        self.device = torch.device(device) if device else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.max_seq_len = MAX_SEQ_LEN

        # ── Caricamento del Transformer con Cache ─────────────────────────
        if model_path in SeqNeuroLogicEngine._model_cache:
            self.model = SeqNeuroLogicEngine._model_cache[model_path].to(self.device)
        else:
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            n_layers    = checkpoint.get('n_layers', 2)
            embed_dim   = checkpoint.get('embed_dim', 128)
            n_heads     = checkpoint.get('n_heads', 4)
            max_seq_len = checkpoint.get('max_seq_len', self.max_seq_len)
            self.max_seq_len = max_seq_len

            self.model = BriscolaMultiTransformer(
                max_seq_len=max_seq_len,
                embed_dim=embed_dim,
                n_heads=n_heads,
                n_layers=n_layers
            ).to(self.device)

            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            SeqNeuroLogicEngine._model_cache[model_path] = self.model

            print(f"Transformer caricato da {model_path}")

        # ── Memoria Sequenziale dello Storico ─────────────────────────────
        self.history_cat = []       # IDs discreti delle carte
        self.history_num = []       # Feature scalari continue
        self.history_pub = []       # Vettori 40-bit multi-hot pubblici

        self._punti_miei:       int  = 0
        self._punti_avversario: int  = 0
        self._sono_di_mano:     bool = True

    # ------------------------------------------------------------------ #
    #  GESTIONE STORICO E RESET MEMORIA                                    #
    # ------------------------------------------------------------------ #

    def reset_history(self):
        """Azzera la memoria sequenziale delle giocate."""
        self.history_cat = []
        self.history_num = []
        self.history_pub = []

    def set_briscola_card(self, carta: str):
        """
        Inizializza una nuova partita: resetta automaticamente la memoria
        sequenziale per evitare memory leak tra match consecutivi.
        """
        self.reset_history()
        super().set_briscola_card(carta)

    def aggiorna_punteggi(self, punti_miei: int, punti_avversario: int, sono_di_mano: bool):
        """Aggiorna i punteggi e il flag di mano per il turno corrente."""
        self._punti_miei       = punti_miei
        self._punti_avversario = punti_avversario
        self._sono_di_mano     = sono_di_mano

    def get_card_id(self, card: str) -> int:
        """Restituisce l'indice [0, 39] o 40 come padding/carta vuota."""
        return MAZZO.index(card) if card and card in MAZZO else 40

    # ------------------------------------------------------------------ #
    #  INFERENZA SEQUENZIALE                                               #
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def _stima_prob_mano(self, ai_hand: list, mazzo_residuo: int,
                          carta_avv: str = None) -> np.ndarray:
        """
        Aggiorna la sequenza temporale ed esegue l'inferenza tramite Transformer.
        """
        my_cards = [self.get_card_id(c) for c in ai_hand]
        while len(my_cards) < 3:
            my_cards.append(40)     # Padding se si hanno meno di 3 carte

        # 1. Feature categoriche: [Briscola, Mia_1, Mia_2, Mia_3, Carta_Avv]
        cat_step = np.array([
            self.get_card_id(self.briscola_in_tavola),
            my_cards[0], my_cards[1], my_cards[2],
            self.get_card_id(carta_avv)
        ], dtype=np.int64)

        # 2. Feature numeriche: [Seme, Mazzo, Punti_IA, Punti_Avv, Sono_di_Mano]
        num_step = np.array([
            SEMI.index(self.seme_briscola) / 3.0,
            mazzo_residuo / 34.0,
            self._punti_miei / 120.0,
            self._punti_avversario / 120.0,
            1.0 if self._sono_di_mano else 0.0
        ], dtype=np.float32)

        # 3. Feature pubbliche: multi-hot delle carte uscite (40 bit)
        pub_step = np.zeros(40, dtype=np.float32)
        escludi = {self.briscola_in_tavola} if self.briscola_in_tavola else set()
        if carta_avv:
            escludi.add(carta_avv)

        carte_uscite = set(self.fatti_certi) - set(ai_hand) - escludi
        for c in carte_uscite:
            if c in MAZZO:
                pub_step[MAZZO.index(c)] = 1.0

        # Append allo storico temporale
        self.history_cat.append(cat_step)
        self.history_num.append(num_step)
        self.history_pub.append(pub_step)

        if len(self.history_cat) > self.max_seq_len:
            self.history_cat = self.history_cat[-self.max_seq_len:]
            self.history_num = self.history_num[-self.max_seq_len:]
            self.history_pub = self.history_pub[-self.max_seq_len:]

        # Conversione in tensori con padding
        def to_tensor(history, dim):
            seq = np.zeros((1, self.max_seq_len, dim), dtype=np.float32 if dim > 1 else np.int64)
            curr_len = min(len(history), self.max_seq_len)
            seq[0, :curr_len] = np.array(history[-curr_len:])
            return torch.from_numpy(seq).to(self.device)

        t_cat = to_tensor(self.history_cat, 5).long()
        t_num = to_tensor(self.history_num, 5)
        t_pub = to_tensor(self.history_pub, 40)

        # Maschera temporale di padding (True = ignora/padding, False = attendi)
        curr_len = min(len(self.history_cat), self.max_seq_len)
        t_mask = torch.ones((1, self.max_seq_len), dtype=torch.bool).to(self.device)
        t_mask[0, :curr_len] = False

        # Singolo forward pass in modalità eval (deterministico)
        self.model.eval()
        p_hand, _, _ = self.model(t_cat, t_num, t_pub, t_mask)

        return p_hand[0, curr_len - 1].cpu().numpy()

    # ------------------------------------------------------------------ #
    #  BEAM SEARCH VINCOLATO                                               #
    # ------------------------------------------------------------------ #

    def _genera_mondi_beam(self, prob_neurale: np.ndarray,
                            hand_size: int,
                            n_target: int = N_MONDI_NS) -> list:
        """
        Genera direttamente i mondi più probabili usando il Beam Search
        vincolato dai constraint Z3, adattandosi alla dimensione della mano.
        """
        carte_candidate = []
        for i, carta in enumerate(MAZZO):
            p = float(prob_neurale[i])
            if p >= SOGLIA_PROB_CARTA and carta not in self.fatti_certi:
                carte_candidate.append((carta, p))

        carte_candidate.sort(key=lambda x: -x[1])

        if len(carte_candidate) < hand_size:
            return []

        k = min(len(carte_candidate), N_BEAM_CANDIDATI)
        top_k = carte_candidate[:k]

        combinazioni = []
        for combo in combinations(top_k, hand_size):
            mano = [c for c, _ in combo]
            peso = 1.0
            for _, p in combo:
                peso *= p
            combinazioni.append((mano, peso))

        combinazioni.sort(key=lambda x: -x[1])

        mondi_validi = []
        for mano, peso in combinazioni:
            if len(mondi_validi) >= n_target:
                break
            if self._e_mondo_possibile(mano):
                mondi_validi.append((mano, peso))

        if not mondi_validi:
            return []

        peso_max = max(w for _, w in mondi_validi)
        if peso_max > 0:
            mondi_validi = [(m, w / peso_max) for m, w in mondi_validi]

        return mondi_validi

    def _e_mondo_possibile(self, mano: list) -> bool:
        """Verifica con Z3 se una specifica mano è logicamente possibile."""
        from z3 import sat
        self.solver.push()
        for carta in mano:
            self.solver.add(self.opp_has[carta] == True)
        risultato = self.solver.check()
        self.solver.pop()
        return risultato == sat

    # ------------------------------------------------------------------ #
    #  DECISIONE STRATEGICA (Minimax + Euristica + Livelli L1-L4)         #
    # ------------------------------------------------------------------ #

    def get_best_move(self, ai_hand: list, mossa_u: str = None,
                      mazzo_residuo: int = 34, deck_reale: list = None) -> str:
        """
        Sceglie la mossa migliore applicando la stessa identica logica di L1-L4
        e Minimax pesato presente nell'agente MLP e Simbolico.
        """
        self._rebuild_solver(hand_size=len(ai_hand))

        # ── Controlla se siamo in endgame ───────────────────────────────
        n_libere = len(self._carte_libere())
        if n_libere <= SOGLIA_ENDGAME:
            mossa_esatta = self._get_best_move_endgame(ai_hand, mossa_u, deck_reale)
            if mossa_esatta is not None:
                return mossa_esatta

        # ── Stima delle probabilità tramite Transformer ─────────────────
        prob_neurale = self._stima_prob_mano(ai_hand, mazzo_residuo, mossa_u)

        # ── Beam Search Vincolato ───────────────────────────────────────
        mondi_pesati = self._genera_mondi_beam(
            prob_neurale, hand_size=len(ai_hand), n_target=N_MONDI_NS
        )

        if not mondi_pesati:
            return super().get_best_move(ai_hand, mossa_u, mazzo_residuo, deck_reale)

        mondi_solo_mani = [mano for mano, _ in mondi_pesati]

        fase_gioco = mazzo_residuo / 34.0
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

            # ── Minimax pesato sui mondi più probabili ──────────────────
            val_mm = self._valuta_con_minimax(
                mia_carta, ai_senza, mossa_u,
                mondi_solo_mani,
                deck_sim, leader
            )

            # ── Euristica pesata sui mondi ──────────────────────────────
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

            avg_eur = (punti_netti_pesati / peso_totale) if peso_totale > 0 else 0.0

            # Combinazione Minimax + Euristica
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
                if _punti(mossa_u) >= 10:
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

            # [L4] Bonus/penalità gerarchia dinamica briscole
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

            # Penalità standard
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