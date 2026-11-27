"""
train_model2.py — Addestramento del Transformer Multi-Head con Dataset Chunked
=======================================================================================
Salva automaticamente i grafici delle loss e dell'accuratezza.
"""

import os
import time
import glob
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm
import gc
import sys
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# Forza il flush dell'output
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(line_buffering=True)

# --- CONFIGURAZIONE ---
MAX_SEQ_LEN = 20
EMBED_DIM = 128
N_HEADS = 4
N_LAYERS = 2  # [ALLINEAMENTO PARAMETRI] 465,358 parametri (allineato ai 479k dell'MLP)
BATCH_SIZE = 512 # [OTTIMIZZAZIONE] Batch size fisso a 512 per GPU
LR = 3e-4
WEIGHT_DECAY = 1e-4
NUM_EPOCHS = 100
PATIENCE = 10
GRADIENT_ACCUMULATION_STEPS = 1 # [OTTIMIZZAZIONE] Ridotto a 1 con batch 512 per massimizzare la GPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- COSTANTI PER IL DATASET ---
TOKEN_PADDING = 40
SEMI = ['Danari', 'Coppe', 'Spade', 'Bastoni']
MAX_PUNTI_MANO = 33.0
MAX_FORZA_MANO = 36.0


# Colonne esatte per il Transformer (supporta sia dataset_v3 che dataset_v2)
USE_COLS = [
    'briscola_id', 'my_card_0_id', 'my_card_1_id', 'my_card_2_id', 'played_card_id',
    'seme_briscola_id', 'mazzo_res', 'miei_punti', 'opp_punti', 'hand_pos'
] + [f'pub_played_{i}' for i in range(40)] \
  + [f't_hand_{i}' for i in range(40)] \
  + [f't_suit_{s}' for s in SEMI] \
  + ['t_points', 't_force']

# --- DATASET CHUNKED CON SEQUENZE ---
class BriscolaSeqDatasetV2Chunked(Dataset):
    """
    Dataset che costruisce SEQUENZE TEMPORALI dai chunk (compatibile con dataset_v3 e v2).
    """
    
    def __init__(self, data_dir, max_seq_len=MAX_SEQ_LEN, max_chunks_in_cache=3):
        print(f"Inizializzazione dataset da: {data_dir}", flush=True)
        self.data_dir = data_dir
        self.max_seq_len = max_seq_len
        self.max_chunks_in_cache = max_chunks_in_cache
        
        # Trova tutti i chunk
        print("Ricerca chunk...", flush=True)
        self.chunk_files = sorted(glob.glob(os.path.join(data_dir, "dataset_chunk_*.csv")))
        
        # Escludi il chunk vuoto (101)
        self.chunk_files = [f for f in self.chunk_files if not f.endswith("_0101.csv")]
        
        if not self.chunk_files:
            raise ValueError(f"Nessun chunk trovato in {data_dir}")
        
        print(f"Trovati {len(self.chunk_files)} chunk", flush=True)
        
        # Carica i dati
        print("Caricamento dei chunk...", flush=True)
        self.data = self._load_data()
        
        print(f"Caricate {len(self.data):,} righe", flush=True)
        
        # Costruisci le sequenze
        print("Costruzione delle sequenze temporali...", flush=True)
        self.sequences = self._build_sequences()
        
        print(f"Totale sequenze: {len(self.sequences):,}", flush=True)
    
    def _load_data(self):
        """Carica tutti i chunk selezionando le colonne corrette via USE_COLS e li concatena in un unico array numpy."""
        all_data = []
        total_rows = 0
        
        for chunk_file in tqdm(self.chunk_files, desc="Caricamento chunk"):
            try:
                df = pd.read_csv(chunk_file, usecols=USE_COLS)
                df = df[USE_COLS]  # Garantisce l'ordine esatto delle 96 colonne
                
                data = df.values.astype(np.float32)
                all_data.append(data)
                total_rows += len(data)
                
                del df
                gc.collect()
                
            except Exception as e:
                print(f"Errore in {chunk_file}: {e}", flush=True)
                continue
        
        if not all_data:
            return np.array([])
        
        return np.vstack(all_data)
    
    def _build_sequences(self):
        """Costruisce sequenze di massimo MAX_SEQ_LEN."""
        total_rows = len(self.data)
        if total_rows == 0:
            return []
        
        sequences = []
        stride = self.max_seq_len // 2
        for start in range(0, total_rows - self.max_seq_len + 1, stride):
            sequences.append((start, start + self.max_seq_len))
        
        if not sequences and total_rows > 0:
            sequences.append((0, min(total_rows, self.max_seq_len)))
        
        return sequences
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        """
        Restituisce una sequenza temporale.
        [OTTIMIZZAZIONE VETTORIALIZZATA] - Eliminato il ciclo Python for.
        """
        if len(self.sequences) == 0:
            raise IndexError("Dataset vuoto")
        
        start, end = self.sequences[idx]
        seq_data = self.data[start:end] # shape: (seq_len, 96)
        seq_len = len(seq_data)
        
        # Prepara gli array pre-allocati
        cat_seq = np.full((self.max_seq_len, 5), TOKEN_PADDING, dtype=np.int64)
        num_seq = np.zeros((self.max_seq_len, 5), dtype=np.float32)
        pub_seq = np.zeros((self.max_seq_len, 40), dtype=np.float32)
        t_hand_seq = np.zeros((self.max_seq_len, 40), dtype=np.float32)
        t_suit_seq = np.zeros((self.max_seq_len, 4), dtype=np.float32)
        t_meta_seq = np.zeros((self.max_seq_len, 2), dtype=np.float32)
        mask = np.ones(self.max_seq_len, dtype=bool)
        
        # Copia vettoriale in blocco tramite NumPy slicing (ultra-rapido in C)
        cat_seq[:seq_len] = seq_data[:, 0:5].astype(np.int64)
        num_seq[:seq_len] = seq_data[:, 5:10]
        pub_seq[:seq_len] = seq_data[:, 10:50]
        t_hand_seq[:seq_len] = seq_data[:, 50:90]
        t_suit_seq[:seq_len] = seq_data[:, 90:94]
        t_meta_seq[:seq_len] = seq_data[:, 94:96]
        mask[:seq_len] = False
        
        return (torch.from_numpy(cat_seq), torch.from_numpy(num_seq), torch.from_numpy(pub_seq),
                torch.from_numpy(t_hand_seq), torch.from_numpy(t_suit_seq), torch.from_numpy(t_meta_seq),
                torch.from_numpy(mask))


# Alias per compatibilità con dataset v3 e v2
BriscolaSeqDatasetV3Chunked = BriscolaSeqDatasetV2Chunked


# --- FUNZIONE DI COLLATE ---
def collate_fn_chunked(batch):
    cat = torch.stack([b[0] for b in batch])
    num = torch.stack([b[1] for b in batch])
    pub = torch.stack([b[2] for b in batch])
    t_hand = torch.stack([b[3] for b in batch])
    t_suit = torch.stack([b[4] for b in batch])
    t_meta = torch.stack([b[5] for b in batch])
    mask = torch.stack([b[6] for b in batch])
    
    return cat, num, pub, t_hand, t_suit, t_meta, mask


# --- MODELLO TRANSFORMER AUTOREGRESSIVO ---
class BriscolaMultiTransformer(nn.Module):
    """Transformer Multi-Head per la Briscola con prevenzione del Look-Ahead Bias."""
    
    def __init__(self, max_seq_len=MAX_SEQ_LEN, embed_dim=EMBED_DIM, n_heads=N_HEADS, n_layers=N_LAYERS):
        super().__init__()
        
        self.max_seq_len = max_seq_len
        self.embed_dim = embed_dim
        
        self.card_embed = nn.Embedding(41, 32, padding_idx=TOKEN_PADDING)
        self.input_proj = nn.Linear(32 + 32*3 + 32 + 5 + 40, embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_seq_len, embed_dim))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.2,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        self.hand_head = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 40),
            nn.Sigmoid()
        )
        
        self.suit_head = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 4),
            nn.Sigmoid()
        )
        
        self.meta_head = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 2),
            nn.Sigmoid()
        )
    
    def forward(self, cat, num, pub, mask):
        batch_size, seq_len, _ = cat.shape
        
        b_emb = self.card_embed(cat[:, :, 0])
        my_emb = self.card_embed(cat[:, :, 1:4]).flatten(2)
        p_emb = self.card_embed(cat[:, :, 4])
        
        x = torch.cat([b_emb, my_emb, p_emb, num, pub], dim=-1)
        x = self.input_proj(x)
        x = x + self.pos_embed[:, :seq_len, :]
        
        # [PREVENZIONE LOOK-AHEAD BIAS]
        # Genera una maschera causale (triangolare) affinché ogni passo t possa attendere
        # solo i passi passati da 1 a t, impedendo di sbirciare nel futuro.
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=x.device)
        
        # Passiamo causal_mask all'Encoder del Transformer
        h = self.transformer(x, mask=causal_mask, src_key_padding_mask=mask)
        
        return self.hand_head(h), self.suit_head(h), self.meta_head(h)


# --- LOSS E METRICHE ---
def compute_loss(out, targets, mask):
    p_hand, p_suit, p_meta = out
    t_hand, t_suit, t_meta, pad_mask = targets
    
    valid = ~pad_mask
    p_hand = p_hand[valid]
    t_hand = t_hand[valid]
    p_suit = p_suit[valid]
    t_suit = t_suit[valid]
    p_meta = p_meta[valid]
    t_meta = t_meta[valid]
    
    if p_hand.numel() == 0:
        return torch.tensor(0.0, device=p_hand.device)
    
    bce = nn.BCELoss()(p_hand, t_hand)
    sum_constraint = torch.mean((p_hand.sum(dim=-1) - t_hand.sum(dim=-1))**2)
    mse_suit = nn.MSELoss()(p_suit, t_suit)
    mse_meta = nn.MSELoss()(p_meta, t_meta)
    
    return bce + 0.5 * sum_constraint + 0.2 * mse_suit + 0.1 * mse_meta


def compute_masked_metrics(p_hand, t_hand, k=3):
    batch_size = p_hand.size(0)
    if batch_size == 0:
        return 0.0, 0.0, 0.0
    
    exact_matches = 0
    total_partial = 0.0
    total_top3 = 0.0
    
    for i in range(batch_size):
        actual_indices = t_hand[i].nonzero(as_tuple=True)[0].tolist()
        n_cards = len(actual_indices)
        
        if n_cards == 0:
            continue
        
        _, top_k_idx = p_hand[i].topk(k)
        pred_indices = top_k_idx.tolist()
        
        match_count = len(set(actual_indices) & set(pred_indices))
        
        if match_count == n_cards:
            exact_matches += 1
        
        total_partial += match_count / max(n_cards, 1)
        total_top3 += match_count / k
    
    return (exact_matches / max(batch_size, 1),
            total_partial / max(batch_size, 1),
            total_top3 / max(batch_size, 1))


# --- VALUTAZIONE DETTAGLIATA SUL TEST SET DEL TRANSFORMER (PER TURNO) ---
@torch.no_grad()
def evaluate_test_set(model, loader, device):
    """
    Esegue una decodifica temporale dinamica limitando il calcolo ai primi 18 turni.
    Genera e salva automaticamente il grafico della curva epistemica ad asse sdoppiato e griglia uniforme.
    """
    model.eval()
            
    total_loss = 0.0
    n_batch = 0
    
    turn_exact_matches = defaultdict(list)
    turn_partial_matches = defaultdict(list)
    
    for batch in tqdm(loader, desc="Testing"):
        cat, num, pub, t_hand, t_suit, t_meta, mask = [b.to(device) for b in batch]
        
        p_hand, p_suit, p_meta = model(cat, num, pub, mask)
        
        out = (p_hand, p_suit, p_meta)
        targets = (t_hand, t_suit, t_meta, mask)
        
        loss = compute_loss(out, targets, mask)
        total_loss += loss.item()
        n_batch += 1
        
        batch_size, seq_len, _ = cat.shape
        
        for b_idx in range(batch_size):
            for s_idx in range(seq_len):
                if mask[b_idx, s_idx]:
                    continue
                
                my_cards = cat[b_idx, s_idx, 1:4].tolist()
                hand_size = sum(1 for c in my_cards if c != TOKEN_PADDING)
                if hand_size < 3:
                    continue
                
                actual_indices = t_hand[b_idx, s_idx].nonzero(as_tuple=True)[0].tolist()
                n_cards = len(actual_indices)
                if n_cards < 3:
                    continue
                
                _, top_k_idx = p_hand[b_idx, s_idx].topk(3)
                pred_indices = top_k_idx.tolist()
                
                match_count = len(set(actual_indices) & set(pred_indices))
                
                exact = 1 if match_count == 3 else 0
                partial = float(match_count)  # Carte indovinate su 3.0
                
                d = int(round(num[b_idx, s_idx, 1].item() * 34.0))
                
                if d > 0:
                    turn = (34 - d) // 2 + 1
                else:
                    turn = 18
                        
                turn_exact_matches[turn].append(exact)
                turn_partial_matches[turn].append(partial)
                
    global_loss = total_loss / n_batch
    turni_sorted = sorted(turn_exact_matches.keys())
    
    print(f"\n{'='*75}")
    print(f"  VALUTAZIONE FINALE SUL TEST SET DEL TRANSFORMER (LIMITATA AI PRIMI 18 TURNI)")
    print(f"{'='*75}")
    print(f"  {'Turno':<6} | {'Mazzo':<6} | {'Campioni':<10} | {'Exact Match (%)':<15} | {'Indovinate (su 3)':<20}")
    print(f"  {'-'*71}")
    
    tot_samples = 0
    sum_exact = 0
    sum_partial = 0.0
    
    for t in turni_sorted:
        if t > 18:
            continue
            
        ex_list = turn_exact_matches[t]
        part_list = turn_partial_matches[t]
        
        samples = len(ex_list)
        ex_acc = (sum(ex_list) / samples) * 100
        part_acc = sum(part_list) / samples
        
        mazzo_val = max(0, 34 - (t-1)*2)
        
        print(f"  {t:>5} | {mazzo_val:>5} | {samples:>10,} | {ex_acc:>13.1f}% | {part_acc:>16.2f} / 3.0")
        
        tot_samples += samples
        sum_exact += sum(ex_list)
        sum_partial += sum(part_list)
        
    global_exact_acc = (sum_exact / tot_samples) * 100 if tot_samples else 0.0
    global_partial_acc = (sum_partial / (tot_samples * 3)) * 100 if tot_samples else 0.0
    
    print(f"  {'-'*71}")
    print(f"  {'GLOBAL':<6} | {'-':>5} | {tot_samples:>10,} | {global_exact_acc:>13.1f}% | {global_partial_acc:>15.1f}% di accuratezza parziale")
    print(f"  Loss globale sul Test Set del Transformer: {global_loss:.4f}")
    print(f"{'='*75}\n")

    # [TRACKING - CURVA EPISTEMICA]
    try:
        turni_plot = [t for t in turni_sorted if t <= 18]
        ex_accs = [(sum(turn_exact_matches[t]) / len(turn_exact_matches[t])) * 100 for t in turni_plot]
        part_cards = [(sum(turn_partial_matches[t]) / len(turn_partial_matches[t])) for t in turni_plot]
        
        fig, ax1 = plt.subplots(figsize=(8, 5))
        
        color_indovinate = '#3b82f6'
        ax1.set_xlabel('Game Turn (1-18)', fontsize=12, labelpad=10)
        ax1.set_ylabel('Correctly Predicted Cards (out of 3.0)', color=color_indovinate, fontsize=12, labelpad=10)
        ax1.plot(turni_plot, part_cards, color=color_indovinate, linewidth=2.5)
        ax1.tick_params(axis='y', labelcolor=color_indovinate)
        ax1.set_ylim(0, 3.0)
        ax1.set_xticks(turni_plot)
        
        ax2 = ax1.twinx()
        color_top3 = '#ef4444'
        ax2.set_ylabel('Exact Top-3 Hand Accuracy (%)', color=color_top3, fontsize=12, labelpad=10)
        ax2.plot(turni_plot, ex_accs, color=color_top3, linewidth=2.5)
        ax2.tick_params(axis='y', labelcolor=color_top3)
        ax2.set_ylim(0, 100)
        
        # Forza la griglia allineata simmetrica
        ax1.yaxis.set_major_locator(ticker.LinearLocator(6))
        ax2.yaxis.set_major_locator(ticker.LinearLocator(6))
        ax1.grid(True, linestyle='--', alpha=0.5)
        ax2.grid(False)
        
        os.makedirs("models", exist_ok=True)
        plot_path = "models/briscola_transformer_v2_accuracy.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Grafico della curva epistemica salvato in: {plot_path}", flush=True)
        plt.close()
        
    except Exception as e:
        print(f"Salto la generazione del grafico dell'accuratezza: {e}", flush=True)


# --- VALUTAZIONE (VALIDATION) ---
@torch.no_grad()
def eval_epoch(model, loader, device):
    model.eval()
    
    val_loss = 0.0
    val_exact = 0.0
    val_partial = 0.0
    val_top3 = 0.0
    batches = 0
    
    for batch in tqdm(loader, desc="Valutazione", leave=False):
        cat, num, pub, t_hand, t_suit, t_meta, mask = [b.to(device) for b in batch]
        
        p_hand, p_suit, p_meta = model(cat, num, pub, mask)
        
        out = (p_hand, p_suit, p_meta)
        targets = (t_hand, t_suit, t_meta, mask)
        
        loss = compute_loss(out, targets, mask)
        val_loss += loss.item()
        
        valid = ~mask
        p_hand_v = p_hand[valid]
        t_hand_v = t_hand[valid]
        
        if p_hand_v.size(0) > 0:
            exact_acc, partial_acc, top3_acc = compute_masked_metrics(p_hand_v, t_hand_v, k=3)
            val_exact += exact_acc
            val_partial += partial_acc
            val_top3 += top3_acc
            batches += 1
    
    return (val_loss / max(len(loader), 1),
            val_exact / max(batches, 1),
            val_partial / max(batches, 1),
            val_top3 / max(batches, 1))


# --- TRAINING ---
def train_epoch(model, loader, optimizer, device, grad_accum_steps=4):
    model.train()
    
    train_loss = 0.0
    train_exact = 0.0
    train_partial = 0.0
    train_top3 = 0.0
    batches = 0
    accum_step = 0
    
    optimizer.zero_grad()
    
    for batch in tqdm(loader, desc="Training", leave=False):
        cat, num, pub, t_hand, t_suit, t_meta, mask = [b.to(device) for b in batch]
        
        out = model(cat, num, pub, mask)
        targets = (t_hand, t_suit, t_meta, mask)
        
        loss = compute_loss(out, targets, mask)
        loss = loss / grad_accum_steps
        loss.backward()
        accum_step += 1
        
        if accum_step % grad_accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()
            accum_step = 0
        
        train_loss += loss.item() * grad_accum_steps
        
        valid = ~mask
        p_hand_v = out[0][valid]
        t_hand_v = t_hand[valid]
        
        if p_hand_v.size(0) > 0:
            with torch.no_grad():
                exact_acc, partial_acc, top3_acc = compute_masked_metrics(p_hand_v, t_hand_v, k=3)
                train_exact += exact_acc
                train_partial += partial_acc
                train_top3 += top3_acc
                batches += 1
    
    if accum_step > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad()
    
    return (train_loss / max(batches, 1),
            train_exact / max(batches, 1),
            train_partial / max(batches, 1),
            train_top3 / max(batches, 1))


# --- MAIN ---
def train(data_dir, model_path=None, num_epochs=NUM_EPOCHS, batch_size=BATCH_SIZE,
          val_split=0.15, test_split=0.15, patience=PATIENCE, grad_accum_steps=GRADIENT_ACCUMULATION_STEPS):
    
    print(f"\n{'='*70}", flush=True)
    print(f"  TRAINING TRANSFORMER MULTI-HEAD v2 (WITH TEST SET)", flush=True)
    print(f"  Device: {DEVICE}", flush=True)
    print(f"  Data dir: {data_dir}", flush=True)
    print(f"  Batch size: {batch_size}", flush=True)
    print(f"  Max seq len: {MAX_SEQ_LEN}", flush=True)
    print(f"{'='*70}\n", flush=True)
    
    print("Caricamento dataset...", flush=True)
    dataset = BriscolaSeqDatasetV2Chunked(data_dir, max_seq_len=MAX_SEQ_LEN)
    
    if len(dataset) == 0:
        print("Dataset vuoto!", flush=True)
        return
    
    # Split: Train (70%), Val (15%), Test (15%)
    n_test = int(len(dataset) * test_split)
    n_val = int(len(dataset) * val_split)
    n_train = len(dataset) - n_val - n_test
    
    torch.manual_seed(42)
    train_ds, val_ds, test_ds = random_split(dataset, [n_train, n_val, n_test])
    
    print(f"Train: {len(train_ds):,} sequenze", flush=True)
    print(f"Val: {len(val_ds):,} sequenze", flush=True)
    print(f"Test: {len(test_ds):,} sequenze", flush=True)
    
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=(DEVICE.type == "cuda"), collate_fn=collate_fn_chunked
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size * 2, shuffle=False,
        num_workers=0, pin_memory=(DEVICE.type == "cuda"), collate_fn=collate_fn_chunked
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size * 2, shuffle=False,
        num_workers=0, pin_memory=(DEVICE.type == "cuda"), collate_fn=collate_fn_chunked
    )
    
    print("Creazione modello...", flush=True)
    model = BriscolaMultiTransformer().to(DEVICE)
    
    if model_path and os.path.exists(model_path):
        print(f"Caricamento modello da {model_path}", flush=True)
        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        start_epoch = checkpoint.get('epoch', 0)
    else:
        start_epoch = 0
    
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parametri trainabili: {n_params:,}", flush=True)
    
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )
    
    best_val_loss = float('inf')
    best_epoch = 0
    patience_counter = 0
    storia = [] # [TRACKING] Per salvare lo storico delle loss
    
    os.makedirs("models", exist_ok=True)
    
    print(f"\n{'='*90}")
    print(f"{'Epoch':>6} {'LR':>10} | "
          f"{'Loss Tr':>10} {'Exact Tr':>10} {'Part Tr':>10} | "
          f"{'Loss Val':>10} {'Exact Val':>10} {'Part Val':>10} {'Top3 Val':>10} | "
          f"{'Time':>8}")
    print(f"{'='*90}", flush=True)
    
    t_start = time.time()
    
    for epoch in range(start_epoch + 1, num_epochs + 1):
        t_epoch = time.time()
        
        tr_loss, tr_exact, tr_partial, tr_top3 = train_epoch(
            model, train_loader, optimizer, DEVICE, grad_accum_steps
        )
        
        val_loss, val_exact, val_partial, val_top3 = eval_epoch(
            model, val_loader, DEVICE
        )
        
        t_epoch_elapsed = time.time() - t_epoch
        
        # Ottieni il tasso di apprendimento corrente per monitorare lo stato dello scheduler
        lr_precedente = optimizer.param_groups[0]['lr']
        scheduler.step(val_loss)
        lr_corrente = optimizer.param_groups[0]['lr']
        
        if lr_corrente < lr_precedente:
            print(f"  -> LR ridotto: {lr_precedente:.2e} -> {lr_corrente:.2e}", flush=True)
        
        # Definisci il mark di miglioramento
        mark = "*" if val_loss < best_val_loss else " "
        
        # [TRACKING] Salva lo storico delle loss
        storia.append({
            'epoch': epoch,
            'train_loss': tr_loss,
            'val_loss': val_loss
        })
        
        print(f"{epoch:>6} {lr_corrente:>10.2e} | "
              f"{tr_loss:>10.4f} {tr_exact:>10.3f} {tr_partial:>10.3f} | "
              f"{val_loss:>10.4f} {val_exact:>10.3f} {val_partial:>10.3f} {val_top3:>10.3f} | "
              f"{t_epoch_elapsed:>8.1f}s {mark}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_loss': val_loss,
                'val_exact': val_exact,
                'val_partial': val_partial,
                'val_top3': val_top3,
                'n_layers': N_LAYERS,
                'embed_dim': EMBED_DIM,
                'n_heads': N_HEADS,
                'max_seq_len': MAX_SEQ_LEN,
            }, "models/briscola_transformer_v2_best.pt")
            print(f"Best model saved!", flush=True)
        else:
            patience_counter += 1
        
        if epoch % 5 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_loss': val_loss,
            }, "models/briscola_transformer_v2_checkpoint.pt")
            print(f"Checkpoint saved!", flush=True)
        
        if patience_counter >= patience:
            print(f"\nEarly stopping dopo {patience} epoche senza miglioramento", flush=True)
            break
            
    # Valutazione finale sul Test Set isolato
    best_path = "models/briscola_transformer_v2_best.pt"
    if os.path.exists(best_path):
        print(f"\nCaricamento del miglior modello (epoca {best_epoch}) per il test...", flush=True)
        checkpoint = torch.load(best_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        print("\nAvvio valutazione dettagliata sul Test Set isolato (limitata a 18 turni)...", flush=True)
        evaluate_test_set(model, test_loader, DEVICE)
        
    # ── [TRACKING] Generazione automatica del grafico delle loss ──
    try:
        epochs_range = [s['epoch'] for s in storia]
        tr_losses = [s['train_loss'] for s in storia]
        val_losses = [s['val_loss'] for s in storia]
        
        plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
        plt.figure(figsize=(10, 6))
        plt.plot(epochs_range, tr_losses, label='Training Loss', color='#3b82f6', linewidth=2.0)
        plt.plot(epochs_range, val_losses, label='Validation Loss', color='#ef4444', linewidth=2.0)
        plt.title('Training and Validation Loss (Transformer)', fontsize=14, fontweight='bold', pad=15)
        plt.xlabel('Epoch', fontsize=12, labelpad=10)
        plt.ylabel('Loss (BCE)', fontsize=12, labelpad=10)
        plt.ylim(0.1, 0.4)
        plt.legend(fontsize=11, loc='upper right')
        plt.grid(True, linestyle='--', alpha=0.6)
        
        plot_path = "models/briscola_transformer_v2_loss.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Grafico delle loss salvato in: {plot_path}", flush=True)
        plt.close()
    except Exception as e:
        print(f"Salto la generazione del grafico delle loss: {e}", flush=True)
        
    t_total = time.time() - t_start
    print(f"Tempo totale di esecuzione: {t_total:.1f}s ({t_total/60:.1f} min)", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/dataset_v3")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch", type=int, default=BATCH_SIZE)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    
    if args.gpu and torch.cuda.is_available():
        DEVICE = torch.device("cuda")
        print(f"GPU attivata: {torch.cuda.get_device_name(0)}", flush=True)
    
    train(
        data_dir=args.data_dir,
        model_path=args.model,
        num_epochs=args.epochs,
        batch_size=args.batch
    )