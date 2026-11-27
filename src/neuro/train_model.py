"""
train_model.py — Addestramento dell'MLP per la Briscola


Input:  86 feature (5 numeriche + 40 multi-hot tavolo + 40 multi-hot mano + 1 carta avv)
Hidden: 4 layer nascosti potenziati (512 -> 512 -> 256 -> 128) con BatchNorm, LeakyReLU e Dropout
Output: 40 neuroni con Sigmoid (probabilità indipendenti per ogni carta della mano avversaria)
"""

import os
import glob
import time
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split

# ---------------------------------------------------------------------------
#  COSTANTI DI STRUTTURA
# ---------------------------------------------------------------------------
N_INPUT = 86   # 5 numeriche + 40 pub_played + 40 myhand_multihot + 1 carta_avv
N_TARGET = 40  # 40 carte in mano all'avversario

# ---------------------------------------------------------------------------
#  DATASET PYTORCH OTTIMIZZATO PER LA MEMORIA RAM
# ---------------------------------------------------------------------------

class BriscolaDatasetV3(Dataset):
    """
    Dataset PyTorch ottimizzato che legge i CSV a chunk escludendo le stringhe pesanti.
    """
    def __init__(self, path: str):
        print(f"Caricamento dataset da: {path}")
        t0 = time.time()

        if os.path.isdir(path):
            files = sorted(glob.glob(os.path.join(path, "*.csv")))
            if not files:
                raise FileNotFoundError(f"Nessun file CSV trovato nella cartella {path}")
            print(f"  Trovati {len(files)} chunk CSV. Caricamento in memoria a basso consumo...")
        else:
            if not os.path.exists(path):
                raise FileNotFoundError(f"File non trovato: {path}")
            files = [path]

        # Colonne strettamente necessarie per l'MLP (escludiamo game_id per risparmiare RAM)
        use_cols = ['turn_id', 'is_leader', 'briscola_id', 'my_card_0_id', 'my_card_1_id',
                    'my_card_2_id', 'played_card_id', 'seme_briscola_id', 'mazzo_res',
                    'miei_punti', 'opp_punti', 'hand_pos'] + \
                   [f'pub_played_{i}' for i in range(40)] + \
                   [f't_hand_{i}' for i in range(40)]

        X_list = []
        Y_list = []
        mazzo_list = []

        # Elaboriamo un chunk alla volta per non saturare la RAM
        for f in files:
            chunk_df = pd.read_csv(f, usecols=use_cols, dtype=np.float32)

            # 1. Feature Numeriche (5 colonne)
            scalari = chunk_df[['seme_briscola_id', 'mazzo_res', 'miei_punti', 'opp_punti', 'hand_pos']].values

            # 2. Carte Pubbliche sul Tavolo (40 colonne)
            pub_played = chunk_df[[f'pub_played_{i}' for i in range(40)]].values

            # 3. Conversione carte in mano in Vettore Multi-Hot a 40 bit
            my_card_ids = chunk_df[['my_card_0_id', 'my_card_1_id', 'my_card_2_id']].values.astype(int)
            my_hand_multihot = np.zeros((len(chunk_df), 40), dtype=np.float32)
            for i in range(len(chunk_df)):
                for cid in my_card_ids[i]:
                    if 0 <= cid < 40:
                        my_hand_multihot[i, cid] = 1.0

            # 4. Carta giocata dall'avversario (/39.0)
            opp_card_ids = chunk_df['played_card_id'].values
            opp_card_norm = np.where(opp_card_ids < 40, opp_card_ids / 39.0, 0.0).reshape(-1, 1).astype(np.float32)

            # Assemblamento Feature X (86 colonne)
            X_chunk = np.hstack([scalari, pub_played, my_hand_multihot, opp_card_norm])
            Y_chunk = chunk_df[[f't_hand_{i}' for i in range(40)]].values

            X_list.append(X_chunk)
            Y_list.append(Y_chunk)
            mazzo_list.append(chunk_df['mazzo_res'].values)

        # Concateniamo gli array NumPy (molto più leggero di pd.concat su DataFrame)
        X_mat = np.vstack(X_list)
        Y_mat = np.vstack(Y_list)
        mazzo_mat = np.concatenate(mazzo_list)

        self.X = torch.from_numpy(X_mat)
        self.Y = torch.from_numpy(Y_mat)
        self.mazzo_res_raw = torch.from_numpy(mazzo_mat)
        self.n_campioni = len(self.X)

        print(f"  Caricamento completato in {time.time()-t0:.1f}s")
        print(f"  Campioni totali: {self.n_campioni:,}")
        print(f"  Memoria RAM utilizzata: {(self.X.element_size() * self.X.nelement() + self.Y.element_size() * self.Y.nelement()) / 1024 / 1024:.1f} MB")

    def __len__(self) -> int:
        return self.n_campioni

    def __getitem__(self, idx: int) -> tuple:
        return self.X[idx], self.Y[idx], self.mazzo_res_raw[idx]


# ---------------------------------------------------------------------------
#  ARCHITETTURA POTENZIATA: BriscolaMLP
# ---------------------------------------------------------------------------

class BriscolaMLP(nn.Module):
    """
    MLP potenziato ad elevata capacità per la stima della mano avversaria.
    Architettura: 86 -> 512 -> 512 -> 256 -> 128 -> 40
    """
    def __init__(self, n_input: int = N_INPUT, n_output: int = N_TARGET, dropout_rate: float = 0.3):
        super(BriscolaMLP, self).__init__()

        self.layer1 = nn.Sequential(
            nn.Linear(n_input, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Dropout(p=dropout_rate)
        )
        self.layer2 = nn.Sequential(
            nn.Linear(512, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Dropout(p=dropout_rate)
        )
        self.layer3 = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Dropout(p=dropout_rate * 0.8)
        )
        self.layer4 = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Dropout(p=dropout_rate * 0.5)
        )
        self.output_layer = nn.Sequential(
            nn.Linear(128, n_output),
            nn.Sigmoid()
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=0.01, mode='fan_in', nonlinearity='leaky_relu')
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer1(x)
        x = self.layer2(x) + x
        x = self.layer3(x)
        x = self.layer4(x)
        return self.output_layer(x)


# ---------------------------------------------------------------------------
#  METRICHE PERSONALIZZATE
# ---------------------------------------------------------------------------

def top3_accuracy(pred: torch.Tensor, target: torch.Tensor) -> float:
    batch_size = pred.size(0)
    _, top3_idx = pred.topk(3, dim=1)
    hits = target.gather(1, top3_idx)
    corretti = (hits.sum(dim=1).round().long() == 3).sum().item()
    return corretti / batch_size

def partial_accuracy(pred: torch.Tensor, target: torch.Tensor) -> float:
    batch_size = pred.size(0)
    _, top3_idx = pred.topk(3, dim=1)
    hits = target.gather(1, top3_idx)
    totale_match = hits.sum().item()
    return totale_match / (batch_size * 3)


# ---------------------------------------------------------------------------
#  VALUTAZIONE DETTAGLIATA SUL TEST SET E CREAZIONE CURVA EPISTEMICA
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_test_set(model, loader, device, output_dir="models/"):
    model.eval()
    total_loss = 0.0
    n_batch = 0
    criterion = nn.BCELoss()

    deck_top3_matches = defaultdict(list)
    deck_partial_matches = defaultdict(list)

    for X_batch, Y_batch, mazzo_norm_batch in loader:
        X_batch = X_batch.to(device)
        Y_batch = Y_batch.to(device)

        pred = model(X_batch)
        loss = criterion(pred, Y_batch)
        total_loss += loss.item()
        n_batch += 1

        # Filtriamo solo le righe dove il target ha esattamente 3 carte (mani piene)
        mask_3cards = (Y_batch.sum(dim=1).round().long() == 3)

        if mask_3cards.sum() > 0:
            pred_filtered = pred[mask_3cards]
            Y_filtered = Y_batch[mask_3cards]
            mazzo_filtered = mazzo_norm_batch[mask_3cards]

            _, top3_idx = pred_filtered.topk(3, dim=1)
            hits = Y_filtered.gather(1, top3_idx)

            top3_matches = (hits.sum(dim=1).round().long() == 3).long()
            partial_matches = hits.sum(dim=1)

            deck_sizes = (mazzo_filtered * 34.0).round().long()

            for d, t3, part in zip(deck_sizes.tolist(), top3_matches.tolist(), partial_matches.tolist()):
                deck_top3_matches[d].append(t3)
                deck_partial_matches[d].append(part)

    global_loss = total_loss / n_batch
    deck_sizes_sorted = sorted(deck_top3_matches.keys(), reverse=True)

    print(f"\n{'='*75}")
    print(f"  VALUTAZIONE FINALE SUL TEST SET (DETTAGLIATA PER TURNO)")
    print(f"{'='*75}")
    print(f"  {'Turno':<6} | {'Mazzo Residuo':<15} | {'Campioni':<10} | {'Top-3 Acc (%)':<14} | {'Indovinate (su 3)':<20}")
    print(f"  {'-'*71}")

    tot_samples = 0
    sum_top3 = 0.0
    sum_partial = 0.0

    turni = []
    top3_acc_list = []
    indovinate_list = []

    for d in deck_sizes_sorted:
        t3_list = deck_top3_matches[d]
        part_list = deck_partial_matches[d]
        samples = len(t3_list)

        t3_acc = (sum(t3_list) / samples) * 100
        part_acc = sum(part_list) / samples

        turn = (34 - d) // 2 + 1

        print(f"  {turn:>5} | {d:>14} | {samples:>10,} | {t3_acc:>12.1f}% | {part_acc:>16.2f} / 3.0")

        tot_samples += samples
        sum_top3 += sum(t3_list)
        sum_partial += sum(part_list)

        turni.append(turn)
        top3_acc_list.append(t3_acc)
        indovinate_list.append(part_acc)

    global_top3_acc = (sum_top3 / tot_samples) * 100
    global_partial_acc = (sum_partial / (tot_samples * 3)) * 100

    print(f"  {'-'*71}")
    print(f"  {'GLOBAL':<6} | {'-':>14} | {tot_samples:>10,} | {global_top3_acc:>12.1f}% | {global_partial_acc:>15.1f}% di accuratezza parziale")
    print(f"  Loss globale sul Test Set: {global_loss:.4f}")
    print(f"{'='*75}\n")

    # ── GENERAZIONE CURVA EPISTEMICA ──────────────────────────────────────
    try:
        import matplotlib.pyplot as plt
        import matplotlib.ticker as ticker

        plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
        fig, ax1 = plt.subplots(figsize=(8, 5))

        color_indovinate = '#3b82f6'
        ax1.set_xlabel('Game Turn (1-18)', fontsize=12, labelpad=10)
        ax1.set_ylabel('Correctly Predicted Cards (out of 3.0)', color=color_indovinate, fontsize=12, labelpad=10)
        ax1.plot(turni, indovinate_list, color=color_indovinate, linewidth=2.5)
        ax1.tick_params(axis='y', labelcolor=color_indovinate)
        ax1.set_ylim(0, 3.0)
        ax1.set_xticks(turni)

        ax2 = ax1.twinx()
        color_top3 = '#ef4444'
        ax2.set_ylabel('Exact Top-3 Hand Accuracy (%)', color=color_top3, fontsize=12, labelpad=10)
        ax2.plot(turni, top3_acc_list, color=color_top3, linewidth=2.5)
        ax2.tick_params(axis='y', labelcolor=color_top3)
        ax2.set_ylim(0, 100)

        ax1.yaxis.set_major_locator(ticker.LinearLocator(6))
        ax2.yaxis.set_major_locator(ticker.LinearLocator(6))
        ax1.grid(True, linestyle='--', alpha=0.5)
        ax2.grid(False)

        os.makedirs(output_dir, exist_ok=True)
        curve_path = os.path.join(output_dir, "curva_epistemica_mlp_best.png")
        plt.savefig(curve_path, dpi=300, bbox_inches='tight')
        print(f"  Grafico della curva epistemica salvato in: {curve_path}\n", flush=True)
        plt.close()
    except ImportError:
        print("  [INFO] Matplotlib non presente. Salto la generazione della curva epistemica.", flush=True)


# ---------------------------------------------------------------------------
#  FUNZIONE PRINCIPALE DI TRAINING
# ---------------------------------------------------------------------------

def train(
    dataset_path: str = "data/dataset_v3",
    output_dir: str = "models/",
    epochs: int = 50,
    batch_size: int = 512,
    lr: float = 1e-3,
    val_split: float = 0.15,
    test_split: float = 0.15,
    patience: int = 8,
    seed: int = 42
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device rilevato: {device}")

    os.makedirs(output_dir, exist_ok=True)

    # Caricamento Dataset Unico V3 a basso consumo di memoria
    dataset = BriscolaDatasetV3(dataset_path)

    n_test = int(len(dataset) * test_split)
    n_val = int(len(dataset) * val_split)
    n_train = len(dataset) - n_val - n_test

    train_ds, val_ds, test_ds = random_split(
        dataset, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(seed)
    )

    print(f"Suddivisione set -> Train: {n_train:,} | Val: {n_val:,} | Test: {n_test:,}")

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=2, pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size * 2, shuffle=False,
        num_workers=2, pin_memory=(device.type == "cuda")
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size * 2, shuffle=False,
        num_workers=2, pin_memory=(device.type == "cuda")
    )

    model = BriscolaMLP().to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parametri addestrabili della rete MLP: {n_params:,}")

    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )

    best_val_loss = float('inf')
    best_epoch = 0
    epoche_senza_migl = 0
    storia = []

    print(f"\n{'='*65}")
    print(f"{'Epoca':>6} {'LR':>8} | "
          f"{'Loss Tr':>8} {'Top3 Tr':>8} {'Part Tr':>8} | "
          f"{'Loss Val':>8} {'Top3 Val':>8} {'Part Val':>8}")
    print(f"{'='*65}")

    t_start = time.time()

    for epoch in range(1, epochs + 1):
        t_ep = time.time()

        # Epoch Train
        model.train()
        tr_loss, tr_top3, tr_part = 0.0, 0.0, 0.0
        n_b_tr = 0
        for X_b, Y_b, _ in train_loader:
            X_b, Y_b = X_b.to(device), Y_b.to(device)
            optimizer.zero_grad()
            pred = model(X_b)
            loss = criterion(pred, Y_b)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                tr_loss += loss.item()
                tr_top3 += top3_accuracy(pred.detach(), Y_b)
                tr_part += partial_accuracy(pred.detach(), Y_b)
            n_b_tr += 1
        tr_loss, tr_top3, tr_part = tr_loss/n_b_tr, tr_top3/n_b_tr, tr_part/n_b_tr

        # Epoch Val
        model.eval()
        val_loss, val_top3, val_part = 0.0, 0.0, 0.0
        n_b_val = 0
        with torch.no_grad():
            for X_b, Y_b, _ in val_loader:
                X_b, Y_b = X_b.to(device), Y_b.to(device)
                pred = model(X_b)
                loss = criterion(pred, Y_b)
                val_loss += loss.item()
                val_top3 += top3_accuracy(pred, Y_b)
                val_part += partial_accuracy(pred, Y_b)
                n_b_val += 1
        val_loss, val_top3, val_part = val_loss/n_b_val, val_top3/n_b_val, val_part/n_b_val

        lr_precedente = optimizer.param_groups[0]['lr']
        scheduler.step(val_loss)
        lr_corrente = optimizer.param_groups[0]['lr']

        if lr_corrente < lr_precedente:
            print(f"  → LR ridotto: {lr_precedente:.2e} → {lr_corrente:.2e}")

        print(f"{epoch:>6} {lr_corrente:>8.2e} | "
              f"{tr_loss:>8.4f} {tr_top3:>8.3f} {tr_part:>8.3f} | "
              f"{val_loss:>8.4f} {val_top3:>8.3f} {val_part:>8.3f} "
              f"({'✓' if val_loss < best_val_loss else ' '})  "
              f"[{time.time()-t_ep:.1f}s]")

        storia.append({
            'epoch': epoch,
            'train_loss': tr_loss,
            'val_loss': val_loss
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            epoche_senza_migl = 0

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_loss': val_loss,
                'val_top3': val_top3,
                'n_input': N_INPUT,
                'n_output': N_TARGET,
            }, os.path.join(output_dir, "briscola_mlp_best.pt"))
        else:
            epoche_senza_migl += 1

        if epoche_senza_migl >= patience:
            print(f"\nEarly stopping attivato: nessun miglioramento per {patience} epoche.")
            break

    elapsed = time.time() - t_start
    print(f"\n{'='*65}")
    print(f"Training completato in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"Miglior modello: epoca {best_epoch} | val_loss={best_val_loss:.4f}")

    # Valutazione finale
    best_path = os.path.join(output_dir, "briscola_mlp_best.pt")
    if os.path.exists(best_path):
        checkpoint = torch.load(best_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"\nCaricato il miglior modello (epoca {best_epoch}) per il test finale sul Test Set.")
        evaluate_test_set(model, test_loader, device, output_dir=output_dir)

    # Grafico delle Loss durante il training
    try:
        import matplotlib.pyplot as plt
        epochs_range = [s['epoch'] for s in storia]
        tr_losses = [s['train_loss'] for s in storia]
        val_losses = [s['val_loss'] for s in storia]

        plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
        plt.figure(figsize=(10, 6))

        plt.plot(epochs_range, tr_losses, label='Training Loss', color='#3b82f6', linewidth=2)
        plt.plot(epochs_range, val_losses, label='Validation Loss', color='#ef4444', linewidth=2)

        plt.title('Training and Validation Loss (ResMLP)', fontsize=14, fontweight='bold', pad=15)
        plt.xlabel('Epoch', fontsize=12, labelpad=10)
        plt.ylabel('Loss (BCE)', fontsize=12, labelpad=10)
        plt.legend(fontsize=11, loc='upper right')
        plt.grid(True, linestyle='--', alpha=0.6)

        plot_path = os.path.join(output_dir, "mlp_loss_plot.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"  Grafico delle loss salvato in: {plot_path}", flush=True)
        plt.close()
    except ImportError:
        print("  [INFO] Matplotlib non presente. Salto la creazione del grafico delle loss.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Addestramento MLP Potenziato per Briscola Neuro-Simbolica.")
    parser.add_argument("--dataset", type=str, default="data/dataset_v3", help="Percorso del file o cartella chunk CSV")
    parser.add_argument("--output", type=str, default="models/")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train(
        dataset_path=args.dataset,
        output_dir=args.output,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        patience=args.patience,
        seed=args.seed
    )