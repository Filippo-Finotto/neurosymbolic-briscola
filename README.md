# Neuro-Symbolic Opponent Modelling in Imperfect-Information Games: A Case Study on Briscola

Bachelor's Thesis in Artificial Intelligence and Data Analytics — University of Trieste (A.Y. 2025–2026)  
**Author:** Filippo Finotto | **Supervisor:** Prof.ssa Tatjana Petrov

🎮 **Live Web App:** [Play against the AI on Streamlit](https://neurosymbolic-briscola.streamlit.app)

## Overview

Hybrid neuro-symbolic decision-making framework for two-player **Briscola**:
- **Symbolic Engine (`BriscolaLogic`):** 4-tier epistemic Knowledge Base ($\mathcal{K}_{\text{certain}}$, $\mathcal{B}_{\text{soft}}$, $\mathcal{M}_{\text{opp}}$, dynamic trump hierarchy), depth-limited Minimax ($d=2$), and exhaustive **Z3 SMT** endgame solver ($N \le 6$).
- **Neural Belief Estimators:** static **ResMLP** (`BriscolaMLP`, 479k params) and causal **Transformer Encoder** (`BriscolaMultiTransformer`, 465k params) predicting opponent hand distributions.
- **Constrained Beam Search (`NeuroLogicEngine` / `SeqNeuroLogicEngine`):** filters candidate cards ($\theta = 0.03$) and verifies physical validity via **Z3** ($K = 12$ worlds).

## Structure

```text
├── app.py                               # Streamlit web app (Play vs AI + user/global stats)
├── main.py                              # Interactive CLI (Human vs AI)
├── requirements.txt
├── src/
│   ├── constants.py                     # Deck, card values, trick rules
│   ├── data_generator.py                # Self-play dataset generator
│   ├── game_engine/game_manager.py      # 2-player Briscola simulator
│   ├── logic_engine/logic_engine.py     # Symbolic engine + Z3 endgame
│   └── neuro/
│       ├── train_model.py               # ResMLP training + evaluation plots
│       ├── train_model2.py              # Transformer training + evaluation plots
│       ├── neuro_logic_engine.py        # NS-MLP engine
│       └── seq_neuro_logic_engine.py    # NS-Transformer engine
├── models/
│   ├── briscola_mlp_best.pt             # Pretrained ResMLP weights
│   └── briscola_transformer_v2_best.pt  # Pretrained Transformer weights
├── external_bots/
│   ├── briscola-bot-v3.pt
│   ├── briscola_ai_adapter.py
│   └── ppo_agent.py
└── test/
    ├── test_ablation_rq1.py             # RQ1: Symbolic ablation study
    ├── test_pruning_rq3.py              # RQ3: Z3 pruning benchmark
    ├── test_bots.py                     # RQ4: Tournament vs baselines
    ├── test_head_to_head.py             # RQ4: ResMLP vs Transformer
    ├── benchmark_vs_ppo.py              # vs BriscolaBot-v3 (PPO)
    └── benchmark_vs_briscola_ai.py      # vs briscola.ai (A2C / PIMC 12x8)
```

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### Play against the AI
- **Online:** [neurosymbolic-briscola.streamlit.app](https://neurosymbolic-briscola.streamlit.app)
- **Web App (local):**
  ```bash
  python -m streamlit run app.py
  ```
- **CLI (local):**
  ```bash
  python main.py
  ```

### Run Experiments
```bash
# RQ1: Symbolic ablation
python test/test_ablation_rq1.py --partite 1000 --seed 42

# RQ3: Z3 hypothesis space reduction
python test/test_pruning_rq3.py --agent both --partite 200 --seed 42

# RQ4: Baselines tournament
python test/test_bots.py --agent symbolic --partite 1000 --seed 42
python test/test_bots.py --agent mlp --partite 1000 --seed 42
python test/test_bots.py --agent transformer --partite 1000 --seed 42

# RQ4: ResMLP vs Transformer (duplicate matches)
python test/test_head_to_head.py --partite 500 --seed 42
```

### External Benchmarks
- **BriscolaBot-v3 (PPO):**
  ```bash
  python test/benchmark_vs_ppo.py
  ```
- **briscola.ai (A2C / PIMC 12x8):** clone [`ilCapo77/briscola.ai`](https://github.com/ilCapo77/briscola.ai) next to this repo (or set `BRISCOLA_AI_DIR`), then run:
  ```bash
  python test/benchmark_vs_briscola_ai.py --mode both --partite 1000
  ```

### Dataset Generation & Training (Optional)
Pretrained weights are already included in `models/`. To regenerate the 250k-game dataset (`data/dataset_v3`) and retrain from scratch:
```bash
python -m src.data_generator --partite 250000
python -m src.neuro.train_model --dataset data/dataset_v3
python -m src.neuro.train_model2 --data_dir data/dataset_v3 --gpu
```

## Main Results

| Matchup (1,000 games) | Pure Symbolic | NS-MLP | NS-Transformer |
|---|---:|---:|---:|
| vs Random Bot | 93.2% | 92.9% | 93.2% |
| vs Greedy Bot | 91.3% | 89.9% | 90.2% |
| vs Conservative Bot | 74.9% | 76.1% | 76.5% |
| vs Smart Bot | 76.2% | 76.6% | 76.3% |
| vs Pure Symbolic | — | **57.0%** | **57.5%** |

## Acknowledgements

- External PPO baseline adapted from [`LetteraUnica/BriscolaBot`](https://github.com/LetteraUnica/BriscolaBot).
- External A2C and PIMC benchmarks interface with [`ilCapo77/briscola.ai`](https://github.com/ilCapo77/briscola.ai).