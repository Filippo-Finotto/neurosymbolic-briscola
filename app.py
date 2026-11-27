from contextlib import contextmanager
import hashlib
import hmac
import os
import random
import secrets
import sqlite3
import pandas as pd
import streamlit as st

try:
    import psycopg2
except ImportError:
    psycopg2 = None

from src.constants import VALORI
from src.game_engine.game_manager import BriscolaGame
from src.logic_engine.logic_engine import BriscolaLogic
from src.neuro.neuro_logic_engine import NeuroLogicEngine
from src.neuro.seq_neuro_logic_engine import SeqNeuroLogicEngine


DB_PATH = "briscola_stats.db"
EXPERIENCE_LEVELS = ["Principiante", "Intermedio", "Esperto"]

AGENTS = {
    "NS-Transformer": "transformer",
    "NS-MLP": "mlp",
    "Simbolica Pura": "symbolic",
}

SUIT_COLORS = {
    "Danari":  {"primary": "#b45309", "bg": "#fcf8ec"},
    "Coppe":   {"primary": "#991b1b", "bg": "#fcf6f4"},
    "Spade":   {"primary": "#1e3a8a", "bg": "#f4f7fc"},
    "Bastoni": {"primary": "#14532d", "bg": "#f4faf5"},
}

RANK_SHORT = {
    "Asso": "A", "Due": "2", "Tre": "3", "Quattro": "4", "Cinque": "5",
    "Sei": "6", "Sette": "7", "Fante": "F", "Cavallo": "C", "Re": "R",
}
RANK_COUNT = {"Due": 2, "Tre": 3, "Quattro": 4, "Cinque": 5, "Sei": 6, "Sette": 7}


def _get_database_url() -> str | None:
    try:
        if "DATABASE_URL" in st.secrets:
            return st.secrets["DATABASE_URL"]
    except Exception:
        pass
    return os.environ.get("DATABASE_URL")


# ===========================================================================
#  DATABASE & AUTENTICAZIONE (Neon PostgreSQL online / SQLite fallback)
# ===========================================================================

def hash_password(password: str, salt: bytes | None = None) -> str:
    if salt is None:
        salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 100_000)
    return f"{salt.hex()}:{dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        salt_hex, dk_hex = stored.split(":", 1)
        expected = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), 100_000
        ).hex()
        return hmac.compare_digest(expected, dk_hex)
    except Exception:
        return False


class StatsDB:
    def __init__(self, db_url: str | None = None, db_path: str = DB_PATH):
        self.db_url = db_url
        self.db_path = db_path
        self.use_postgres = bool(self.db_url)
        if self.use_postgres and psycopg2 is None:
            raise RuntimeError("Installa psycopg2-binary per connetterti a PostgreSQL.")
        self._init_tables()

    @contextmanager
    def _cursor(self):
        if self.use_postgres:
            conn = psycopg2.connect(self.db_url)
        else:
            conn = sqlite3.connect(self.db_path, check_same_thread=False)
        cur = conn.cursor()
        try:
            yield cur
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            cur.close()
            conn.close()

    def _ph(self) -> str:
        return "%s" if self.use_postgres else "?"

    def _init_tables(self):
        id_col = "SERIAL PRIMARY KEY" if self.use_postgres else "INTEGER PRIMARY KEY AUTOINCREMENT"
        with self._cursor() as cur:
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS users (
                    id {id_col},
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    experience_level TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS matches (
                    id {id_col},
                    user_id INTEGER NOT NULL REFERENCES users(id),
                    experience_level TEXT NOT NULL,
                    agent_name TEXT NOT NULL,
                    human_points INTEGER NOT NULL,
                    ai_points INTEGER NOT NULL,
                    outcome TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

    def register_user(self, username: str, password: str, experience_level: str):
        username = username.strip()
        if len(username) < 3:
            return False, "Lo username deve avere almeno 3 caratteri."
        if len(password) < 4:
            return False, "La password deve avere almeno 4 caratteri."
        p = self._ph()
        integrity_errors = (sqlite3.IntegrityError,) + ((psycopg2.IntegrityError,) if psycopg2 else ())
        try:
            with self._cursor() as cur:
                cur.execute(
                    f"INSERT INTO users (username, password_hash, experience_level) VALUES ({p}, {p}, {p})",
                    (username, hash_password(password), experience_level),
                )
            return True, "Registrazione completata!"
        except integrity_errors:
            return False, "Username già registrato. Scegline un altro o accedi."

    def authenticate(self, username: str, password: str):
        p = self._ph()
        with self._cursor() as cur:
            cur.execute(
                f"SELECT id, username, password_hash, experience_level FROM users WHERE username = {p}",
                (username.strip(),),
            )
            row = cur.fetchone()
        if row and verify_password(password, row[2]):
            return {"id": row[0], "username": row[1], "experience_level": row[3]}
        return None

    def record_match(self, user_id: int, experience_level: str, agent_name: str,
                     human_points: int, ai_points: int):
        if human_points > ai_points:
            outcome = "human_win"
        elif ai_points > human_points:
            outcome = "ai_win"
        else:
            outcome = "draw"
        p = self._ph()
        with self._cursor() as cur:
            cur.execute(
                f"""INSERT INTO matches
                    (user_id, experience_level, agent_name, human_points, ai_points, outcome)
                    VALUES ({p}, {p}, {p}, {p}, {p}, {p})""",
                (user_id, experience_level, agent_name, human_points, ai_points, outcome),
            )

    def get_user_matches_df(self, user_id: int) -> pd.DataFrame:
        p = self._ph()
        with self._cursor() as cur:
            cur.execute(
                f"SELECT agent_name, human_points, ai_points, outcome, created_at "
                f"FROM matches WHERE user_id = {p} ORDER BY id DESC",
                (user_id,),
            )
            rows = cur.fetchall()
        return pd.DataFrame(rows, columns=["agent_name", "human_points", "ai_points", "outcome", "created_at"])

    def get_all_matches_df(self) -> pd.DataFrame:
        with self._cursor() as cur:
            cur.execute(
                "SELECT experience_level, agent_name, human_points, ai_points, outcome FROM matches"
            )
            rows = cur.fetchall()
        return pd.DataFrame(rows, columns=["experience_level", "agent_name", "human_points", "ai_points", "outcome"])


class StatsDB:
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._init_tables()

    def _conn(self):
        return sqlite3.connect(self.db_path, check_same_thread=False)

    def _init_tables(self):
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    experience_level TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS matches (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    experience_level TEXT NOT NULL,
                    agent_name TEXT NOT NULL,
                    human_points INTEGER NOT NULL,
                    ai_points INTEGER NOT NULL,
                    outcome TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users (id)
                )
            """)

    def register_user(self, username: str, password: str, experience_level: str):
        username = username.strip()
        if len(username) < 3:
            return False, "Lo username deve avere almeno 3 caratteri."
        if len(password) < 4:
            return False, "La password deve avere almeno 4 caratteri."
        try:
            with self._conn() as conn:
                conn.execute(
                    "INSERT INTO users (username, password_hash, experience_level) VALUES (?, ?, ?)",
                    (username, hash_password(password), experience_level),
                )
            return True, "Registrazione completata!"
        except sqlite3.IntegrityError:
            return False, "Username già registrato. Scegline un altro o accedi."

    def authenticate(self, username: str, password: str):
        with self._conn() as conn:
            row = conn.execute(
                "SELECT id, username, password_hash, experience_level FROM users WHERE username = ?",
                (username.strip(),),
            ).fetchone()
        if row and verify_password(password, row[2]):
            return {"id": row[0], "username": row[1], "experience_level": row[3]}
        return None

    def record_match(self, user_id: int, experience_level: str, agent_name: str,
                     human_points: int, ai_points: int):
        if human_points > ai_points:
            outcome = "human_win"
        elif ai_points > human_points:
            outcome = "ai_win"
        else:
            outcome = "draw"
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO matches
                   (user_id, experience_level, agent_name, human_points, ai_points, outcome)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (user_id, experience_level, agent_name, human_points, ai_points, outcome),
            )

    def get_user_matches_df(self, user_id: int) -> pd.DataFrame:
        with self._conn() as conn:
            return pd.read_sql_query(
                "SELECT agent_name, human_points, ai_points, outcome, created_at "
                "FROM matches WHERE user_id = ? ORDER BY id DESC",
                conn,
                params=(user_id,),
            )

    def get_all_matches_df(self) -> pd.DataFrame:
        with self._conn() as conn:
            return pd.read_sql_query(
                "SELECT experience_level, agent_name, human_points, ai_points, outcome FROM matches",
                conn,
            )


# ===========================================================================
#  CARTE SVG STILE TREVIGIANO (ORIGINALI, FORMATO STRETTO ~1:2)
# ===========================================================================

def card_points(card: str) -> int:
    return VALORI[card.split("_")[0]][0]


def card_label(card: str) -> str:
    rank, suit = card.split("_")
    return f"{rank} di {suit} ({card_points(card)} pt)"


def suit_svg(suit: str, size: int = 22, angle: int = 0) -> str:
    rot = f' transform="rotate({angle} 32 32)"' if angle else ""
    if suit == "Danari":
        return (
            f'<svg width="{size}" height="{size}" viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg">'
            '<circle cx="32" cy="32" r="27" fill="#fbbf24" stroke="#92400e" stroke-width="3"/>'
            '<circle cx="32" cy="32" r="20" fill="#fef3c7" stroke="#b45309" stroke-width="1.8"/>'
            '<polygon points="32,12 36,26 50,22 39,32 50,42 36,38 32,52 28,38 14,42 25,32 14,22 28,26" '
            'fill="#d97706" stroke="#78350f" stroke-width="1.3"/>'
            '<circle cx="32" cy="32" r="4.5" fill="#fef3c7" stroke="#78350f" stroke-width="1.5"/></svg>'
        )
    if suit == "Coppe":
        return (
            f'<svg width="{size}" height="{size}" viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg">'
            '<path d="M13,11 H51 C49,25 44,37 32,39 C20,37 15,25 13,11 Z" fill="#dc2626" stroke="#7f1d1d" stroke-width="2.5"/>'
            '<ellipse cx="32" cy="11" rx="19" ry="4" fill="#fbbf24" stroke="#7f1d1d" stroke-width="2"/>'
            '<path d="M27,39 H37 L35,51 H29 Z" fill="#fbbf24" stroke="#7f1d1d" stroke-width="1.8"/>'
            '<path d="M18,51 H46 L49,57 H15 Z" fill="#f59e0b" stroke="#7f1d1d" stroke-width="2"/></svg>'
        )
    if suit == "Spade":
        # Spada lunga diritta stile veneto/trevigiano
        return (
            f'<svg width="{size}" height="{size}" viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg">'
            f'<g{rot}>'
            '<polygon points="32,4 36,15 35,44 29,44 28,15" fill="#93c5fd" stroke="#1e3a8a" stroke-width="2"/>'
            '<line x1="32" y1="8" x2="32" y2="43" stroke="#eff6ff" stroke-width="1.5"/>'
            '<path d="M18,44 H46" stroke="#d97706" stroke-width="4" stroke-linecap="round"/>'
            '<rect x="29.5" y="45" width="5" height="10" fill="#78350f"/>'
            '<circle cx="32" cy="58" r="3.5" fill="#fbbf24" stroke="#78350f" stroke-width="1.5"/>'
            '</g></svg>'
        )
    # Bastoni: bastone diritto cilindrico con fasce ornamentali
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg">'
        f'<g{rot}>'
        '<rect x="27" y="6" width="10" height="52" rx="4" fill="#a16207" stroke="#451a03" stroke-width="2.2"/>'
        '<path d="M27,18 L37,22 M27,30 L37,34 M27,42 L37,46" stroke="#15803d" stroke-width="3.5"/>'
        '<line x1="30" y1="10" x2="30" y2="54" stroke="#fde68a" stroke-width="1.2" opacity="0.6"/>'
        '</g></svg>'
    )


def render_center_art(rank: str, suit: str, color: str) -> str:
    if rank in RANK_COUNT:
        n = RANK_COUNT[rank]
        # Per Spade/Bastoni su numeri pari usiamo inclinazione incrociata stile trevigiano
        if suit in ("Spade", "Bastoni") and n in (2, 4, 6):
            pairs = n // 2
            rows_html = ""
            sz = 26 if n <= 4 else 22
            for _ in range(pairs):
                rows_html += (
                    f'<div style="display:flex;justify-content:center;gap:2px;margin:-4px 0;">'
                    f'{suit_svg(suit, sz, 28)}{suit_svg(suit, sz, -28)}</div>'
                )
            return f'<div style="display:flex;flex-direction:column;justify-content:center;align-items:center;min-height:112px;">{rows_html}</div>'

        cols = 2 if n >= 4 else 1
        sz = 19 if n >= 6 else (22 if n >= 4 else 25)
        icons = "".join(f"<div>{suit_svg(suit, sz)}</div>" for _ in range(n))
        return (
            f'<div style="display:grid;grid-template-columns:repeat({cols},auto);'
            f'justify-content:center;align-items:center;gap:3px 8px;min-height:112px;">{icons}</div>'
        )

    if rank == "Asso":
        return (
            f'<div style="display:flex;flex-direction:column;align-items:center;justify-content:center;min-height:112px;">'
            f'{suit_svg(suit, 52)}'
            f'<div style="margin-top:6px;padding:1px 8px;border:1px solid {color};border-radius:4px;'
            f'font-size:9px;font-weight:800;letter-spacing:1.2px;color:{color};background:#ffffffcc;">ASSO</div></div>'
        )

    badge = "RE" if rank == "Re" else ("CAVALLO" if rank == "Cavallo" else "FANTE")
    emblem = "♛" if rank == "Re" else ("♞" if rank == "Cavallo" else "⚔")
    return (
        f'<div style="display:flex;flex-direction:column;align-items:center;justify-content:center;min-height:112px;'
        f'border:1px solid {color}44;border-radius:6px;padding:6px 4px;width:82%;margin:0 auto;background:#ffffffbb;">'
        f'<div style="font-size:20px;line-height:1;color:{color};">{emblem}</div>'
        f'<div style="margin:5px 0;">{suit_svg(suit, 30)}</div>'
        f'<div style="font-size:9px;font-weight:800;letter-spacing:0.9px;color:{color};">{badge}</div></div>'
    )


def render_card_html(card: str, seme_briscola: str, subtitle: str = "") -> str:
    rank, suit = card.split("_")
    pts = card_points(card)
    sc = SUIT_COLORS[suit]
    short = RANK_SHORT[rank]
    is_trump = suit == seme_briscola

    border = f"2.5px solid {sc['primary']}" if is_trump else "1.5px solid #94a3b8"
    shadow = f"0 4px 12px {sc['primary']}33" if is_trump else "0 3px 8px rgba(15,23,42,0.10)"
    trump_tag = (
        f'<div style="font-size:9px;font-weight:800;color:#fff;background:{sc["primary"]};'
        f'border-radius:999px;padding:1px 7px;display:inline-block;margin-top:3px;">BRISCOLA</div>'
        if is_trump else '<div style="height:18px;"></div>'
    )
    sub_html = f'<div style="font-size:11px;color:#64748b;font-weight:600;margin-bottom:4px;text-align:center;">{subtitle}</div>' if subtitle else ""

    return (
        f'{sub_html}'
        f'<div style="max-width:112px;margin:0 auto;background:{sc["bg"]};border:{border};border-radius:8px;padding:5px;box-shadow:{shadow};">'
        f'<div style="border:1px solid {sc["primary"]}88;border-radius:5px;padding:5px 4px;'
        f'min-height:196px;display:flex;flex-direction:column;justify-content:space-between;background:#fffdf6;">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;font-weight:800;color:{sc["primary"]};font-size:12px;">'
        f'<span>{short}</span><span>{suit_svg(suit, 13)}</span></div>'
        f'{render_center_art(rank, suit, sc["primary"])}'
        f'<div style="display:flex;justify-content:space-between;align-items:center;font-weight:800;color:{sc["primary"]};font-size:12px;">'
        f'<span>{suit_svg(suit, 13)}</span><span>{short}</span></div>'
        f'</div>'
        f'<div style="text-align:center;margin-top:4px;">'
        f'<div style="font-size:11px;font-weight:700;color:#1e293b;">{rank} di {suit}</div>'
        f'<div style="font-size:10px;color:#64748b;">{pts} punti</div>'
        f'{trump_tag}</div></div>'
    )


def render_back_html(n_cards: int) -> str:
    backs = "".join(
        '<div style="width:36px;height:74px;border-radius:5px;border:1.5px solid #f8fafc;'
        'background:repeating-linear-gradient(45deg,#1e3a8a,#1e3a8a 4px,#1d4ed8 4px,#1d4ed8 8px);'
        'box-shadow:0 2px 5px rgba(0,0,0,0.22);display:inline-block;margin:0 -7px;"></div>'
        for _ in range(n_cards)
    ) or '<span style="color:#64748b;">—</span>'
    return (
        f'<div style="font-size:11px;color:#64748b;font-weight:600;margin-bottom:4px;text-align:center;">Mano dell\'IA</div>'
        f'<div style="max-width:128px;margin:0 auto;min-height:228px;display:flex;flex-direction:column;'
        f'align-items:center;justify-content:center;border:1.5px solid #cbd5e1;border-radius:8px;background:#f8fafc;padding:10px;">'
        f'<div style="display:flex;justify-content:center;align-items:center;">{backs}</div>'
        f'<div style="font-size:12px;color:#475569;margin-top:14px;font-weight:600;">{n_cards} carte</div></div>'
    )


# ===========================================================================
#  MOTORE DI GIOCO
# ===========================================================================

def build_agent(agent_key: str, seme_briscola: str):
    if agent_key == "symbolic":
        return BriscolaLogic(seme_briscola)
    if agent_key == "mlp":
        return NeuroLogicEngine(seme_briscola, os.path.join("models", "briscola_mlp_best.pt"))
    return SeqNeuroLogicEngine(seme_briscola, os.path.join("models", "briscola_transformer_v2_best.pt"))


def ai_play_lead():
    game = st.session_state.game
    ai_kb = st.session_state.ai_kb
    if hasattr(ai_kb, "aggiorna_punteggi"):
        ai_kb.aggiorna_punteggi(game.opponent_points, game.player_points, sono_di_mano=True)
    m_ai = ai_kb.get_best_move(game.opponent_hand, None, len(game.deck), deck_reale=game.deck)
    game.opponent_hand.remove(m_ai)
    ai_kb.ia_plays_card(m_ai)
    st.session_state.ai_lead_card = m_ai


def init_game(agent_label: str, starter_mode: str):
    game = BriscolaGame()
    ai_kb = build_agent(AGENTS[agent_label], game.seme_briscola)

    if hasattr(ai_kb, "reset_history"):
        ai_kb.reset_history()
    for c in game.opponent_hand:
        ai_kb.add_my_card(c)
    ai_kb.set_briscola_card(game.briscola_card)

    if starter_mode == "Umano":
        leader = 1
    elif starter_mode == "IA":
        leader = 2
    else:
        leader = random.choice([1, 2])

    st.session_state.game = game
    st.session_state.ai_kb = ai_kb
    st.session_state.agent_label = agent_label
    st.session_state.leader = leader
    st.session_state.ai_lead_card = None
    st.session_state.last_trick = None
    st.session_state.trick_log = []
    st.session_state.game_over = False
    st.session_state.match_saved = False

    if leader == 2:
        ai_play_lead()


def play_human_card(human_card: str, db: StatsDB):
    game = st.session_state.game
    ai_kb = st.session_state.ai_kb
    leader = st.session_state.leader

    if leader == 1:
        m_u = human_card
        game.player_hand.remove(m_u)
        ai_kb.opponent_plays_card(m_u)

        if hasattr(ai_kb, "aggiorna_punteggi"):
            ai_kb.aggiorna_punteggi(game.opponent_points, game.player_points, sono_di_mano=False)
        m_ia = ai_kb.get_best_move(game.opponent_hand, m_u, len(game.deck), deck_reale=game.deck)
        game.opponent_hand.remove(m_ia)
        ai_kb.ia_plays_card(m_ia)

        esito = game.evaluate_turn(m_u, m_ia)
        punti = game.get_card_points(m_u) + game.get_card_points(m_ia)
        ai_kb.analyze_opponent_move(m_u, m_ia, 1, punti)
        human_won = (esito == 1)
    else:
        m_ia = st.session_state.ai_lead_card
        m_u = human_card
        game.player_hand.remove(m_u)
        ai_kb.opponent_plays_card(m_u)

        esito = game.evaluate_turn(m_ia, m_u)
        punti = game.get_card_points(m_ia) + game.get_card_points(m_u)
        ai_kb.analyze_opponent_move(m_u, m_ia, 2, punti)
        human_won = (esito == 2)
        st.session_state.ai_lead_card = None

    if human_won:
        game.player_points += punti
        new_leader = 1
        winner_label = "Hai vinto la mano"
    else:
        game.opponent_points += punti
        new_leader = 2
        winner_label = "L'IA vince la mano"

    st.session_state.leader = new_leader
    st.session_state.last_trick = {
        "human": m_u, "ai": m_ia, "points": punti,
        "winner": winner_label, "human_won": human_won,
    }
    st.session_state.trick_log.append(
        f"Mano {len(st.session_state.trick_log) + 1}: Tu `{m_u}` vs IA `{m_ia}` → **{winner_label}** (+{punti} pt)"
    )

    if len(game.deck) > 0:
        if len(game.deck) == 2:
            ai_kb.track_last_card(new_leader)
        if new_leader == 1:
            u, a = game.deck.pop(0), game.deck.pop(0)
        else:
            a, u = game.deck.pop(0), game.deck.pop(0)
        game.player_hand.append(u)
        game.opponent_hand.append(a)
        ai_kb.add_my_card(a)
        ai_kb.reset_behavioral_knowledge()

    if len(game.player_hand) == 0:
        st.session_state.game_over = True
        if not st.session_state.match_saved and st.session_state.get("user"):
            u_info = st.session_state.user
            db.record_match(
                user_id=u_info["id"],
                experience_level=u_info["experience_level"],
                agent_name=st.session_state.agent_label,
                human_points=game.player_points,
                ai_points=game.opponent_points,
            )
            st.session_state.match_saved = True
    elif new_leader == 2:
        ai_play_lead()


# ===========================================================================
#  SCHERMATA LOGIN / REGISTRAZIONE
# ===========================================================================

def render_auth_screen(db: StatsDB):
    st.title("🃏 Briscola Neuro-Simbolica")
    st.write("Accedi o registrati per giocare contro gli agenti IA e salvare le tue statistiche.")

    tab_login, tab_reg = st.tabs(["Accedi", "Registrati"])

    with tab_login:
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Entra", type="primary", use_container_width=True)
        if submitted:
            user = db.authenticate(username, password)
            if user:
                st.session_state.user = user
                st.rerun()
            else:
                st.error("Username o password non validi.")

    with tab_reg:
        with st.form("register_form"):
            new_user = st.text_input("Scegli uno Username (min. 3 caratteri)")
            new_pass = st.text_input("Scegli una Password (min. 4 caratteri)", type="password")
            exp_level = st.selectbox(
                "Qual è il tuo livello di esperienza a Briscola?",
                EXPERIENCE_LEVELS,
                index=1,
            )
            reg_sub = st.form_submit_button("Crea account", type="primary", use_container_width=True)
        if reg_sub:
            ok, msg = db.register_user(new_user, new_pass, exp_level)
            if ok:
                st.session_state.user = db.authenticate(new_user, new_pass)
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)


# ===========================================================================
#  STATISTICHE PERSONALI & GLOBALI
# ===========================================================================

def _summarize_ai_stats(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    grouped = (
        df.groupby(group_cols, dropna=False)
        .agg(
            Partite=("outcome", "count"),
            Vittorie_IA=("outcome", lambda s: int((s == "ai_win").sum())),
            Pareggi=("outcome", lambda s: int((s == "draw").sum())),
            Sconfitte_IA=("outcome", lambda s: int((s == "human_win").sum())),
            Punti_Medi_IA=("ai_points", "mean"),
        )
        .reset_index()
    )
    grouped["Winrate_IA_%"] = (grouped["Vittorie_IA"] / grouped["Partite"] * 100).round(1)
    grouped["Punti_Medi_IA"] = grouped["Punti_Medi_IA"].round(1)
    return grouped


def render_stats_tab(db: StatsDB, user: dict):
    st.subheader(f"👤 Le tue statistiche ({user['username']} — {user['experience_level']})")
    udf = db.get_user_matches_df(user["id"])

    if udf.empty:
        st.info("Non hai ancora completato nessuna partita.")
    else:
        tot = len(udf)
        wins = int((udf["outcome"] == "human_win").sum())
        draws = int((udf["outcome"] == "draw").sum())
        losses = int((udf["outcome"] == "ai_win").sum())
        wr = wins / tot * 100

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Partite", tot)
        c2.metric("Tuo Winrate", f"{wr:.1f}%")
        c3.metric("V / P / S", f"{wins} / {draws} / {losses}")
        c4.metric("Tuoi Punti Medi", f"{udf['human_points'].mean():.1f}")

        by_agent = (
            udf.groupby("agent_name")
            .agg(
                Partite=("outcome", "count"),
                Vittorie=("outcome", lambda s: int((s == "human_win").sum())),
                Pareggi=("outcome", lambda s: int((s == "draw").sum())),
                Sconfitte=("outcome", lambda s: int((s == "ai_win").sum())),
                Tuoi_Punti_Medi=("human_points", "mean"),
            )
            .reset_index()
        )
        by_agent["Tuo_Winrate_%"] = (by_agent["Vittorie"] / by_agent["Partite"] * 100).round(1)
        by_agent["Tuoi_Punti_Medi"] = by_agent["Tuoi_Punti_Medi"].round(1)
        st.dataframe(by_agent, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("🌍 Winrate Storico Globale dell'IA contro Umani")

    adf = db.get_all_matches_df()
    if adf.empty:
        st.info("Nessuna partita globale registrata finora.")
        return

    tot_g = len(adf)
    ai_w = int((adf["outcome"] == "ai_win").sum())
    g_draws = int((adf["outcome"] == "draw").sum())
    g1, g2, g3 = st.columns(3)
    g1.metric("Partite Globali", tot_g)
    g2.metric("Winrate Totale IA", f"{ai_w / tot_g * 100:.1f}%")
    g3.metric("Pareggi Globali", g_draws)

    st.markdown("**Winrate dell'IA per agente (Totale)**")
    st.dataframe(_summarize_ai_stats(adf, ["agent_name"]), use_container_width=True, hide_index=True)

    st.markdown("**Winrate dell'IA per livello di esperienza umano**")
    st.dataframe(_summarize_ai_stats(adf, ["experience_level"]), use_container_width=True, hide_index=True)

    st.markdown("**Dettaglio per agente e livello di esperienza**")
    st.dataframe(
        _summarize_ai_stats(adf, ["agent_name", "experience_level"]),
        use_container_width=True,
        hide_index=True,
    )


# ===========================================================================
#  MAIN APP
# ===========================================================================

st.set_page_config(page_title="Briscola Neuro-Simbolica", page_icon="🃏", layout="centered")
@st.cache_resource
def get_db() -> StatsDB:
    return StatsDB(db_url=_get_database_url())

db = get_db()

if "user" not in st.session_state or st.session_state.user is None:
    render_auth_screen(db)
    st.stop()

user = st.session_state.user

with st.sidebar:
    st.markdown(f"**Giocatore:** {user['username']}")
    st.caption(f"Livello: {user['experience_level']}")
    if st.button("Esci", use_container_width=True):
        st.session_state.user = None
        for k in ("game", "ai_kb", "ai_lead_card", "last_trick", "trick_log", "game_over", "match_saved"):
            st.session_state.pop(k, None)
        st.rerun()

    st.divider()
    st.header("Impostazioni partita")
    selected_agent = st.selectbox("Avversario IA", list(AGENTS.keys()), index=0)
    starter_mode = st.radio("Chi inizia?", ["Umano", "IA", "Casuale"], index=0, horizontal=True)
    if st.button("🔄 Nuova Partita", use_container_width=True, type="primary"):
        init_game(selected_agent, starter_mode)
        st.rerun()

if "game" not in st.session_state:
    init_game(selected_agent, starter_mode)

st.title("🃏 Briscola Neuro-Simbolica")
tab_play, tab_stats = st.tabs(["🎮 Partita", "📊 Statistiche"])

with tab_play:
    game = st.session_state.game

    col_s1, col_s2, col_s3 = st.columns(3)
    col_s1.metric("Tuoi Punti", game.player_points)
    col_s2.metric("Punti IA", game.opponent_points)
    col_s3.metric("Carte nel Mazzo", len(game.deck))
    st.caption(f"Avversario attivo: **{st.session_state.agent_label}**")

    if st.session_state.last_trick:
        lt = st.session_state.last_trick
        msg = (
            f"Ultima mano — Tu: **{card_label(lt['human'])}** | "
            f"IA: **{card_label(lt['ai'])}** → **{lt['winner']} (+{lt['points']} pt)**"
        )
        st.success(msg) if lt["human_won"] else st.warning(msg)

    st.divider()

    col_t1, col_t2, col_t3 = st.columns(3)
    with col_t1:
        st.markdown(render_card_html(game.briscola_card, game.seme_briscola, subtitle="Briscola in tavola"), unsafe_allow_html=True)
    with col_t2:
        if st.session_state.ai_lead_card:
            st.markdown(render_card_html(st.session_state.ai_lead_card, game.seme_briscola, subtitle="L'IA ha giocato"), unsafe_allow_html=True)
        else:
            st.markdown(
                '<div style="font-size:11px;color:#64748b;font-weight:600;margin-bottom:4px;text-align:center;">Tavolo</div>'
                '<div style="max-width:112px;margin:0 auto;min-height:228px;border:1.5px dashed #cbd5e1;border-radius:8px;'
                'display:flex;align-items:center;justify-content:center;text-align:center;color:#64748b;padding:10px;font-size:12px;">'
                'Tocca a te aprire la mano</div>',
                unsafe_allow_html=True,
            )
    with col_t3:
        st.markdown(render_back_html(len(game.opponent_hand)), unsafe_allow_html=True)

    st.divider()

    if st.session_state.game_over:
        if game.player_points > game.opponent_points:
            st.balloons()
            st.success(f"🎉 Hai vinto! Risultato finale: **{game.player_points} - {game.opponent_points}**")
        elif game.player_points < game.opponent_points:
            st.error(f"🤖 L'IA ha vinto! Risultato finale: **{game.player_points} - {game.opponent_points}**")
        else:
            st.info(f"🤝 Pareggio perfetto! **{game.player_points} - {game.opponent_points}**")

        if st.button("Gioca un'altra partita", type="primary"):
            init_game(selected_agent, starter_mode)
            st.rerun()
    else:
        prompt = "L'IA è di mano: scegli con quale carta rispondere" if st.session_state.ai_lead_card else "Sei di mano: scegli una carta da giocare"
        st.subheader(prompt)

        cols = st.columns(len(game.player_hand))
        for idx, card in enumerate(game.player_hand):
            with cols[idx]:
                st.markdown(render_card_html(card, game.seme_briscola), unsafe_allow_html=True)
                if st.button("Gioca", key=f"play_{idx}_{card}", use_container_width=True):
                    play_human_card(card, db)
                    st.rerun()

    if st.session_state.trick_log:
        with st.expander(f"Storico mani ({len(st.session_state.trick_log)})"):
            for line in reversed(st.session_state.trick_log):
                st.markdown(f"- {line}")

with tab_stats:
    render_stats_tab(db, user)