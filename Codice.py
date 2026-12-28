import math
import os
from pathlib import Path
import shutil
import sqlite3
import threading
import time

import chess
import chess.engine
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
except ImportError:  # Permette l'esecuzione locale su SQLite se psycopg2 non è installato
    psycopg2 = None
    RealDictCursor = None

BASE_DIR = Path(__file__).resolve().parent
DB_POSIZIONI_PATH = BASE_DIR / "posizioni_statiche.sqlite"
DB_STATISTICHE_PATH = BASE_DIR / "statistiche_posizioni.sqlite"
DB_GIOCATORI_PATH = BASE_DIR / "giocatori.sqlite"
DATABASE_URL = (os.environ.get("DATABASE_URL") or "").strip()
USA_POSTGRES = bool(DATABASE_URL)

STOCKFISH_PATH = (
    os.environ.get("STOCKFISH_PATH")
    or shutil.which("stockfish")
    or "/usr/games/stockfish"
)

ELO_INIZIALE = 1200
ELO_PUZZLE_DEFAULT = 1500
MAX_DEPTH_ANALISI = int(os.environ.get("MAX_DEPTH_ANALISI", "12"))
SOGLIA_MIN_CP_GIOCATORE = -200.0  # -2.00 pedoni per chi risolve il problema
DEPTH_FILTRO_POSIZIONE = int(os.environ.get("DEPTH_FILTRO_POSIZIONE", "6"))
MAX_TENTATIVI_FILTRO = int(os.environ.get("MAX_TENTATIVI_FILTRO", "10"))
STOCKFISH_LIMIT_SEC = float(os.environ.get("STOCKFISH_LIMIT_SEC", "1.5"))
ELIMINA_POSIZIONI_SFAVOREVOLI = (
    os.environ.get("ELIMINA_POSIZIONI_SFAVOREVOLI", "0").strip().lower() in ("1", "true", "yes")
)

app = Flask(__name__)
CORS(app)


@app.get("/")
def serve_index():
    return send_from_directory(BASE_DIR, "index.html")


@app.get("/ChessPieces/<path:filename>")
def serve_chess_pieces(filename: str):
    return send_from_directory(BASE_DIR / "ChessPieces", filename)


def _ph(n: int = 1) -> str:
    tok = "%s" if USA_POSTGRES else "?"
    return ", ".join(tok for _ in range(n))


def _q(sql: str) -> str:
    return sql.replace("?", "%s") if USA_POSTGRES else sql


def get_conn_posizioni() -> sqlite3.Connection:
    uri = f"{DB_POSIZIONI_PATH.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def get_conn_pg():
    if psycopg2 is None:
        raise RuntimeError(
            "DATABASE_URL è impostata ma psycopg2 non è installato. Aggiungi 'psycopg2-binary' a requirements.txt."
        )
    return psycopg2.connect(DATABASE_URL, cursor_factory=RealDictCursor)


def get_conn_statistiche():
    if USA_POSTGRES:
        return get_conn_pg()
    conn = sqlite3.connect(str(DB_STATISTICHE_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def get_conn_giocatori():
    if USA_POSTGRES:
        return get_conn_pg()
    conn = sqlite3.connect(str(DB_GIOCATORI_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db_statistiche() -> None:
    conn = get_conn_statistiche()
    try:
        if USA_POSTGRES:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS statistiche_posizioni (
                        id_problema TEXT PRIMARY KEY,
                        elo INTEGER NOT NULL DEFAULT 1500,
                        attempts INTEGER NOT NULL DEFAULT 0,
                        successes INTEGER NOT NULL DEFAULT 0,
                        somma_elo_giocatori INTEGER NOT NULL DEFAULT 0
                    )
                    """
                )
        else:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS statistiche_posizioni (
                    id_problema TEXT PRIMARY KEY,
                    elo INTEGER NOT NULL DEFAULT 1500,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    successes INTEGER NOT NULL DEFAULT 0,
                    somma_elo_giocatori INTEGER NOT NULL DEFAULT 0
                )
                """
            )
        conn.commit()
    finally:
        conn.close()


def init_db_giocatori() -> None:
    conn = get_conn_giocatori()
    try:
        if USA_POSTGRES:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS giocatori (
                        id SERIAL PRIMARY KEY,
                        nome TEXT NOT NULL UNIQUE,
                        password TEXT NOT NULL,
                        elo INTEGER NOT NULL DEFAULT 1200,
                        mosse_valutate INTEGER NOT NULL DEFAULT 0
                    )
                    """
                )
                cur.execute(
                    """
                    ALTER TABLE giocatori
                    ADD COLUMN IF NOT EXISTS mosse_valutate INTEGER NOT NULL DEFAULT 0
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS problemi_giocatore (
                        nome_giocatore TEXT NOT NULL,
                        chiave_problema TEXT NOT NULL,
                        risolto INTEGER NOT NULL DEFAULT 0,
                        PRIMARY KEY (nome_giocatore, chiave_problema)
                    )
                    """
                )
        else:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS giocatori (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    nome TEXT NOT NULL UNIQUE,
                    password TEXT NOT NULL,
                    elo INTEGER NOT NULL DEFAULT 1200,
                    mosse_valutate INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            colonne = [
                row["name"] for row in conn.execute("PRAGMA table_info(giocatori)").fetchall()
            ]
            if "mosse_valutate" not in colonne:
                conn.execute(
                    "ALTER TABLE giocatori ADD COLUMN mosse_valutate INTEGER NOT NULL DEFAULT 0"
                )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS problemi_giocatore (
                    nome_giocatore TEXT NOT NULL,
                    chiave_problema TEXT NOT NULL,
                    risolto INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (nome_giocatore, chiave_problema)
                )
                """
            )
        conn.commit()
    finally:
        conn.close()


def _fetch_one(conn, sql: str, params: tuple = ()):
    query = _q(sql)
    if USA_POSTGRES:
        with conn.cursor() as cur:
            cur.execute(query, params)
            return cur.fetchone()
    return conn.execute(query, params).fetchone()


def _fetch_all(conn, sql: str, params: tuple = ()):
    query = _q(sql)
    if USA_POSTGRES:
        with conn.cursor() as cur:
            cur.execute(query, params)
            return cur.fetchall()
    return conn.execute(query, params).fetchall()


def _execute(conn, sql: str, params: tuple = ()) -> None:
    query = _q(sql)
    if USA_POSTGRES:
        with conn.cursor() as cur:
            cur.execute(query, params)
    else:
        conn.execute(query, params)


def cp_da_score(score: chess.engine.Score | None, mate_cp: int = 10000) -> float:
    if score is None:
        return 0.0
    if score.is_mate():
        matto = score.mate()
        if matto is None:
            return 0.0
        return float(mate_cp if matto > 0 else -mate_cp)
    val = score.score()
    return float(val) if val is not None else 0.0


def formatta_valutazione(score: chess.engine.Score | None) -> str:
    if score is None:
        return "0.00"
    if score.is_mate():
        matto = score.mate()
        if matto is None:
            return "Matto"
        return f"M{matto}" if matto > 0 else f"-M{abs(matto)}"
    val = score.score()
    if val is None:
        return "0.00"
    pedoni = val / 100.0
    return f"{pedoni:+.2f}"


def formatta_mossa_con_numero(board: chess.Board, mossa: chess.Move) -> str:
    san = board.san(mossa)
    num = board.fullmove_number
    if board.turn == chess.WHITE:
        return f"{num}. {san}"
    return f"{num}... {san}"


def calcola_win_pct(centipawns: float) -> float:
    esponente = math.exp(-0.00368208 * centipawns)
    return 50.0 + 50.0 * ((2.0 / (1.0 + esponente)) - 1.0)


def classifica_mossa(calo_win_pct: float, is_best_move: bool) -> str:
    if is_best_move or calo_win_pct <= 0.1:
        return "Mossa migliore"
    if calo_win_pct < 6.0:
        return "Mossa buona"
    if calo_win_pct < 15.0:
        return "Imprecisione"
    if calo_win_pct < 30.0:
        return "Errore"
    return "Blunder"


def fattore_k_giocatore(mosse_valutate: int) -> int:
    if mosse_valutate < 10:
        return 64
    return 32


def fattore_k_puzzle(attempts_attuali: int) -> int:
    if attempts_attuali < 10:
        return 48
    if attempts_attuali < 30:
        return 24
    return 16


def calcola_nuovo_elo(
    elo_giocatore: int, elo_puzzle: int, punteggio_risultato: float, k: int
) -> int:
    atteso = 1.0 / (1.0 + math.pow(10.0, (elo_puzzle - elo_giocatore) / 400.0))
    nuovo = elo_giocatore + k * (punteggio_risultato - atteso)
    return max(100, int(round(nuovo)))


def calcola_nuovo_elo_puzzle(
    elo_puzzle: int, elo_giocatore: int, punteggio_giocatore: float, attempts_attuali: int
) -> int:
    risultato_puzzle = 1.0 - punteggio_giocatore
    atteso_puzzle = 1.0 / (1.0 + math.pow(10.0, (elo_giocatore - elo_puzzle) / 400.0))
    k_puz = fattore_k_puzzle(attempts_attuali)
    nuovo_puz = elo_puzzle + k_puz * (risultato_puzzle - atteso_puzzle)
    return max(100, int(round(nuovo_puz)))


def mosse_candidate_posizione_attuale(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    limite: chess.engine.Limit,
    multipv: int = 3,
) -> list[dict]:
    if board.is_game_over():
        return []
    righe = engine.analyse(board, limite, multipv=multipv)
    if not isinstance(righe, list):
        righe = [righe]
    risultato = []
    for info in righe:
        pv = info.get("pv") or []
        if not pv:
            continue
        m = pv[0]
        score_abs = info["score"].white()
        risultato.append({
            "san": formatta_mossa_con_numero(board, m),
            "uci": m.uci(),
            "eval": formatta_valutazione(score_abs),
            "cp_white": round(cp_da_score(score_abs), 1),
        })
    return risultato


def posizione_accettabile_per_giocatore(
    engine: chess.engine.SimpleEngine, fen: str
) -> tuple[bool, str | None]:
    """
    Stockfish fa la prima mossa dal FEN; il giocatore fa la seconda (colore opposto a board.turn).
    Ritorna (True, None) se la valutazione dal punto di vista del giocatore è >= -2.00 pedoni.
    Ritorna (False, motivo) se è < -2.00 pedoni oppure se il FEN non è valido.
    """
    try:
        board = chess.Board(fen)
    except ValueError:
        return False, "FEN non valido"

    colore_giocatore = not board.turn
    info = engine.analyse(board, chess.engine.Limit(depth=DEPTH_FILTRO_POSIZIONE))
    cp_giocatore = cp_da_score(info["score"].pov(colore_giocatore))

    if cp_giocatore < SOGLIA_MIN_CP_GIOCATORE:
        return False, f"Valutazione per il giocatore troppo bassa ({cp_giocatore / 100.0:+.2f})"
    return True, None


def elimina_posizione_db(_conn, _riga: dict) -> None:
    # Il database delle posizioni statiche viene aperto in sola lettura e non viene modificato.
    return


class AnalisiInCorso:
    def __init__(self, fen: str, max_depth: int = MAX_DEPTH_ANALISI):
        self.fen = fen
        self.max_depth = max_depth
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.completata = False
        self.errore: str | None = None
        self.payload: dict = {}
        self.thread = threading.Thread(target=self._esegui, daemon=True)
        self.thread.start()

    def ferma(self) -> None:
        self.stop_event.set()

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "completata": self.completata,
                "errore": self.errore,
                **self.payload,
            }

    def _esegui(self) -> None:
        if not os.path.exists(STOCKFISH_PATH):
            with self.lock:
                self.errore = f"Stockfish non trovato in '{STOCKFISH_PATH}'"
                self.completata = True
            return

        try:
            board = chess.Board(self.fen)
        except ValueError:
            with self.lock:
                self.errore = "FEN non valido"
                self.completata = True
            return

        turno_attuale = "w" if board.turn == chess.WHITE else "b"
        with self.lock:
            self.payload = {
                "fen": self.fen,
                "depth": 0,
                "max_depth": self.max_depth,
                "valutazione_attuale": "0.00",
                "cp_attuale_white": 0.0,
                "mossa_migliore_san": "-",
                "mossa_migliore_uci": "-",
                "turno_attuale": turno_attuale,
                "mosse_candidate": [],
            }

        try:
            with chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH) as engine:
                step = max(2, min(4, self.max_depth))
                depths = list(range(8, self.max_depth + 1, step))
                if not depths:
                    depths = [self.max_depth]
                elif depths[-1] != self.max_depth:
                    depths.append(self.max_depth)

                for idx, depth in enumerate(depths):
                    if self.stop_event.is_set():
                        break
                    limite = chess.engine.Limit(depth=depth)
                    info = engine.analyse(board, limite)
                    if self.stop_event.is_set():
                        break

                    score_white = info["score"].white()
                    cp_white = cp_da_score(score_white)

                    mossa_migliore_san = "-"
                    mossa_migliore_uci = "-"
                    pv = info.get("pv") or []
                    if pv:
                        mossa_migliore = pv[0]
                        mossa_migliore_uci = mossa_migliore.uci()
                        mossa_migliore_san = formatta_mossa_con_numero(board, mossa_migliore)

                    cand = (
                        mosse_candidate_posizione_attuale(
                            engine, board, chess.engine.Limit(depth=min(depth, 12)), multipv=3
                        )
                        if idx == len(depths) - 1
                        else []
                    )
                    if self.stop_event.is_set():
                        break

                    with self.lock:
                        self.payload = {
                            "fen": self.fen,
                            "depth": depth,
                            "max_depth": self.max_depth,
                            "valutazione_attuale": formatta_valutazione(score_white),
                            "cp_attuale_white": round(cp_white, 1),
                            "mossa_migliore_san": mossa_migliore_san,
                            "mossa_migliore_uci": mossa_migliore_uci,
                            "turno_attuale": turno_attuale,
                            "mosse_candidate": cand,
                        }
                    time.sleep(0.25)
        except Exception as exc:
            with self.lock:
                self.errore = str(exc)
        finally:
            with self.lock:
                self.completata = True


_analisi_lock = threading.Lock()
_analisi_attive: dict[str, AnalisiInCorso] = {}


def avvia_o_recupera_analisi(fen: str) -> AnalisiInCorso:
    with _analisi_lock:
        esistente = _analisi_attive.get(fen)
        if esistente is not None and (not esistente.completata or esistente.payload):
            return esistente
        if len(_analisi_attive) >= 6:
            vecchie_chiavi = list(_analisi_attive.keys())[:-5]
            for k in vecchie_chiavi:
                _analisi_attive[k].ferma()
                del _analisi_attive[k]
        nuova = AnalisiInCorso(fen, max_depth=MAX_DEPTH_ANALISI)
        _analisi_attive[fen] = nuova
        return nuova


@app.post("/api/registrati")
def registrati():
    dati = request.get_json(silent=True) or {}
    nome = (dati.get("nome") or "").strip()
    password = (dati.get("password") or "").strip()

    if not nome or not password:
        return jsonify({"errore": "Inserisci sia nome che password."}), 400

    conn = get_conn_giocatori()
    try:
        esistente = _fetch_one(conn, "SELECT id FROM giocatori WHERE nome = ?", (nome,))
        if esistente:
            return jsonify({"errore": "Questo nome giocatore esiste già."}), 409

        _execute(
            conn,
            "INSERT INTO giocatori (nome, password, elo, mosse_valutate) VALUES (?, ?, ?, 0)",
            (nome, password, ELO_INIZIALE),
        )
        conn.commit()
        return jsonify({
            "nome": nome,
            "elo": ELO_INIZIALE,
            "mosse_valutate": 0,
            "messaggio": "Account creato con successo.",
        }), 201
    finally:
        conn.close()


@app.post("/api/login")
def login():
    dati = request.get_json(silent=True) or {}
    nome = (dati.get("nome") or "").strip()
    password = (dati.get("password") or "").strip()

    if not nome or not password:
        return jsonify({"errore": "Inserisci sia nome che password."}), 400

    conn = get_conn_giocatori()
    try:
        riga = _fetch_one(
            conn,
            "SELECT nome, password, elo, mosse_valutate FROM giocatori WHERE nome = ?",
            (nome,),
        )

        if riga is None or riga["password"] != password:
            return jsonify({"errore": "Nome o password non corretti."}), 401

        return jsonify({
            "nome": riga["nome"],
            "elo": riga["elo"],
            "mosse_valutate": riga["mosse_valutate"],
            "messaggio": "Accesso effettuato.",
        })
    finally:
        conn.close()


def _leggi_statistiche_mappa(conn_s, ids: list[str]) -> dict[str, dict]:
    if not ids:
        return {}
    placeholders = _ph(len(ids))
    righe = _fetch_all(
        conn_s,
        f"""
        SELECT id_problema, elo, attempts, successes, somma_elo_giocatori
        FROM statistiche_posizioni
        WHERE id_problema IN ({placeholders})
        """,
        tuple(ids),
    )
    return {str(r["id_problema"]): dict(r) for r in righe}


def _combina_posizione_con_stats(riga_p: sqlite3.Row, stats: dict | None) -> dict:
    s = stats or {}
    return {
        "fen": riga_p["fen"],
        "site": riga_p["site"],
        "move_number": riga_p["move_number"],
        "id_problema": riga_p["id_problema"],
        "elo": int(s["elo"]) if s.get("elo") is not None else ELO_PUZZLE_DEFAULT,
        "attempts": int(s.get("attempts") or 0),
        "successes": int(s.get("successes") or 0),
        "somma_elo_giocatori": int(s.get("somma_elo_giocatori") or 0),
    }


def _pesca_riga_posizione(
    conn_p: sqlite3.Connection,
    conn_s,
    id_problema: str | None,
    elo_target: int | None,
    elo_rif: int | None = None,
    diff_min: int | None = None,
    diff_max: int | None = None,
) -> dict | None:
    if id_problema:
        riga_p = conn_p.execute(
            """
            SELECT fen, site, move_number, id_problema
            FROM posizioni
            WHERE id_problema = ?
            """,
            (id_problema,),
        ).fetchone()
        if riga_p is None:
            return None
        stats_map = _leggi_statistiche_mappa(conn_s, [str(riga_p["id_problema"])])
        return _combina_posizione_con_stats(riga_p, stats_map.get(str(riga_p["id_problema"])))

    if diff_min is not None or diff_max is not None:
        base = elo_rif if elo_rif is not None else ELO_INIZIALE
        d_min = diff_min if diff_min is not None else -500
        d_max = diff_max if diff_max is not None else 500
        if d_min > d_max:
            d_min, d_max = d_max, d_min
        elo_low = max(0, base + d_min)
        elo_high = max(elo_low, base + d_max)

        righe_s = _fetch_all(
            conn_s,
            """
            SELECT id_problema, elo, attempts, successes, somma_elo_giocatori
            FROM statistiche_posizioni
            WHERE elo BETWEEN ? AND ?
            ORDER BY RANDOM()
            LIMIT 40
            """,
            (elo_low, elo_high),
        )
        for rs in righe_s:
            riga_p = conn_p.execute(
                """
                SELECT fen, site, move_number, id_problema
                FROM posizioni
                WHERE id_problema = ?
                """,
                (rs["id_problema"],),
            ).fetchone()
            if riga_p is not None:
                return _combina_posizione_con_stats(riga_p, dict(rs))

        if elo_low <= ELO_PUZZLE_DEFAULT <= elo_high:
            righe_p = conn_p.execute(
                """
                SELECT fen, site, move_number, id_problema
                FROM posizioni
                ORDER BY RANDOM()
                LIMIT 25
                """
            ).fetchall()
            if righe_p:
                ids = [str(r["id_problema"]) for r in righe_p if r["id_problema"] is not None]
                stats_map = _leggi_statistiche_mappa(conn_s, ids)
                for rp in righe_p:
                    s = stats_map.get(str(rp["id_problema"]))
                    elo_eff = int(s["elo"]) if (s and s.get("elo") is not None) else ELO_PUZZLE_DEFAULT
                    if elo_low <= elo_eff <= elo_high:
                        return _combina_posizione_con_stats(rp, s)

    if elo_target is not None:
        righe_s = _fetch_all(
            conn_s,
            """
            SELECT id_problema, elo, attempts, successes, somma_elo_giocatori
            FROM statistiche_posizioni
            WHERE elo >= ?
            ORDER BY elo ASC, RANDOM()
            LIMIT 25
            """,
            (elo_target,),
        )
        for rs in righe_s:
            riga_p = conn_p.execute(
                """
                SELECT fen, site, move_number, id_problema
                FROM posizioni
                WHERE id_problema = ?
                """,
                (rs["id_problema"],),
            ).fetchone()
            if riga_p is not None:
                return _combina_posizione_con_stats(riga_p, dict(rs))

    riga_p = conn_p.execute(
        """
        SELECT fen, site, move_number, id_problema
        FROM posizioni
        ORDER BY RANDOM()
        LIMIT 1
        """
    ).fetchone()
    if riga_p is None:
        return None
    stats_map = _leggi_statistiche_mappa(conn_s, [str(riga_p["id_problema"])])
    return _combina_posizione_con_stats(riga_p, stats_map.get(str(riga_p["id_problema"])))


@app.get("/api/posizione")
def get_posizione():
    id_problema = request.args.get("id")
    elo_target = request.args.get("elo", type=int)
    elo_rif = request.args.get("elo_rif", type=int)
    if elo_rif is None:
        elo_rif = request.args.get("elo_giocatore", type=int)
    diff_min = request.args.get("diff_min", type=int)
    diff_max = request.args.get("diff_max", type=int)

    if not os.path.exists(STOCKFISH_PATH):
        return jsonify({"errore": f"Stockfish non trovato in '{STOCKFISH_PATH}'"}), 500

    conn_p = get_conn_posizioni()
    conn_s = get_conn_statistiche()
    try:
        with chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH) as engine:
            for _ in range(MAX_TENTATIVI_FILTRO):
                riga = _pesca_riga_posizione(
                    conn_p,
                    conn_s,
                    id_problema,
                    elo_target,
                    elo_rif=elo_rif,
                    diff_min=diff_min,
                    diff_max=diff_max,
                )
                if riga is None:
                    return jsonify({"errore": "Posizione non trovata"}), 404

                ok, _motivo = posizione_accettabile_per_giocatore(engine, riga["fen"])
                if ok:
                    return jsonify(riga)

                elimina_posizione_db(conn_p, riga)
                if id_problema:
                    return jsonify({
                        "errore": "Posizione sfavorevole (< -2.00) per il giocatore."
                    }), 404

        return jsonify({"errore": "Nessuna posizione valida trovata nei tentativi disponibili"}), 404
    finally:
        conn_p.close()
        conn_s.close()


@app.post("/api/mossa-iniziale-stockfish")
def mossa_iniziale_stockfish():
    dati = request.get_json(silent=True) or {}
    fen = (dati.get("fen") or "").strip()
    if not fen:
        return jsonify({"errore": "Serve 'fen'"}), 400
    if not os.path.exists(STOCKFISH_PATH):
        return jsonify({"errore": f"Stockfish non trovato in '{STOCKFISH_PATH}'"}), 500

    try:
        board = chess.Board(fen)
    except ValueError:
        return jsonify({"errore": "FEN non valido"}), 400

    fen_prima = board.fen()
    numero_mossa = board.fullmove_number
    colore_mossa = "w" if board.turn == chess.WHITE else "b"

    if board.is_game_over():
        return jsonify({
            "fen_prima": fen_prima,
            "mossa_san": None,
            "mossa_uci": None,
            "numero_mossa": numero_mossa,
            "colore_mossa": colore_mossa,
            "fen_dopo": board.fen(),
        })

    with chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH) as engine:
        res = engine.play(board, chess.engine.Limit(depth=10))
        mossa_san = None
        mossa_uci = None
        if res.move is not None and res.move in board.legal_moves:
            mossa_san = board.san(res.move)
            mossa_uci = res.move.uci()
            board.push(res.move)

    return jsonify({
        "fen_prima": fen_prima,
        "mossa_san": mossa_san,
        "mossa_uci": mossa_uci,
        "numero_mossa": numero_mossa,
        "colore_mossa": colore_mossa,
        "fen_dopo": board.fen(),
    })


@app.get("/api/stato-analisi")
def stato_analisi():
    fen = (request.args.get("fen") or "").strip()
    if not fen:
        return jsonify({"errore": "Serve 'fen'"}), 400
    try:
        chess.Board(fen)
    except ValueError:
        return jsonify({"errore": "FEN non valido"}), 400

    analisi = avvia_o_recupera_analisi(fen)
    snap = analisi.snapshot()
    if snap.get("errore"):
        return jsonify({"errore": snap["errore"]}), 500
    return jsonify(snap)


@app.post("/api/analizza-posizione")
def analizza_posizione():
    dati = request.get_json(silent=True) or {}
    fen = (dati.get("fen") or "").strip()
    if not fen:
        return jsonify({"errore": "Serve 'fen'"}), 400
    try:
        chess.Board(fen)
    except ValueError:
        return jsonify({"errore": "FEN non valido"}), 400

    analisi = avvia_o_recupera_analisi(fen)
    snap = analisi.snapshot()
    if snap.get("errore"):
        return jsonify({"errore": snap["errore"]}), 500
    return jsonify(snap)


@app.post("/api/valuta-mossa")
def valuta_mossa():
    dati = request.get_json(silent=True) or {}
    fen_prima = (dati.get("fen") or "").strip()
    mossa_uci = (dati.get("mossa") or "").strip()
    nome_giocatore = (dati.get("nome_giocatore") or "").strip()
    elo_puzzle = dati.get("elo_puzzle")
    id_problema = dati.get("id_problema")
    chiave_problema = (dati.get("chiave_problema") or "").strip()
    is_prima_mossa = bool(dati.get("is_prima_mossa", True))
    gioca_risposta_sf = bool(dati.get("gioca_risposta_sf", False))

    if not fen_prima or not mossa_uci:
        return jsonify({"errore": "Servono 'fen' e 'mossa' (es. e2e4 o g1f3)"}), 400

    if not os.path.exists(STOCKFISH_PATH):
        return jsonify({"errore": f"Stockfish non trovato in '{STOCKFISH_PATH}'"}), 500

    try:
        board_prima = chess.Board(fen_prima)
    except ValueError:
        return jsonify({"errore": "FEN non valido"}), 400

    try:
        mossa = chess.Move.from_uci(mossa_uci)
    except ValueError:
        return jsonify({"errore": f"Formato mossa non valido: {mossa_uci}"}), 400

    if mossa not in board_prima.legal_moves:
        return jsonify({"errore": f"Mossa illegale: {mossa_uci}"}), 400

    colore_giocatore = board_prima.turn
    numero_mossa_giocata = board_prima.fullmove_number
    mossa_migliore_san = None
    mossa_migliore_uci = None

    risposta_sf_san = None
    risposta_sf_uci = None
    risposta_sf_from = None
    risposta_sf_to = None

    with chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH) as engine:
        limite = chess.engine.Limit(depth=12)

        info_prima = engine.analyse(board_prima, limite)
        score_prima_pov = info_prima["score"].pov(colore_giocatore)
        cp_prima_pov = cp_da_score(score_prima_pov)
        win_prima = calcola_win_pct(cp_prima_pov)

        pv = info_prima.get("pv") or []
        if pv:
            mossa_migliore = pv[0]
            mossa_migliore_uci = mossa_migliore.uci()
            mossa_migliore_san = formatta_mossa_con_numero(board_prima, mossa_migliore)

        mossa_san = board_prima.san(mossa)
        board_dopo = board_prima.copy()
        board_dopo.push(mossa)
        fen_dopo_mossa = board_dopo.fen()

        info_dopo = engine.analyse(board_dopo, limite)
        score_dopo_white = info_dopo["score"].white()
        cp_dopo_white = cp_da_score(score_dopo_white)
        score_dopo_pov = info_dopo["score"].pov(colore_giocatore)
        cp_dopo_pov = cp_da_score(score_dopo_pov)
        win_dopo = calcola_win_pct(cp_dopo_pov)

        mosse_candidate = mosse_candidate_posizione_attuale(
            engine, board_dopo, chess.engine.Limit(depth=10), multipv=3
        )
        turno_attuale = "w" if board_dopo.turn == chess.WHITE else "b"

        if gioca_risposta_sf and not board_dopo.is_game_over():
            risultato_sf = engine.play(board_dopo, chess.engine.Limit(depth=10))
            if risultato_sf.move is not None and risultato_sf.move in board_dopo.legal_moves:
                mossa_sf = risultato_sf.move
                risposta_sf_san = board_dopo.san(mossa_sf)
                risposta_sf_uci = mossa_sf.uci()
                risposta_sf_from = chess.square_name(mossa_sf.from_square)
                risposta_sf_to = chess.square_name(mossa_sf.to_square)
                board_dopo.push(mossa_sf)

    avvia_o_recupera_analisi(fen_dopo_mossa)

    calo_win_pct = max(0.0, win_prima - win_dopo)
    is_best = mossa_migliore_uci is not None and mossa.uci() == mossa_migliore_uci
    categoria = classifica_mossa(calo_win_pct, is_best)

    puzzle_risolto = is_prima_mossa and (categoria in ("Mossa migliore", "Mossa buona"))
    punteggio = 1.0 if puzzle_risolto else 0.0

    nuovo_elo_giocatore = None
    nuove_mosse_valutate = None
    k_usato = None
    elo_aggiornato = False
    nuovo_elo_puzzle = None

    gia_valutato = False
    gia_risolto = False
    elo_attuale_giocatore = None

    if nome_giocatore:
        conn_g = get_conn_giocatori()
        try:
            riga_g = _fetch_one(
                conn_g,
                "SELECT elo, mosse_valutate FROM giocatori WHERE nome = ?",
                (nome_giocatore,),
            )
            if riga_g is not None:
                elo_attuale_giocatore = int(riga_g["elo"])

            if chiave_problema:
                gia_fatto = _fetch_one(
                    conn_g,
                    """
                    SELECT risolto FROM problemi_giocatore
                    WHERE nome_giocatore = ? AND chiave_problema = ?
                    """,
                    (nome_giocatore, chiave_problema),
                )

                gia_valutato = gia_fatto is not None
                gia_risolto = bool(gia_fatto and gia_fatto["risolto"])

                if (
                    elo_attuale_giocatore is not None
                    and is_prima_mossa
                    and not gia_valutato
                    and not gia_risolto
                ):
                    mosse_attuali = int(riga_g["mosse_valutate"] or 0)
                    k_usato = fattore_k_giocatore(mosse_attuali)

                    if elo_puzzle is not None:
                        try:
                            elo_p = int(elo_puzzle)
                            nuovo_elo_giocatore = calcola_nuovo_elo(
                                elo_attuale_giocatore, elo_p, punteggio, k_usato
                            )
                            nuove_mosse_valutate = mosse_attuali + 1
                            _execute(
                                conn_g,
                                "UPDATE giocatori SET elo = ?, mosse_valutate = ? WHERE nome = ?",
                                (
                                    nuovo_elo_giocatore,
                                    nuove_mosse_valutate,
                                    nome_giocatore,
                                ),
                            )
                            elo_aggiornato = True
                        except (TypeError, ValueError):
                            pass

                stato_risolto = 1 if (gia_risolto or puzzle_risolto) else 0
                if USA_POSTGRES:
                    _execute(
                        conn_g,
                        """
                        INSERT INTO problemi_giocatore (nome_giocatore, chiave_problema, risolto)
                        VALUES (%s, %s, %s)
                        ON CONFLICT(nome_giocatore, chiave_problema)
                        DO UPDATE SET risolto = GREATEST(problemi_giocatore.risolto, EXCLUDED.risolto)
                        """,
                        (nome_giocatore, chiave_problema, stato_risolto),
                    )
                else:
                    _execute(
                        conn_g,
                        """
                        INSERT INTO problemi_giocatore (nome_giocatore, chiave_problema, risolto)
                        VALUES (?, ?, ?)
                        ON CONFLICT(nome_giocatore, chiave_problema)
                        DO UPDATE SET risolto = MAX(problemi_giocatore.risolto, excluded.risolto)
                        """,
                        (nome_giocatore, chiave_problema, stato_risolto),
                    )
                conn_g.commit()
        finally:
            conn_g.close()

    if (
        elo_attuale_giocatore is not None
        and is_prima_mossa
        and not gia_valutato
        and not gia_risolto
        and (id_problema is not None or fen_prima)
    ):
        conn_p = get_conn_posizioni()
        conn_s = get_conn_statistiche()
        try:
            id_risolto = str(id_problema) if id_problema is not None else None
            if id_risolto is None and fen_prima:
                riga_p = conn_p.execute(
                    """
                    SELECT id_problema
                    FROM posizioni
                    WHERE fen = ?
                    LIMIT 1
                    """,
                    (fen_prima,),
                ).fetchone()
                if riga_p is not None and riga_p["id_problema"] is not None:
                    id_risolto = str(riga_p["id_problema"])

            if id_risolto is not None:
                riga_s = _fetch_one(
                    conn_s,
                    """
                    SELECT elo, attempts, successes, somma_elo_giocatori
                    FROM statistiche_posizioni
                    WHERE id_problema = ?
                    """,
                    (id_risolto,),
                )

                elo_p_att = (
                    int(riga_s["elo"])
                    if riga_s is not None and riga_s["elo"] is not None
                    else ELO_PUZZLE_DEFAULT
                )
                att_att = int(riga_s["attempts"] or 0) if riga_s is not None else 0
                succ_att = int(riga_s["successes"] or 0) if riga_s is not None else 0
                somma_elo_att = (
                    int(riga_s["somma_elo_giocatori"] or 0)
                    if riga_s is not None
                    else 0
                )

                nuovo_elo_puzzle = calcola_nuovo_elo_puzzle(
                    elo_p_att, elo_attuale_giocatore, punteggio, att_att
                )
                nuovi_attempts = att_att + 1
                nuovi_successes = succ_att + (1 if puzzle_risolto else 0)
                nuova_somma_elo = somma_elo_att + elo_attuale_giocatore

                if USA_POSTGRES:
                    _execute(
                        conn_s,
                        """
                        INSERT INTO statistiche_posizioni (
                            id_problema, elo, attempts, successes, somma_elo_giocatori
                        )
                        VALUES (%s, %s, %s, %s, %s)
                        ON CONFLICT(id_problema) DO UPDATE SET
                            elo = EXCLUDED.elo,
                            attempts = EXCLUDED.attempts,
                            successes = EXCLUDED.successes,
                            somma_elo_giocatori = EXCLUDED.somma_elo_giocatori
                        """,
                        (
                            id_risolto,
                            nuovo_elo_puzzle,
                            nuovi_attempts,
                            nuovi_successes,
                            nuova_somma_elo,
                        ),
                    )
                else:
                    _execute(
                        conn_s,
                        """
                        INSERT INTO statistiche_posizioni (
                            id_problema, elo, attempts, successes, somma_elo_giocatori
                        )
                        VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(id_problema) DO UPDATE SET
                            elo = EXCLUDED.elo,
                            attempts = EXCLUDED.attempts,
                            successes = EXCLUDED.successes,
                            somma_elo_giocatori = EXCLUDED.somma_elo_giocatori
                        """,
                        (
                            id_risolto,
                            nuovo_elo_puzzle,
                            nuovi_attempts,
                            nuovi_successes,
                            nuova_somma_elo,
                        ),
                    )
                conn_s.commit()
        finally:
            conn_p.close()
            conn_s.close()

    return jsonify({
        "fen_prima": fen_prima,
        "fen_dopo_mossa": fen_dopo_mossa,
        "mossa_san": mossa_san,
        "mossa_uci": mossa.uci(),
        "numero_mossa": numero_mossa_giocata,
        "colore_mossa": "w" if colore_giocatore == chess.WHITE else "b",
        "valutazione_attuale": formatta_valutazione(score_dopo_white),
        "cp_attuale_white": round(cp_dopo_white, 1),
        "calo_win_pct": round(calo_win_pct, 2),
        "classificazione": categoria,
        "mossa_migliore_san": mossa_migliore_san or "-",
        "mossa_migliore_uci": mossa_migliore_uci or "-",
        "risposta_stockfish_san": risposta_sf_san,
        "risposta_stockfish_uci": risposta_sf_uci,
        "risposta_stockfish_from": risposta_sf_from,
        "risposta_stockfish_to": risposta_sf_to,
        "fen_dopo_stockfish": board_dopo.fen(),
        "turno_attuale": turno_attuale,
        "mosse_candidate": mosse_candidate,
        "is_prima_mossa": is_prima_mossa,
        "puzzle_risolto": puzzle_risolto,
        "elo_aggiornato": elo_aggiornato,
        "nuovo_elo_giocatore": nuovo_elo_giocatore,
        "nuovo_elo_puzzle": nuovo_elo_puzzle,
        "mosse_valutate": nuove_mosse_valutate,
        "k_usato": k_usato,
    })


@app.get("/health")
def health():
    return jsonify({
        "status": "ok",
        "database": "postgres" if USA_POSTGRES else "sqlite",
        "stockfish_trovato": os.path.exists(STOCKFISH_PATH),
        "stockfish_path": STOCKFISH_PATH,
    })


init_db_statistiche()
init_db_giocatori()

if __name__ == "__main__":
    porta = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=porta, threaded=True)