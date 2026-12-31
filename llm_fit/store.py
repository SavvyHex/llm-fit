"""SQLite results store: one row per benchmark run."""

from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Iterable, Optional

SCHEMA_VERSION = 1

DEFAULT_DB = os.path.join(".llm-fit", "results.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id         TEXT    NOT NULL UNIQUE,
    created_at     TEXT    NOT NULL,
    tool           TEXT    NOT NULL,   -- llama-bench | llama-server | synthetic
    tool_version   TEXT,

    hardware_class TEXT    NOT NULL,
    device_model   TEXT,
    cpu_model      TEXT,
    physical_cores INTEGER,
    logical_cores  INTEGER,
    total_ram_gb   REAL,
    gpu            TEXT,
    gpu_vram_gb    REAL,
    os_name        TEXT,

    model_name     TEXT    NOT NULL,
    params_b       REAL,
    quant          TEXT    NOT NULL,
    file_size_gb   REAL,

    context_len    INTEGER NOT NULL,
    threads        INTEGER,
    gpu_layers     INTEGER,

    pp_tok_s       REAL,               -- prompt processing, tokens/s
    tg_tok_s       REAL,               -- token generation, tokens/s
    ram_peak_gb    REAL,
    wall_time_s    REAL,

    synthetic      INTEGER NOT NULL DEFAULT 0,
    notes          TEXT
);

CREATE INDEX IF NOT EXISTS idx_runs_class   ON runs(hardware_class);
CREATE INDEX IF NOT EXISTS idx_runs_model   ON runs(model_name, quant);
CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_at);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


@dataclass
class RunResult:
    hardware_class: str
    cpu_model: str
    physical_cores: int
    logical_cores: int
    total_ram_gb: float
    model_name: str
    quant: str
    context_len: int
    tool: str
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    )
    run_id: str = ""
    tool_version: Optional[str] = None
    device_model: Optional[str] = None
    gpu: Optional[str] = None
    gpu_vram_gb: Optional[float] = None
    os_name: Optional[str] = None
    params_b: Optional[float] = None
    file_size_gb: Optional[float] = None
    threads: Optional[int] = None
    gpu_layers: Optional[int] = None
    pp_tok_s: Optional[float] = None
    tg_tok_s: Optional[float] = None
    ram_peak_gb: Optional[float] = None
    wall_time_s: Optional[float] = None
    synthetic: bool = False
    notes: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.run_id:
            self.run_id = make_run_id(self)

    def to_row(self) -> dict:
        row = asdict(self)
        row["synthetic"] = 1 if self.synthetic else 0
        return row


def make_run_id(run: "RunResult") -> str:
    """Deterministic-ish id so re-running an identical config is traceable."""
    stamp = run.created_at.replace("-", "").replace(":", "").replace("+0000", "Z")
    stem = f"{run.hardware_class}-{run.model_name}-{run.quant}-{run.context_len}"
    return f"{stamp}-{stem}"[:180]


def connect(path: str = DEFAULT_DB) -> sqlite3.Connection:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    init_schema(conn)
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(_SCHEMA)
    conn.execute(
        "INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)",
        (str(SCHEMA_VERSION),),
    )
    conn.commit()


COLUMNS = [
    "run_id", "created_at", "tool", "tool_version", "hardware_class", "device_model",
    "cpu_model", "physical_cores", "logical_cores", "total_ram_gb", "gpu", "gpu_vram_gb",
    "os_name", "model_name", "params_b", "quant", "file_size_gb", "context_len",
    "threads", "gpu_layers", "pp_tok_s", "tg_tok_s", "ram_peak_gb", "wall_time_s",
    "synthetic", "notes",
]


def insert_run(conn: sqlite3.Connection, run: RunResult) -> str:
    row = run.to_row()
    placeholders = ", ".join(f":{name}" for name in COLUMNS)
    conn.execute(
        f"INSERT OR REPLACE INTO runs ({', '.join(COLUMNS)}) VALUES ({placeholders})",
        {name: row[name] for name in COLUMNS},
    )
    conn.commit()
    return run.run_id


def insert_many(conn: sqlite3.Connection, runs: Iterable[RunResult]) -> int:
    count = 0
    for run in runs:
        insert_run(conn, run)
        count += 1
    return count


def all_runs(conn: sqlite3.Connection, hardware_class: Optional[str] = None) -> list[dict]:
    sql = "SELECT * FROM runs"
    params: tuple = ()
    if hardware_class:
        sql += " WHERE hardware_class = ?"
        params = (hardware_class,)
    sql += " ORDER BY hardware_class, params_b DESC, tg_tok_s DESC"
    return [dict(row) for row in conn.execute(sql, params)]


def classes(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        "SELECT hardware_class, COUNT(*) AS n FROM runs GROUP BY hardware_class ORDER BY hardware_class"
    )
    return [row["hardware_class"] for row in rows]


def count(conn: sqlite3.Connection) -> int:
    return int(conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0])


def export_json(conn: sqlite3.Connection, path: str) -> int:
    # Drop the sqlite rowid: it is an artefact of local storage, not part of a run.
    runs = [{key: value for key, value in row.items() if key != "id"} for row in all_runs(conn)]
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"schema_version": SCHEMA_VERSION, "runs": runs}, handle, indent=2)
        handle.write("\n")
    return len(runs)


def import_json(conn: sqlite3.Connection, path: str) -> int:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    rows = payload["runs"] if isinstance(payload, dict) else payload
    count = 0
    for row in rows:
        data = {name: row.get(name) for name in COLUMNS}
        data["synthetic"] = 1 if row.get("synthetic") else 0
        if not data["run_id"]:
            raise ValueError("imported row is missing run_id")
        placeholders = ", ".join(f":{name}" for name in COLUMNS)
        conn.execute(
            f"INSERT OR REPLACE INTO runs ({', '.join(COLUMNS)}) VALUES ({placeholders})", data
        )
        count += 1
    conn.commit()
    return count
