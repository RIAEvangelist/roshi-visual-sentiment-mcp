"""Local SQLite FTS5 Vault for Roshi's Visual Sentiment MCP.

Stores:
  - `sessions`: named monitoring or media-analysis sessions (with tags, notes, source, summary stats)
  - `samples`: timestamped `roshi.sentiment.v1` numeric affect telemetry (ephemeral frames; optional snapshot path)
  - `watch_rules`: configurable emotion / valence / derived-state triggers with cooldowns & actions
  - `watch_events`: fired alerts & Agent Board / Speech dispatch history
  - `vault_fts`: SQLite FTS5 virtual table indexing sessions, annotations, and watch events
  - Verified SHA-256 exports (JSON, CSV, Markdown session reports).
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any

from . import CANONICAL_EMOTIONS, SCHEMA_VERSION, SERVICE_ID
from .config import ensure_private_dir, get_default_exports_dir, get_default_vault_dir
from .schema import utc_now_iso

_SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'webcam',
    source_path TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active',
    tags_json TEXT NOT NULL DEFAULT '[]',
    notes TEXT NOT NULL DEFAULT '',
    started_at TEXT NOT NULL,
    ended_at TEXT NOT NULL DEFAULT '',
    sample_count INTEGER NOT NULL DEFAULT 0,
    dominant_emotion TEXT NOT NULL DEFAULT 'neutral',
    mean_valence REAL NOT NULL DEFAULT 0.0,
    mean_arousal REAL NOT NULL DEFAULT 0.25,
    summary_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS samples (
    sample_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL DEFAULT '',
    timestamp_utc TEXT NOT NULL,
    start_ms INTEGER,
    end_ms INTEGER,
    window_ms INTEGER NOT NULL DEFAULT 250,
    subject_id TEXT NOT NULL DEFAULT 'face-1',
    subject_label TEXT NOT NULL DEFAULT '',
    dominant_emotion TEXT NOT NULL DEFAULT 'neutral',
    confidence REAL NOT NULL DEFAULT 0.0,
    valence REAL NOT NULL DEFAULT 0.0,
    arousal REAL NOT NULL DEFAULT 0.25,
    dominance REAL NOT NULL DEFAULT 0.5,
    sentiment_polarity TEXT NOT NULL DEFAULT 'neutral',
    emotions_json TEXT NOT NULL DEFAULT '{}',
    derived_json TEXT NOT NULL DEFAULT '{}',
    signals_json TEXT NOT NULL DEFAULT '{}',
    snapshot_path TEXT NOT NULL DEFAULT '',
    envelope_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_samples_session_ts ON samples(session_id, timestamp_utc);
CREATE INDEX IF NOT EXISTS idx_samples_ts ON samples(timestamp_utc);
CREATE INDEX IF NOT EXISTS idx_samples_dom ON samples(dominant_emotion);

CREATE TABLE IF NOT EXISTS watch_rules (
    rule_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    metric TEXT NOT NULL DEFAULT 'emotion',
    target TEXT NOT NULL DEFAULT 'angry',
    operator TEXT NOT NULL DEFAULT '>=',
    threshold REAL NOT NULL DEFAULT 0.65,
    min_duration_seconds REAL NOT NULL DEFAULT 3.0,
    cooldown_seconds REAL NOT NULL DEFAULT 60.0,
    actions_json TEXT NOT NULL DEFAULT '["agent_board"]',
    agent_board_channel TEXT NOT NULL DEFAULT 'announcements',
    agent_board_topic TEXT NOT NULL DEFAULT 'sentiment.visual.alert',
    speech_message TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    last_triggered_at TEXT NOT NULL DEFAULT '',
    trigger_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS watch_events (
    event_id TEXT PRIMARY KEY,
    rule_id TEXT NOT NULL,
    rule_name TEXT NOT NULL,
    session_id TEXT NOT NULL DEFAULT '',
    timestamp_utc TEXT NOT NULL,
    subject_id TEXT NOT NULL DEFAULT 'face-1',
    metric TEXT NOT NULL,
    target TEXT NOT NULL,
    observed_value REAL NOT NULL,
    threshold REAL NOT NULL,
    summary TEXT NOT NULL,
    actions_taken_json TEXT NOT NULL DEFAULT '[]',
    envelope_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_watch_events_ts ON watch_events(timestamp_utc);

CREATE VIRTUAL TABLE IF NOT EXISTS vault_fts USING fts5(
    entity_type,
    entity_id,
    title,
    body,
    tags,
    timestamp_utc
);
"""


DEFAULT_WATCH_RULES: tuple[dict[str, Any], ...] = (
    {
        "rule_id": "rule-frustration-check",
        "name": "Sustained Frustration / Stress",
        "enabled": True,
        "metric": "derived",
        "target": "stressed",
        "operator": ">=",
        "threshold": 0.68,
        "min_duration_seconds": 6.0,
        "cooldown_seconds": 300.0,
        "actions": ["agent_board"],
        "agent_board_channel": "announcements",
        "agent_board_topic": "sentiment.visual.alert",
        "speech_message": "Notice: sustained visual stress detected — good moment for a quick breath.",
    },
    {
        "rule_id": "rule-fatigue-check",
        "name": "Visual Fatigue / Eye Strain",
        "enabled": True,
        "metric": "derived",
        "target": "fatigued",
        "operator": ">=",
        "threshold": 0.72,
        "min_duration_seconds": 10.0,
        "cooldown_seconds": 600.0,
        "actions": ["agent_board"],
        "agent_board_channel": "announcements",
        "agent_board_topic": "sentiment.visual.alert",
        "speech_message": "Visual fatigue signals are elevated — consider a short screen break.",
    },
    {
        "rule_id": "rule-confusion-cue",
        "name": "Confusion / Brow Furrow Cue",
        "enabled": False,
        "metric": "derived",
        "target": "confused",
        "operator": ">=",
        "threshold": 0.65,
        "min_duration_seconds": 4.0,
        "cooldown_seconds": 180.0,
        "actions": ["agent_board"],
        "agent_board_channel": "announcements",
        "agent_board_topic": "sentiment.visual.shift",
        "speech_message": "",
    },
)


class SentimentVault:
    """Thread-safe local SQLite FTS5 vault for sessions, affect samples, and watch rules."""

    def __init__(self, vault_dir: Path | None = None, *, seed_defaults: bool = True) -> None:
        self.vault_dir = ensure_private_dir(vault_dir or get_default_vault_dir())
        self.db_path = self.vault_dir / "sentiment.db"
        self._lock = threading.RLock()
        self._init_db(seed_defaults=seed_defaults)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self, *, seed_defaults: bool = True) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(_SCHEMA_SQL)
                if seed_defaults:
                    cur = conn.execute("SELECT COUNT(*) FROM watch_rules")
                    if int(cur.fetchone()[0]) == 0:
                        now = utc_now_iso()
                        for r in DEFAULT_WATCH_RULES:
                            conn.execute(
                                """
                                INSERT OR IGNORE INTO watch_rules
                                (rule_id, name, enabled, metric, target, operator, threshold,
                                 min_duration_seconds, cooldown_seconds, actions_json,
                                 agent_board_channel, agent_board_topic, speech_message, created_at)
                                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    r["rule_id"],
                                    r["name"],
                                    1 if r["enabled"] else 0,
                                    r["metric"],
                                    r["target"],
                                    r["operator"],
                                    float(r["threshold"]),
                                    float(r["min_duration_seconds"]),
                                    float(r["cooldown_seconds"]),
                                    json.dumps(r["actions"]),
                                    r["agent_board_channel"],
                                    r["agent_board_topic"],
                                    r["speech_message"],
                                    now,
                                ),
                            )
                conn.commit()
            finally:
                conn.close()

    def _upsert_fts(
        self,
        conn: sqlite3.Connection,
        *,
        entity_type: str,
        entity_id: str,
        title: str,
        body: str,
        tags: str,
        timestamp_utc: str,
    ) -> None:
        conn.execute(
            "DELETE FROM vault_fts WHERE entity_type = ? AND entity_id = ?",
            (entity_type, entity_id),
        )
        conn.execute(
            "INSERT INTO vault_fts (entity_type, entity_id, title, body, tags, timestamp_utc) VALUES (?, ?, ?, ?, ?, ?)",
            (entity_type, entity_id, title, body, tags, timestamp_utc),
        )

    # ── Sessions ──────────────────────────────────────────────────────────────

    def create_session(
        self,
        *,
        name: str = "",
        source: str = "webcam",
        source_path: str = "",
        tags: list[str] | None = None,
        notes: str = "",
        session_id: str | None = None,
    ) -> dict[str, Any]:
        sid = (session_id or f"vsess_{uuid.uuid4().hex[:10]}").strip()
        now = utc_now_iso()
        clean_name = (name or "").strip() or f"Visual Session {now[:16].replace('T', ' ')}"
        clean_tags = [str(t).strip() for t in (tags or []) if str(t).strip()]
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO sessions
                    (session_id, name, source, source_path, status, tags_json, notes, started_at)
                    VALUES (?, ?, ?, ?, 'active', ?, ?, ?)
                    """,
                    (sid, clean_name, source, source_path, json.dumps(clean_tags), notes, now),
                )
                self._upsert_fts(
                    conn,
                    entity_type="session",
                    entity_id=sid,
                    title=clean_name,
                    body=f"{source} {source_path} {notes}".strip(),
                    tags=" ".join(clean_tags),
                    timestamp_utc=now,
                )
                conn.commit()
            finally:
                conn.close()
        return self.get_session(sid) or {}

    def get_session(self, session_id: str, *, include_samples: bool = False, sample_limit: int = 500) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
                if not row:
                    return None
                out = self._row_to_session(row)
                if include_samples:
                    srows = conn.execute(
                        "SELECT * FROM samples WHERE session_id = ? ORDER BY sample_id DESC LIMIT ?",
                        (session_id, int(sample_limit)),
                    ).fetchall()
                    out["samples"] = [self._row_to_sample(r) for r in reversed(srows)]
                return out
            finally:
                conn.close()

    def list_sessions(self, *, limit: int = 40, status: str = "") -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                if status:
                    rows = conn.execute(
                        "SELECT * FROM sessions WHERE status = ? ORDER BY started_at DESC LIMIT ?",
                        (status, int(limit)),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM sessions ORDER BY started_at DESC LIMIT ?",
                        (int(limit),),
                    ).fetchall()
                return [self._row_to_session(r) for r in rows]
            finally:
                conn.close()

    def annotate_session(
        self,
        session_id: str,
        *,
        name: str | None = None,
        notes: str | None = None,
        tags: list[str] | None = None,
    ) -> dict[str, Any] | None:
        cur = self.get_session(session_id)
        if not cur:
            return None
        new_name = cur["name"] if name is None else (name.strip() or cur["name"])
        new_notes = cur["notes"] if notes is None else notes
        new_tags = cur["tags"] if tags is None else [str(t).strip() for t in tags if str(t).strip()]
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "UPDATE sessions SET name = ?, notes = ?, tags_json = ? WHERE session_id = ?",
                    (new_name, new_notes, json.dumps(new_tags), session_id),
                )
                self._upsert_fts(
                    conn,
                    entity_type="session",
                    entity_id=session_id,
                    title=new_name,
                    body=f"{cur['source']} {cur['source_path']} {new_notes}".strip(),
                    tags=" ".join(new_tags),
                    timestamp_utc=cur["started_at"],
                )
                conn.commit()
            finally:
                conn.close()
        return self.get_session(session_id)

    def end_session(self, session_id: str) -> dict[str, Any] | None:
        now = utc_now_iso()
        summary = self._compute_session_summary(session_id)
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    UPDATE sessions
                    SET status = 'completed', ended_at = ?, sample_count = ?,
                        dominant_emotion = ?, mean_valence = ?, mean_arousal = ?, summary_json = ?
                    WHERE session_id = ?
                    """,
                    (
                        now,
                        summary["sample_count"],
                        summary["dominant_emotion"],
                        summary["mean_valence"],
                        summary["mean_arousal"],
                        json.dumps(summary),
                        session_id,
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        return self.get_session(session_id)

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
                conn.execute("DELETE FROM samples WHERE session_id = ?", (session_id,))
                conn.execute("DELETE FROM vault_fts WHERE entity_type = 'session' AND entity_id = ?", (session_id,))
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()

    def _compute_session_summary(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT dominant_emotion, valence, arousal, dominance, derived_json FROM samples WHERE session_id = ?",
                    (session_id,),
                ).fetchall()
            finally:
                conn.close()
        if not rows:
            return {
                "sample_count": 0,
                "dominant_emotion": "neutral",
                "emotion_counts": {e: 0 for e in CANONICAL_EMOTIONS},
                "mean_valence": 0.0,
                "mean_arousal": 0.25,
                "mean_dominance": 0.5,
                "derived_means": {},
            }
        counts = {e: 0 for e in CANONICAL_EMOTIONS}
        vals, aros, doms = [], [], []
        derived_acc: dict[str, list[float]] = {}
        for r in rows:
            de = str(r["dominant_emotion"])
            counts[de] = counts.get(de, 0) + 1
            vals.append(float(r["valence"]))
            aros.append(float(r["arousal"]))
            doms.append(float(r["dominance"]))
            try:
                d = json.loads(r["derived_json"] or "{}")
                for k, v in d.items():
                    derived_acc.setdefault(k, []).append(float(v))
            except Exception:
                pass
        dom_overall = max(counts, key=lambda k: counts[k])
        return {
            "sample_count": len(rows),
            "dominant_emotion": dom_overall,
            "emotion_counts": counts,
            "mean_valence": round(sum(vals) / len(vals), 4),
            "mean_arousal": round(sum(aros) / len(aros), 4),
            "mean_dominance": round(sum(doms) / len(doms), 4),
            "min_valence": round(min(vals), 4),
            "max_valence": round(max(vals), 4),
            "derived_means": {k: round(sum(vs) / len(vs), 4) for k, vs in derived_acc.items() if vs},
        }

    # ── Samples ───────────────────────────────────────────────────────────────

    def record_sample(self, envelope: dict[str, Any], *, snapshot_path: str = "") -> int:
        aff = envelope.get("affect") or {}
        sid = str(envelope.get("session_id") or "")
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    """
                    INSERT INTO samples
                    (session_id, timestamp_utc, start_ms, end_ms, window_ms,
                     subject_id, subject_label, dominant_emotion, confidence,
                     valence, arousal, dominance, sentiment_polarity,
                     emotions_json, derived_json, signals_json, snapshot_path, envelope_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sid,
                        str(envelope.get("timestamp_utc") or utc_now_iso()),
                        envelope.get("start_ms"),
                        envelope.get("end_ms"),
                        int(envelope.get("window_ms", 250)),
                        str(envelope.get("subject_id", "face-1")),
                        str(envelope.get("subject_label", "")),
                        str(aff.get("dominant_emotion", "neutral")),
                        float(aff.get("confidence", 0.0)),
                        float(aff.get("valence", 0.0)),
                        float(aff.get("arousal", 0.25)),
                        float(aff.get("dominance", 0.5)),
                        str(aff.get("sentiment_polarity", "neutral")),
                        json.dumps(aff.get("emotions") or {}),
                        json.dumps(aff.get("derived_states") or {}),
                        json.dumps(envelope.get("modality_signals") or {}),
                        snapshot_path,
                        json.dumps(envelope),
                    ),
                )
                row_id = int(cur.lastrowid or 0)
                if sid:
                    conn.execute(
                        "UPDATE sessions SET sample_count = sample_count + 1, dominant_emotion = ?, mean_valence = ?, mean_arousal = ? WHERE session_id = ?",
                        (
                            str(aff.get("dominant_emotion", "neutral")),
                            float(aff.get("valence", 0.0)),
                            float(aff.get("arousal", 0.25)),
                            sid,
                        ),
                    )
                conn.commit()
                return row_id
            finally:
                conn.close()

    def get_recent_samples(
        self,
        *,
        session_id: str = "",
        limit: int = 120,
        dominant_emotion: str = "",
        min_valence: float | None = None,
        max_valence: float | None = None,
    ) -> list[dict[str, Any]]:
        clauses = ["1=1"]
        params: list[Any] = []
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        if dominant_emotion:
            clauses.append("dominant_emotion = ?")
            params.append(dominant_emotion.strip().lower())
        if min_valence is not None:
            clauses.append("valence >= ?")
            params.append(float(min_valence))
        if max_valence is not None:
            clauses.append("valence <= ?")
            params.append(float(max_valence))
        params.append(int(max(1, min(2000, limit))))
        sql = f"SELECT * FROM samples WHERE {' AND '.join(clauses)} ORDER BY sample_id DESC LIMIT ?"
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(sql, params).fetchall()
                return [self._row_to_sample(r) for r in reversed(rows)]
            finally:
                conn.close()

    # ── Watch Rules & Events ──────────────────────────────────────────────────

    def list_watch_rules(self) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute("SELECT * FROM watch_rules ORDER BY created_at ASC").fetchall()
                return [self._row_to_rule(r) for r in rows]
            finally:
                conn.close()

    def upsert_watch_rule(
        self,
        *,
        name: str,
        metric: str = "emotion",
        target: str = "happy",
        operator: str = ">=",
        threshold: float = 0.65,
        min_duration_seconds: float = 3.0,
        cooldown_seconds: float = 60.0,
        actions: list[str] | None = None,
        agent_board_channel: str = "announcements",
        agent_board_topic: str = "sentiment.visual.alert",
        speech_message: str = "",
        enabled: bool = True,
        rule_id: str | None = None,
    ) -> dict[str, Any]:
        rid = (rule_id or f"rule-{uuid.uuid4().hex[:8]}").strip()
        op = operator if operator in (">=", "<=", ">", "<") else ">="
        m = metric if metric in ("emotion", "derived", "valence", "arousal", "dominance") else "emotion"
        acts = [a for a in (actions or ["agent_board"]) if a in ("agent_board", "speech", "snapshot", "sse")]
        if not acts:
            acts = ["agent_board"]
        now = utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO watch_rules
                    (rule_id, name, enabled, metric, target, operator, threshold,
                     min_duration_seconds, cooldown_seconds, actions_json,
                     agent_board_channel, agent_board_topic, speech_message, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(rule_id) DO UPDATE SET
                        name=excluded.name,
                        enabled=excluded.enabled,
                        metric=excluded.metric,
                        target=excluded.target,
                        operator=excluded.operator,
                        threshold=excluded.threshold,
                        min_duration_seconds=excluded.min_duration_seconds,
                        cooldown_seconds=excluded.cooldown_seconds,
                        actions_json=excluded.actions_json,
                        agent_board_channel=excluded.agent_board_channel,
                        agent_board_topic=excluded.agent_board_topic,
                        speech_message=excluded.speech_message
                    """,
                    (
                        rid,
                        name.strip() or rid,
                        1 if enabled else 0,
                        m,
                        target.strip().lower(),
                        op,
                        float(threshold),
                        max(0.0, float(min_duration_seconds)),
                        max(1.0, float(cooldown_seconds)),
                        json.dumps(acts),
                        agent_board_channel.strip() or "announcements",
                        agent_board_topic.strip() or "sentiment.visual.alert",
                        speech_message.strip(),
                        now,
                    ),
                )
                conn.commit()
                row = conn.execute("SELECT * FROM watch_rules WHERE rule_id = ?", (rid,)).fetchone()
                return self._row_to_rule(row)
            finally:
                conn.close()

    def toggle_watch_rule(self, rule_id: str, enabled: bool) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("UPDATE watch_rules SET enabled = ? WHERE rule_id = ?", (1 if enabled else 0, rule_id))
                conn.commit()
                row = conn.execute("SELECT * FROM watch_rules WHERE rule_id = ?", (rule_id,)).fetchone()
                return self._row_to_rule(row) if row else None
            finally:
                conn.close()

    def delete_watch_rule(self, rule_id: str) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute("DELETE FROM watch_rules WHERE rule_id = ?", (rule_id,))
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()

    def record_watch_event(
        self,
        *,
        rule: dict[str, Any],
        observed_value: float,
        summary: str,
        actions_taken: list[str],
        envelope: dict[str, Any],
    ) -> dict[str, Any]:
        eid = f"evt-{uuid.uuid4().hex[:10]}"
        ts = str(envelope.get("timestamp_utc") or utc_now_iso())
        sid = str(envelope.get("session_id") or "")
        subj = str(envelope.get("subject_id") or "face-1")
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO watch_events
                    (event_id, rule_id, rule_name, session_id, timestamp_utc, subject_id,
                     metric, target, observed_value, threshold, summary, actions_taken_json, envelope_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        eid,
                        rule["rule_id"],
                        rule["name"],
                        sid,
                        ts,
                        subj,
                        rule["metric"],
                        rule["target"],
                        float(observed_value),
                        float(rule["threshold"]),
                        summary,
                        json.dumps(actions_taken),
                        json.dumps(envelope),
                    ),
                )
                conn.execute(
                    "UPDATE watch_rules SET last_triggered_at = ?, trigger_count = trigger_count + 1 WHERE rule_id = ?",
                    (ts, rule["rule_id"]),
                )
                self._upsert_fts(
                    conn,
                    entity_type="watch_event",
                    entity_id=eid,
                    title=rule["name"],
                    body=summary,
                    tags=f"{rule['metric']} {rule['target']} {subj}",
                    timestamp_utc=ts,
                )
                conn.commit()
            finally:
                conn.close()
        return {
            "event_id": eid,
            "rule_id": rule["rule_id"],
            "rule_name": rule["name"],
            "session_id": sid,
            "timestamp_utc": ts,
            "subject_id": subj,
            "observed_value": round(float(observed_value), 4),
            "threshold": float(rule["threshold"]),
            "summary": summary,
            "actions_taken": actions_taken,
        }

    def list_watch_events(self, *, limit: int = 50, session_id: str = "") -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                if session_id:
                    rows = conn.execute(
                        "SELECT * FROM watch_events WHERE session_id = ? ORDER BY timestamp_utc DESC LIMIT ?",
                        (session_id, int(limit)),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM watch_events ORDER BY timestamp_utc DESC LIMIT ?",
                        (int(limit),),
                    ).fetchall()
                return [self._row_to_event(r) for r in rows]
            finally:
                conn.close()

    # ── FTS5 Search & Exports ─────────────────────────────────────────────────

    def search(self, query: str, *, limit: int = 30) -> list[dict[str, Any]]:
        q = (query or "").strip()
        if not q:
            return []
        safe = " ".join(f'"{tok}"' for tok in q.replace('"', " ").split() if tok)
        if not safe:
            return []
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT entity_type, entity_id, title, body, tags, timestamp_utc, bm25(vault_fts) AS rank
                    FROM vault_fts
                    WHERE vault_fts MATCH ?
                    ORDER BY rank ASC
                    LIMIT ?
                    """,
                    (safe, int(limit)),
                ).fetchall()
                return [dict(r) for r in rows]
            except sqlite3.OperationalError:
                rows = conn.execute(
                    "SELECT entity_type, entity_id, title, body, tags, timestamp_utc FROM vault_fts WHERE title LIKE ? OR body LIKE ? LIMIT ?",
                    (f"%{q}%", f"%{q}%", int(limit)),
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            conn = self._connect()
            try:
                sessions = int(conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0])
                samples = int(conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0])
                rules = int(conn.execute("SELECT COUNT(*) FROM watch_rules").fetchone()[0])
                enabled_rules = int(conn.execute("SELECT COUNT(*) FROM watch_rules WHERE enabled = 1").fetchone()[0])
                events = int(conn.execute("SELECT COUNT(*) FROM watch_events").fetchone()[0])
                return {
                    "db_path": str(self.db_path),
                    "db_size_bytes": self.db_path.stat().st_size if self.db_path.is_file() else 0,
                    "sessions": sessions,
                    "samples": samples,
                    "watch_rules": rules,
                    "enabled_watch_rules": enabled_rules,
                    "watch_events": events,
                }
            finally:
                conn.close()

    def export_session(
        self,
        session_id: str,
        *,
        fmt: str = "json",
        exports_dir: Path | None = None,
    ) -> dict[str, Any]:
        sess = self.get_session(session_id, include_samples=True, sample_limit=50000)
        if not sess:
            raise ValueError(f"Session not found: {session_id}")
        summary = self._compute_session_summary(session_id)
        events = self.list_watch_events(limit=500, session_id=session_id)
        out_dir = ensure_private_dir(exports_dir or get_default_exports_dir())
        ts_slug = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
        ext = (fmt or "json").strip().lower()
        if ext not in ("json", "csv", "md", "markdown"):
            ext = "json"
        file_ext = "md" if ext in ("md", "markdown") else ext
        out_path = out_dir / f"{session_id}_{ts_slug}.{file_ext}"

        if file_ext == "json":
            payload = {
                "schema_version": SCHEMA_VERSION,
                "service_id": SERVICE_ID,
                "exported_at": utc_now_iso(),
                "session": {k: v for k, v in sess.items() if k != "samples"},
                "summary": summary,
                "watch_events": events,
                "samples": [s["envelope"] for s in sess.get("samples", [])],
            }
            content_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
            out_path.write_bytes(content_bytes)
        elif file_ext == "csv":
            with out_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "timestamp_utc",
                        "start_ms",
                        "end_ms",
                        "subject_id",
                        "dominant_emotion",
                        "confidence",
                        "valence",
                        "arousal",
                        "dominance",
                        "sentiment_polarity",
                        *CANONICAL_EMOTIONS,
                        "engaged",
                        "focused",
                        "stressed",
                        "fatigued",
                        "confused",
                    ]
                )
                for s in sess.get("samples", []):
                    emos = s["emotions"]
                    der = s["derived_states"]
                    writer.writerow(
                        [
                            s["timestamp_utc"],
                            s.get("start_ms", ""),
                            s.get("end_ms", ""),
                            s["subject_id"],
                            s["dominant_emotion"],
                            s["confidence"],
                            s["valence"],
                            s["arousal"],
                            s["dominance"],
                            s["sentiment_polarity"],
                            *[emos.get(e, 0.0) for e in CANONICAL_EMOTIONS],
                            der.get("engaged", 0.0),
                            der.get("focused", 0.0),
                            der.get("stressed", 0.0),
                            der.get("fatigued", 0.0),
                            der.get("confused", 0.0),
                        ]
                    )
            content_bytes = out_path.read_bytes()
        else:
            src_extra = f" ({sess['source_path']})" if sess["source_path"] else ""
            lines = [
                f"# Visual Sentiment Session Report — {sess['name']}",
                "",
                f"- **Session ID:** `{sess['session_id']}`",
                f"- **Source:** `{sess['source']}`{src_extra}",
                f"- **Started:** `{sess['started_at']}`",
                f"- **Ended:** `{sess['ended_at'] or 'active'}`",
                f"- **Samples:** `{summary['sample_count']}`",
                f"- **Dominant Emotion:** `{summary['dominant_emotion']}`",
                f"- **Mean Valence / Arousal / Dominance:** `{summary['mean_valence']:+.3f}` / `{summary['mean_arousal']:.3f}` / `{summary['mean_dominance']:.3f}`",
                "",
                "## Emotion Breakdown",
                "",
                "| Emotion | Count |",
                "|---|---|",
            ]
            for emo in CANONICAL_EMOTIONS:
                lines.append(f"| {emo} | {summary['emotion_counts'].get(emo, 0)} |")
            if summary.get("derived_means"):
                lines.extend(["", "## Derived Cognitive & Wellness Averages", "", "| State | Mean Score |", "|---|---|"])
                for k, v in summary["derived_means"].items():
                    lines.append(f"| {k} | {v:.3f} |")
            if events:
                lines.extend(["", "## Watch Rule Events", ""])
                for ev in events[:50]:
                    lines.append(f"- `{ev['timestamp_utc']}` **{ev['rule_name']}** — {ev['summary']}")
            if sess.get("notes"):
                lines.extend(["", "## Notes", "", sess["notes"]])
            content_bytes = ("\n".join(lines) + "\n").encode("utf-8")
            out_path.write_bytes(content_bytes)

        digest = hashlib.sha256(content_bytes).hexdigest()
        return {
            "status": "exported",
            "session_id": session_id,
            "format": file_ext,
            "path": str(out_path),
            "size_bytes": len(content_bytes),
            "sha256": digest,
        }

    # ── Row Mappers ───────────────────────────────────────────────────────────

    @staticmethod
    def _row_to_session(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "session_id": row["session_id"],
            "name": row["name"],
            "source": row["source"],
            "source_path": row["source_path"],
            "status": row["status"],
            "tags": json.loads(row["tags_json"] or "[]"),
            "notes": row["notes"],
            "started_at": row["started_at"],
            "ended_at": row["ended_at"],
            "sample_count": int(row["sample_count"]),
            "dominant_emotion": row["dominant_emotion"],
            "mean_valence": float(row["mean_valence"]),
            "mean_arousal": float(row["mean_arousal"]),
            "summary": json.loads(row["summary_json"] or "{}"),
        }

    @staticmethod
    def _row_to_sample(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "sample_id": int(row["sample_id"]),
            "session_id": row["session_id"],
            "timestamp_utc": row["timestamp_utc"],
            "start_ms": row["start_ms"],
            "end_ms": row["end_ms"],
            "window_ms": int(row["window_ms"]),
            "subject_id": row["subject_id"],
            "subject_label": row["subject_label"],
            "dominant_emotion": row["dominant_emotion"],
            "confidence": float(row["confidence"]),
            "valence": float(row["valence"]),
            "arousal": float(row["arousal"]),
            "dominance": float(row["dominance"]),
            "sentiment_polarity": row["sentiment_polarity"],
            "emotions": json.loads(row["emotions_json"] or "{}"),
            "derived_states": json.loads(row["derived_json"] or "{}"),
            "modality_signals": json.loads(row["signals_json"] or "{}"),
            "snapshot_path": row["snapshot_path"],
            "envelope": json.loads(row["envelope_json"] or "{}"),
        }

    @staticmethod
    def _row_to_rule(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "rule_id": row["rule_id"],
            "name": row["name"],
            "enabled": bool(row["enabled"]),
            "metric": row["metric"],
            "target": row["target"],
            "operator": row["operator"],
            "threshold": float(row["threshold"]),
            "min_duration_seconds": float(row["min_duration_seconds"]),
            "cooldown_seconds": float(row["cooldown_seconds"]),
            "actions": json.loads(row["actions_json"] or "[]"),
            "agent_board_channel": row["agent_board_channel"],
            "agent_board_topic": row["agent_board_topic"],
            "speech_message": row["speech_message"],
            "created_at": row["created_at"],
            "last_triggered_at": row["last_triggered_at"],
            "trigger_count": int(row["trigger_count"]),
        }

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "event_id": row["event_id"],
            "rule_id": row["rule_id"],
            "rule_name": row["rule_name"],
            "session_id": row["session_id"],
            "timestamp_utc": row["timestamp_utc"],
            "subject_id": row["subject_id"],
            "metric": row["metric"],
            "target": row["target"],
            "observed_value": float(row["observed_value"]),
            "threshold": float(row["threshold"]),
            "summary": row["summary"],
            "actions_taken": json.loads(row["actions_taken_json"] or "[]"),
        }
