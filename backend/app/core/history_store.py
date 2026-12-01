"""
SQLite-backed persistent storage for surface inspection history.
Thread-safe via per-operation connections and explicit locking.
"""
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional

from backend.app.config import settings


class InspectionHistoryStore:
    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path) if db_path else settings.HISTORY_DB_PATH
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS inspections (
                        id TEXT PRIMARY KEY,
                        timestamp TEXT NOT NULL,
                        filename TEXT,
                        category TEXT NOT NULL,
                        model_type TEXT NOT NULL,
                        anomaly_score REAL NOT NULL,
                        threshold REAL NOT NULL,
                        is_defective INTEGER NOT NULL,
                        prediction TEXT NOT NULL,
                        scoring_mode TEXT,
                        policy TEXT,
                        inference_time_ms REAL,
                        heatmap_base64 TEXT,
                        overlay_base64 TEXT
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_inspections_ts ON inspections(timestamp DESC)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_inspections_cat ON inspections(category)"
                )
                conn.commit()

    def add_record(
        self,
        *,
        category: str,
        model_type: str,
        anomaly_score: float,
        threshold: float,
        is_defective: bool,
        prediction: str,
        filename: Optional[str] = None,
        scoring_mode: Optional[str] = None,
        policy: Optional[str] = None,
        inference_time_ms: Optional[float] = None,
        heatmap_base64: Optional[str] = None,
        overlay_base64: Optional[str] = None,
        record_id: Optional[str] = None,
        timestamp: Optional[str] = None,
    ) -> Dict[str, Any]:
        rec_id = record_id or f"insp-{uuid.uuid4().hex[:12]}"
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO inspections (
                        id, timestamp, filename, category, model_type,
                        anomaly_score, threshold, is_defective, prediction,
                        scoring_mode, policy, inference_time_ms,
                        heatmap_base64, overlay_base64
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec_id,
                        ts,
                        filename,
                        category,
                        model_type,
                        float(anomaly_score),
                        float(threshold),
                        1 if is_defective else 0,
                        prediction,
                        scoring_mode,
                        policy,
                        float(inference_time_ms) if inference_time_ms is not None else None,
                        heatmap_base64,
                        overlay_base64,
                    ),
                )
                conn.commit()

        return {
            "id": rec_id,
            "timestamp": ts,
            "filename": filename,
            "category": category,
            "model_type": model_type,
            "anomaly_score": float(anomaly_score),
            "threshold": float(threshold),
            "is_defective": bool(is_defective),
            "prediction": prediction,
            "scoring_mode": scoring_mode,
            "policy": policy,
            "inference_time_ms": float(inference_time_ms) if inference_time_ms is not None else None,
            "heatmap_base64": heatmap_base64,
            "overlay_base64": overlay_base64,
        }

    def list_records(
        self,
        category: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        query = "SELECT * FROM inspections WHERE 1=1"
        params: List[Any] = []
        if category and category != "all":
            query += " AND category = ?"
            params.append(category)
        if status == "defective":
            query += " AND is_defective = 1"
        elif status == "normal":
            query += " AND is_defective = 0"
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(max(1, min(limit, 500)))

        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(query, params).fetchall()

        return [self._row_to_dict(r) for r in rows]

    def delete_record(self, record_id: str) -> bool:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM inspections WHERE id = ?", (record_id,))
                conn.commit()
                return cur.rowcount > 0

    def clear_all(self) -> int:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM inspections")
                conn.commit()
                return cur.rowcount

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS total,
                        COALESCE(SUM(CASE WHEN is_defective = 1 THEN 1 ELSE 0 END), 0) AS defective,
                        COALESCE(SUM(CASE WHEN is_defective = 0 THEN 1 ELSE 0 END), 0) AS normal,
                        AVG(inference_time_ms) AS avg_ms
                    FROM inspections
                    """
                ).fetchone()
                cat_rows = conn.execute(
                    """
                    SELECT
                        category,
                        COUNT(*) AS total,
                        COALESCE(SUM(CASE WHEN is_defective = 1 THEN 1 ELSE 0 END), 0) AS defective
                    FROM inspections
                    GROUP BY category
                    ORDER BY total DESC
                    """
                ).fetchall()

        total = int(row["total"])
        defective = int(row["defective"])
        normal = int(row["normal"])
        defect_rate = round((defective / total) * 100.0, 2) if total > 0 else 0.0
        avg_ms = round(float(row["avg_ms"]), 2) if row["avg_ms"] is not None else 0.0

        return {
            "total_inspections": total,
            "defective_count": defective,
            "normal_count": normal,
            "defect_rate_pct": defect_rate,
            "avg_inference_time_ms": avg_ms,
            "by_category": [
                {
                    "category": r["category"],
                    "total": int(r["total"]),
                    "defective": int(r["defective"]),
                    "normal": int(r["total"]) - int(r["defective"]),
                }
                for r in cat_rows
            ],
        }

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "timestamp": row["timestamp"],
            "filename": row["filename"],
            "category": row["category"],
            "model_type": row["model_type"],
            "anomaly_score": float(row["anomaly_score"]),
            "threshold": float(row["threshold"]),
            "is_defective": bool(row["is_defective"]),
            "prediction": row["prediction"],
            "scoring_mode": row["scoring_mode"],
            "policy": row["policy"],
            "inference_time_ms": row["inference_time_ms"],
            "heatmap_base64": row["heatmap_base64"],
            "overlay_base64": row["overlay_base64"],
        }


history_store = InspectionHistoryStore()
