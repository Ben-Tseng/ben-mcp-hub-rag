"""Memory Service — SQLite, cross-project user facts."""
import sqlite3
from pathlib import Path


class MemoryService:
    def __init__(self, db_path: str | Path = "memory.db"):
        self.db_path = str(db_path)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS memory (user_id TEXT, project_id TEXT, fact TEXT, PRIMARY KEY(user_id, project_id, fact))"
            )

    def save(self, user_id: str, project_id: str, fact: str):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO memory VALUES (?, ?, ?)", (user_id, project_id, fact)
            )
        return {"saved": True, "user_id": user_id, "project_id": project_id}

    def recall(self, user_id: str, project_id: str | None = None):
        with sqlite3.connect(self.db_path) as conn:
            if project_id:
                rows = conn.execute(
                    "SELECT project_id, fact FROM memory WHERE user_id=? AND project_id=?",
                    (user_id, project_id),
                ).fetchall()
            else:
                # cross-project: all projects for this user
                rows = conn.execute(
                    "SELECT project_id, fact FROM memory WHERE user_id=?", (user_id,)
                ).fetchall()
        return [{"project_id": p, "fact": f} for p, f in rows]
