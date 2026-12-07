"""Log de métricas por request: una línea JSON por cada complete() o stream().

    {"timestamp": "2026-11-25T14:03:12.481Z", "status": "ok", "provider": "openai",
     "tokens": {"prompt": 512, "completion": 87, "total": 599}, "latency_s": 1.243,
     "cost_usd": 0.000064, "attempts": [...], ...}

Ver el README ("Métricas por request") para el detalle de cada campo.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parents[3]  # src/llm/metrics/metrics.py -> project/
METRICS_FILE_KEY = "LLM_METRICS_FILE"
DEFAULT_METRICS_FILE = "src/llm/metrics/result.jsonl"
DISABLED_VALUES = {"off", "none", "false", "0"}

MetricsSink = Callable[[dict], None]


def resolve_metrics_path(value: str | os.PathLike) -> Path:
    """Las rutas relativas son relativas a project/, no a la carpeta desde donde se corre."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


class JsonlMetricsWriter:
    """Agrega cada registro como una línea al final del archivo (crea la carpeta si falta)."""

    def __init__(self, path: str | os.PathLike, source: str | None = None):
        self.path = resolve_metrics_path(path)
        self.source = source  # quién hizo el request: "cli", "eval", "eval-judge"...
        self._lock = threading.Lock()

    def __call__(self, record: dict) -> None:
        if self.source:
            record = {"timestamp": record.get("timestamp"), "source": self.source, **record}
        line = json.dumps(record, ensure_ascii=False, default=str) ## convierte un diccionario en una cadena de texto en formato JSON (line)
        
        '''
            Ese bloque escribe de forma segura entre hilos (thread-safe) una línea de texto (line) al final de un archivo en disco, creando
            primero las carpetas necesarias si todavía no existen.
            El with asegura que el archivo se cierre automáticamente al terminar el bloque.
        '''
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True) ## exist_ok: true, si la carpeta ya existe, continua
            with self.path.open("a", encoding="utf-8") as f: ## si el archivo existe se abre en modo append
                f.write(line + "\n")

    def __repr__(self) -> str:
        return f"JsonlMetricsWriter({str(self.path)!r})"


def metrics_from_settings(value: str | None, source: str | None = None) -> JsonlMetricsWriter | None:
    """None si no está configurado o está desactivado ("off")."""
    if not value or value.strip().lower() in DISABLED_VALUES:
        return None
    return JsonlMetricsWriter(value.strip(), source)
