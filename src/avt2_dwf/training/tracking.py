"""Suivi d'expérience : interface ``Tracker`` et backend jsonl par défaut (14.1).

Un nœud de calcul peut être sans réseau : le backend par défaut écrit une ligne JSON par événement
dans un fichier local (``metrics.jsonl`` à côté des checkpoints), relisible avec
``pandas.read_json(path, lines=True)``. Le fichier est ouvert en ajout à chaque écriture :
un job tué puis relancé (resume) continue le même fichier. Chaque ligne est vidée sur
disque (fsync) avant le checkpoint ``last.pt`` de l'époque : rien n'est perdu, mais un
arrêt entre les deux fait rejouer l'époque, donc un même ``step`` peut apparaître deux
fois ; la dernière ligne fait foi.

TensorBoard et W&B ne sont pas implémentés ici (pas de dépendance) : ``build_tracker``
avertit et retombe sur jsonl si ``logging.use_tensorboard`` / ``use_wandb`` sont activés.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from avt2_dwf.utils import ensure_dir

JSONL_NAME = "metrics.jsonl"


@runtime_checkable
class Tracker(Protocol):
    """Ce que ``Trainer.fit`` attend d'un backend de suivi."""

    def log_params(self, params: dict[str, Any]) -> None:
        """Paramètres du run (une fois par appel à ``fit``)."""

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        """Métriques d'une étape (ici : une époque)."""

    def close(self) -> None:
        """Libérer les ressources (fin de ``fit``)."""


class NullTracker:
    """Ne fait rien (désactiver le suivi)."""

    def log_params(self, params: dict[str, Any]) -> None:
        pass

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        pass

    def close(self) -> None:
        pass


def _jsonable(value: Any) -> Any:
    """NaN/inf -> None (JSON strict), tenseurs/numpy scalaires -> float, sinon tel quel."""
    if hasattr(value, "item") and callable(value.item):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


class JsonlTracker:
    """Une ligne JSON par événement : ``{"time", "kind": "params"|"metrics", "step"?, ...}``."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        ensure_dir(self.path.parent)

    def _write(self, record: dict[str, Any]) -> None:
        record = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}
        line = json.dumps(_jsonable(record), allow_nan=False, ensure_ascii=False)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())  # sur disque avant de rendre la main (checkpoint ensuite)

    def log_params(self, params: dict[str, Any]) -> None:
        self._write({"kind": "params", "params": params})

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        self._write({"kind": "metrics", "step": int(step), **metrics})

    def close(self) -> None:
        pass  # fichier ouvert/fermé à chaque écriture


def build_tracker(logging_cfg: Any, run_dir: Path | str, log=None) -> Tracker:
    """Backend depuis ``cfg.logging`` : toujours jsonl dans ``run_dir`` pour l'instant."""
    get = getattr(logging_cfg, "get", None)
    wanted = [
        name
        for name in ("use_tensorboard", "use_wandb")
        if get is not None and bool(get(name, False))
    ]
    if wanted and log is not None:
        log.warning(
            "Tracker: %s not implemented (no dependency); falling back to jsonl.", ", ".join(wanted)
        )
    return JsonlTracker(Path(run_dir) / JSONL_NAME)
