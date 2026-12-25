"""Configuration helpers built on OmegaConf."""

from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig, OmegaConf


def print_config(cfg: DictConfig) -> None:
    """Pretty-print a fully-resolved config to stdout."""
    print(OmegaConf.to_yaml(cfg, resolve=True))


def save_config(cfg: DictConfig, path: str | Path) -> None:
    """Save a fully-resolved config to a YAML file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config=cfg, f=path, resolve=True)


def config_changes(old: DictConfig, new: DictConfig) -> list[str]:
    """List the leaf keys that differ between two configs, as ``"a.b: old -> new"``.

    Interpolations are compared unresolved (as written by ``OmegaConf.save``).
    Keys present on one side only show ``<absent>`` on the other. Sorted by key.
    """
    flat_old = _flatten(OmegaConf.to_container(old, resolve=False))
    flat_new = _flatten(OmegaConf.to_container(new, resolve=False))
    changes = []
    for key in sorted(flat_old.keys() | flat_new.keys()):
        a, b = flat_old.get(key, "<absent>"), flat_new.get(key, "<absent>")
        if a != b:
            changes.append(f"{key}: {a} -> {b}")
    return changes


def _flatten(node: object, prefix: str = "") -> dict[str, object]:
    if isinstance(node, dict):
        out: dict[str, object] = {}
        for k, v in node.items():
            out.update(_flatten(v, f"{prefix}{k}."))
        return out
    return {prefix[:-1]: node}
