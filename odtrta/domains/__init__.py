"""The domain registry. A domain registers itself here when imported."""

from __future__ import annotations

from odtrta.core import Domain

REGISTRY: dict[str, Domain] = {}


def register(domain: Domain) -> Domain:
    if domain.name in REGISTRY:
        raise ValueError(f"domain {domain.name!r} registered twice")
    REGISTRY[domain.name] = domain
    return domain


def get(name: str) -> Domain:
    _load_builtin()
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown domain {name!r}; known: {sorted(REGISTRY)}") from None


def all_domains() -> list[Domain]:
    _load_builtin()
    return [REGISTRY[k] for k in sorted(REGISTRY)]


def _load_builtin() -> None:
    from odtrta.domains import arithmetic  # noqa: F401
