# SPDX-License-Identifier: MIT
"""Route registry: a route is a function (model, state, **options) -> RouteResult with a declared output ordering, the
capabilities it needs from a response model, and the name of the exact route it is tested against."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

__all__ = ["RouteSpec", "register_route", "get_route", "list_routes", "unregister_route"]


@dataclass(frozen=True)
class RouteSpec:
    name: str
    fn: Callable[..., Any]
    ordering: str
    needs: frozenset[str] = frozenset()
    reference: str = ""
    description: str = ""
    wrapper: bool = False              # the route wraps a function of the library and keeps its native outputs in extra
    extra: dict[str, Any] = field(default_factory=dict)


_ROUTES: dict[str, RouteSpec] = {}


def register_route(name: str, fn: Callable[..., Any], *, ordering: str, needs: Iterable[str] = (), reference: str = "",
                   description: str = "", wrapper: bool = False, replace: bool = False) -> RouteSpec:
    if name in _ROUTES and not replace:
        raise ValueError(f"route {name!r} is already registered")
    spec = RouteSpec(name, fn, ordering, frozenset(needs), reference, description, wrapper)
    _ROUTES[name] = spec
    return spec


def unregister_route(name: str) -> None:
    _ROUTES.pop(name, None)


def get_route(name: str) -> RouteSpec:
    try:
        return _ROUTES[name]
    except KeyError:
        raise KeyError(f"no route {name!r}; registered: {sorted(_ROUTES)}") from None


def list_routes() -> list[str]:
    return sorted(_ROUTES)
