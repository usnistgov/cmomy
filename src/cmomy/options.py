"""
Sets up options (:mod:`cmomy.options`)
======================================

Options can be set temporarily with ``set_options`` or via environment variables.

"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from typing import Any

# TODO(wpk): Add in environment variables for these things...

NMAX = "nmax"
FASTMATH = "fastmath"
PARALLEL = "parallel"
CACHE = "cache"


def _get_options_from_mapping(env: Mapping[str, str]) -> dict[str, Any]:
    def _get_boolean(keys: str | Sequence[str], default: bool) -> bool:
        if isinstance(keys, str):
            keys = [keys]

        for key in keys:
            if key in env:
                return env[key].lower() not in {"false", "f", "0"}

        return default

    return {
        NMAX: int(env.get("CMOMY_NMAX", "20")),
        CACHE: _get_boolean(["CMOMY_CACHE", "CMOMY_NUMBA_CACHE"], True),
        PARALLEL: _get_boolean(["CMOMY_PARALLEL", "CMOMY_NUMBA_PARALLEL"], True),
        FASTMATH: _get_boolean(["CMOMY_FASTMATH", "CMOMY_NUMBA_FASTMATH"], True),
    }


OPTIONS: dict[str, Any] = _get_options_from_mapping(os.environ)


def _isbool(x: Any) -> bool:
    return isinstance(x, bool)


def _isint(x: Any) -> bool:
    return isinstance(x, int)


_VALIDATORS: dict[str, Callable[[Any], bool]] = {
    NMAX: _isint,
    PARALLEL: _isbool,
    CACHE: _isbool,
    FASTMATH: _isbool,
}

_SETTERS: dict[str, Callable[[Any], Any]] = {}


class set_options:  # ruff:ignore[non-camel-case-class-name]
    """
    Set options for xarray in a controlled context.

    Can be used as a context manager as well

    Parameters
    ----------
    nmax : int, default=20
        Maximum number of moments.
        [env var: CMOMY_NMAX]
    cache: bool, default=True
        If ``True``, cache numba functions.
        [env: ``CMOMY_CACHE`` or ``CMOMY_NUMBA_CACHE``]
    fastmath: bool, default=True
        If ``True``, use `fastmath` option to numba.
        [env: ``CMOMY_FASTMATH`` or ``CMOMY_NUMBA_FASTMATH``]
    parallel : bool, default=True
        If ``True``, allow parallel numba functions (can still be
        overridden in function calls.)
        [env: ``CMOMY_PARALLEL`` or ``CMOMY_NUMBA_PARALLEL``]


    Notes
    -----
    You can turn off options by setting the corresponding environment variable to
    0. For example to turn off caching, you can set ``CMOMY_NUMBA_CACHE=0``.
    These only take effect at load time, so make sure the variable is set
    before importing ``cmomy``.
    """

    def __init__(self, **kwargs: Any) -> None:
        self.old: dict[str, Any] = {}
        for k, v in kwargs.items():
            if k not in OPTIONS:
                msg = f"argument name {k!r} is not in the set of valid options {set(OPTIONS)!r}"
                raise ValueError(msg)
            if k in _VALIDATORS and not _VALIDATORS[k](v):
                msg = f"option {k!r} given an invalid value: {v!r}"
                raise ValueError(msg)
            self.old[k] = OPTIONS[k]
        self._apply_update(kwargs)

    @staticmethod
    def _apply_update(options_dict: dict[str, Any]) -> None:
        for k, v in options_dict.items():
            if k in _SETTERS:
                _SETTERS[k](v)
        OPTIONS.update(options_dict)

    def __enter__(self) -> None:
        return

    def __exit__(self, type: object, value: object, traceback: object) -> None:  # ruff:ignore[builtin-parameter-shadowing] # pylint: disable=redefined-builtin)
        self._apply_update(self.old)
