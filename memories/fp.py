"""A tiny functional toolkit: function composition and Result values (errors as data, not exceptions)."""
from __future__ import annotations

import time
from dataclasses import dataclass
from functools import reduce
from typing import Any, Callable, Generic, Iterable, TypeVar, Union

T = TypeVar("T")
U = TypeVar("U")


@dataclass(frozen=True)
class Ok(Generic[T]):
    value: T


@dataclass(frozen=True)
class Err:
    stage: str
    message: str


Result = Union[Ok[T], Err]


def is_ok(r: Result) -> bool:
    return isinstance(r, Ok)


def bind(r: Result[T], f: Callable[[T], Result[U]]) -> Result[U]:
    """Monadic bind: run f on the value, or pass an Err through untouched."""
    return f(r.value) if isinstance(r, Ok) else r


def fmap(r: Result[T], f: Callable[[T], U]) -> Result[U]:
    return Ok(f(r.value)) if isinstance(r, Ok) else r


def pipe(x: Any, *fns: Callable) -> Any:
    """pipe(x, f, g, h) == h(g(f(x)))."""
    return reduce(lambda acc, f: f(acc), fns, x)


def compose(*fns: Callable) -> Callable:
    """compose(f, g)(x) == g(f(x)) - left-to-right, like a Unix pipe."""
    return lambda x: pipe(x, *fns)


def attempt(stage: str, f: Callable[[T], U]) -> Callable[[T], Result[U]]:
    """Lift a function that may raise into one that returns a Result."""
    def safe(x: T) -> Result[U]:
        try:
            return Ok(f(x))
        except Exception as e:  # noqa: BLE001 - the whole point is to turn any failure into data
            return Err(stage, f"{type(e).__name__}: {e}")
    return safe


def sequence(results: Iterable[Result[T]]) -> Result[tuple]:
    """[Ok a, Ok b] -> Ok (a, b);  the first Err wins."""
    def step(acc: Result[tuple], r: Result[T]) -> Result[tuple]:
        return bind(acc, lambda xs: fmap(r, lambda x: xs + (x,)))
    return reduce(step, results, Ok(()))


def traverse(f: Callable[[T], Result[U]], xs: Iterable[T]) -> Result[tuple]:
    """Apply f to each item; stop at the first Err (lazily - later items are not run)."""
    def step(acc: Result[tuple], x: T) -> Result[tuple]:
        return bind(acc, lambda done: fmap(f(x), lambda y: done + (y,)))
    return reduce(step, xs, Ok(()))


def run_steps(steps: Iterable[tuple[str, Callable[[T], Result[T]]]], start: T,
              log: Callable[[str], None] = print) -> Result[T]:
    """Fold a value through named steps. Each step's time is logged; the first Err stops the fold."""
    def step(acc: Result[T], named: tuple[str, Callable[[T], Result[T]]]) -> Result[T]:
        name, f = named
        if not isinstance(acc, Ok):
            return acc
        t0 = time.time()
        log(f"[{name}] start")
        out = f(acc.value)
        log(f"[{name}] {'ok' if isinstance(out, Ok) else 'FAILED: ' + out.message} ({time.time() - t0:.1f} s)")
        return out
    return reduce(step, steps, Ok(start))
