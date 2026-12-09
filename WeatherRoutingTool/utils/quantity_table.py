"""
Generic container for named arrays of the same shape.

``QuantityTable`` is the base class of ``ShipState`` (state of the ship along a route) and ``EnvironmentAlongRoute``
(environmental values along a route). All array operations are implemented once by looping over the entries, so
adding a variable does not require changes to this class.
"""
from dataclasses import dataclass
from typing import Callable, Iterable, Literal, Mapping, Optional

import numpy as np
from astropy import units as u


@dataclass(frozen=True)
class QuantitySpec:
    """
    Description of one entry of a ``QuantityTable``.

    :param name: internal name of the entry
    :type name: str
    :param unit: unit used inside the WRT; None for entries without unit (e.g. status codes or messages)
    :type unit: astropy.units.UnitBase or None
    :param kind: ``'float'`` for (dimensioned) numbers, ``'int'`` for integer codes and ``'str'`` for text
    :type kind: str
    """
    name: str
    unit: Optional[u.UnitBase] = None
    kind: Literal['float', 'int', 'str'] = 'float'

    def empty(self, shape) -> np.ndarray:
        """
        Return an array of the given shape in which all values are missing.

        Numbers are NaN (integer codes as well, since integer arrays cannot hold NaN); text is the empty string.
        """
        if self.kind == 'str':
            return np.full(shape, '', dtype=object)
        values = np.full(shape, np.nan)
        if self.unit is not None:
            return values * self.unit
        return values


class QuantityTable:
    """
    Mapping from names to arrays (usually ``astropy.units.Quantity``) that all have the same shape.

    The shape is ``(n,)`` for a single route (one value per route segment) or ``(n_steps, n_routes)`` while routes
    are built step by step (isochrone algorithms). Missing values are NaN.

    :param data: arrays by name; all arrays need to have the same shape
    :type data: Mapping[str, numpy.ndarray]
    :param meta: metadata that applies to all entries, e.g. the fuel type
    :type meta: dict or None
    """

    def __init__(self, data: Optional[Mapping[str, np.ndarray]] = None, meta: Optional[dict] = None):
        self._data = dict(data) if data else {}
        self.meta = dict(meta) if meta else {}
        shapes = {name: np.shape(values) for name, values in self._data.items()}
        if len(set(shapes.values())) > 1:
            raise ValueError(f'All arrays of a {type(self).__name__} need to have the same shape, got {shapes}')

    # ------------------------------------------------------------------
    # access
    def __getitem__(self, name: str):
        return self._data[name]

    def __setitem__(self, name: str, values):
        if self._data and np.shape(values) != self.shape:
            raise ValueError(f"Shape {np.shape(values)} of '{name}' does not match the shape {self.shape} of the "
                             f"{type(self).__name__}")
        self._data[name] = values

    def __contains__(self, name: str) -> bool:
        return name in self._data

    def __len__(self) -> int:
        return len(self._data)

    def get(self, name: str, default=None):
        return self._data.get(name, default)

    def names(self):
        return self._data.keys()

    def items(self):
        return self._data.items()

    @property
    def shape(self) -> tuple:
        """Shape shared by all arrays; ``()`` for an empty table."""
        if not self._data:
            return ()
        return np.shape(next(iter(self._data.values())))

    def __repr__(self):
        return f'{type(self).__name__}(shape={self.shape}, entries={list(self._data)}, meta={self.meta})'

    def __eq__(self, other) -> bool:
        if not isinstance(other, QuantityTable) or set(self.names()) != set(other.names()):
            return False
        if self.meta != other.meta:
            return False
        return all(_arrays_equal(values, other[name]) for name, values in self.items())

    __hash__ = None

    # ------------------------------------------------------------------
    # array operations
    def map(self, fn: Callable[[np.ndarray], np.ndarray]) -> 'QuantityTable':
        """Apply ``fn`` to every array and return a new table of the same type with the results."""
        return type(self)({name: fn(values) for name, values in self._data.items()}, self.meta)

    def select(self, idxs) -> 'QuantityTable':
        """Select routes, i.e. indices along the second axis."""
        return self.map(lambda a: a[:, idxs])

    def element(self, idx) -> 'QuantityTable':
        """Select ``idx`` (index or slice) along the first axis."""
        return self.map(lambda a: a[idx])

    def copy(self) -> 'QuantityTable':
        return self.map(lambda a: a.copy())

    def missing_like(self, shape) -> 'QuantityTable':
        """Return a table with the same entries and units in which all values of the given shape are missing."""
        return self.map(lambda a: _missing(a, shape))

    @classmethod
    def vstack(cls, top: 'QuantityTable', bottom: 'QuantityTable') -> 'QuantityTable':
        """Stack the arrays of two tables with the same entries along the first axis (``top`` first)."""
        if set(top.names()) != set(bottom.names()):
            raise ValueError(f'Cannot stack tables with different entries: {sorted(top.names())} and '
                             f'{sorted(bottom.names())}')
        return cls({name: np.vstack((top[name], bottom[name])) for name in top.names()}, top.meta)

    @classmethod
    def empty(cls, specs: Iterable[QuantitySpec], shape, meta: Optional[dict] = None) -> 'QuantityTable':
        """Create a table in which every entry described by ``specs`` is missing."""
        return cls({spec.name: spec.empty(shape) for spec in specs}, meta)


def _missing(values, shape) -> np.ndarray:
    """Array of the given shape with missing values of the same kind (and unit) as ``values``."""
    if np.asarray(values).dtype.kind in 'OUS':
        return np.full(shape, '', dtype=object)
    missing = np.full(shape, np.nan)
    if isinstance(values, u.Quantity):
        return missing * values.unit
    return missing


def _arrays_equal(a, b) -> bool:
    if isinstance(a, u.Quantity) != isinstance(b, u.Quantity):
        return False
    if isinstance(a, u.Quantity):
        if not a.unit.is_equivalent(b.unit):
            return False
        a, b = a.value, b.to_value(a.unit)
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind in 'fc' or b.dtype.kind in 'fc':
        return np.array_equal(a.astype(float), b.astype(float), equal_nan=True)
    return np.array_equal(a, b)
