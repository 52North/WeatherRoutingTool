"""
Variable catalogue: the environmental variables the WRT understands.

The catalogue (``catalogue.yaml``) defines for every variable its canonical name (based on CF standard names), a
short alias, the unit used inside the WRT and its dimensions.
"""
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict

from WeatherRoutingTool.utils.catalogue import load_package_yaml, parse_unit
from WeatherRoutingTool.utils.errors import WRTEnvironmentalDataError
from WeatherRoutingTool.utils.quantity_table import QuantitySpec


@dataclass(frozen=True)
class VariableSpec(QuantitySpec):
    """
    Description of one environmental variable.

    :param alias: short name for use in code
    :type alias: str
    :param dims: dimensions of the field
    :type dims: tuple
    :param circular: True for angles
    :type circular: bool
    :param positive: direction in which values increase for vertical quantities (``'up'`` or ``'down'``), else None
    :type positive: str or None
    """
    alias: str = ''
    dims: tuple = field(default=())
    circular: bool = False
    positive: Optional[str] = None


class _CatalogueEntry(BaseModel):
    model_config = ConfigDict(extra='forbid')
    alias: str
    units: str
    dims: list[str]
    circular: bool = False
    positive: Optional[Literal['up', 'down']] = None


@lru_cache(maxsize=1)
def variable_catalogue() -> dict[str, VariableSpec]:
    """Return the variable catalogue as dictionary from canonical names to ``VariableSpec``."""
    raw = load_package_yaml('WeatherRoutingTool.environmental_data', 'catalogue.yaml')
    catalogue = {}
    for name, entry in raw.items():
        entry = _CatalogueEntry.model_validate(entry)
        catalogue[name] = VariableSpec(name=name, unit=parse_unit(entry.units), alias=entry.alias,
                                       dims=tuple(entry.dims), circular=entry.circular,
                                       positive=entry.positive)
    aliases = [spec.alias for spec in catalogue.values()]
    if len(set(aliases)) != len(aliases):
        raise WRTEnvironmentalDataError('Variable catalogue: aliases are not unique')
    return catalogue


def get_variable(name: str) -> VariableSpec:
    """
    Return the catalogue entry for a canonical name or an alias.

    :raises WRTEnvironmentalDataError: if the variable is not part of the catalogue
    """
    catalogue = variable_catalogue()
    if name in catalogue:
        return catalogue[name]
    for spec in catalogue.values():
        if spec.alias == name:
            return spec
    raise WRTEnvironmentalDataError(f"Unknown environmental variable '{name}'")
