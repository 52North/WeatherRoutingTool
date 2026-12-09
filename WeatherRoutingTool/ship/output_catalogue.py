"""
Output catalogue for the results of consumption models.

The catalogue (``output_catalogue.yaml``) defines for every output its internal name, its unit inside the WRT and
how it appears in route files. Consumption models declare the outputs they provide with
``Boat.provided_outputs()``, either by name (entries of the catalogue) or as ``OutputSpec`` for model-specific
outputs that are not part of the catalogue.

Entries can reference established vocabularies (CF standard names, ITTC symbols, Signal K paths). The references are
informative: they document what an output means, but the WRT uses the catalogue names.
"""
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Iterable, Literal, Mapping, Optional, Union

from astropy import units as u
from pydantic import BaseModel, ConfigDict

from WeatherRoutingTool.environmental_data.catalogue import variable_catalogue
from WeatherRoutingTool.utils.catalogue import load_package_yaml, parse_unit
from WeatherRoutingTool.utils.errors import WRTConfigError
from WeatherRoutingTool.utils.quantity_table import QuantitySpec


@dataclass(frozen=True)
class OutputSpec(QuantitySpec):
    """
    Description of one output of a consumption model.

    :param output_name: name in route files
    :type output_name: str
    :param output_unit: unit in route files; None for outputs without unit
    :type output_unit: astropy.units.UnitBase or None
    :param references: informative mapping from vocabulary (``cf_standard_name``, ``ittc_symbol``,
        ``signalk_path``) to the matching term
    :type references: Mapping[str, str]
    """
    output_name: str = ''
    output_unit: Optional[u.UnitBase] = None
    references: Mapping[str, str] = field(default_factory=dict, compare=False, hash=False)

    def __post_init__(self):
        object.__setattr__(self, 'references', dict(self.references))
        if not self.output_name:
            object.__setattr__(self, 'output_name', self.name)
        if self.output_unit is None and self.unit is not None:
            object.__setattr__(self, 'output_unit', self.unit)


class _OutputEntry(BaseModel):
    model_config = ConfigDict(extra='forbid')
    name: str
    unit: Optional[str] = None


class _References(BaseModel):
    model_config = ConfigDict(extra='forbid')
    cf_standard_name: Optional[str] = None
    ittc_symbol: Optional[str] = None
    signalk_path: Optional[str] = None


class _CatalogueEntry(BaseModel):
    model_config = ConfigDict(extra='forbid')
    unit: Optional[str] = None
    kind: Literal['float', 'int', 'str'] = 'float'
    output: _OutputEntry
    references: _References = _References()


@lru_cache(maxsize=1)
def output_catalogue() -> dict[str, OutputSpec]:
    """Return the output catalogue as dictionary from internal names to ``OutputSpec``."""
    raw = load_package_yaml('WeatherRoutingTool.ship', 'output_catalogue.yaml')
    catalogue = {}
    for name, entry in raw.items():
        entry = _CatalogueEntry.model_validate(entry)
        unit = parse_unit(entry.unit)
        output_unit = parse_unit(entry.output.unit)
        if (unit is None) != (output_unit is None) or (unit is not None and not unit.is_equivalent(output_unit)):
            raise WRTConfigError(f"Output catalogue: unit '{entry.output.unit}' of output '{name}' is not "
                                 f"convertible from '{entry.unit}'")
        catalogue[name] = OutputSpec(name=name, unit=unit, kind=entry.kind, output_name=entry.output.name,
                                     output_unit=output_unit,
                                     references=entry.references.model_dump(exclude_none=True))
    return catalogue


def _reserved_property_names() -> dict[str, str]:
    """Return the property names of route files that model-specific outputs must not use, with their origin."""
    reserved = {name: 'route file property' for name in ('time', 'fuel_type')}
    reserved.update({name: 'variable catalogue' for name in variable_catalogue()})
    reserved.update({spec.output_name: f"output catalogue entry '{spec.name}'" for spec in output_catalogue().values()})
    return reserved


def resolve_outputs(provided: Iterable[Union[str, OutputSpec]]) -> dict[str, OutputSpec]:
    """
    Resolve the outputs declared by a consumption model to ``OutputSpec`` objects.

    :param provided: names from the output catalogue or ``OutputSpec`` objects for model-specific outputs
    :return: specs by internal name
    :raises WRTConfigError: if a name is not part of the catalogue, a model-specific output clashes with it, or the
        name or output name of a model-specific output clashes with another property of route files
    """
    catalogue = output_catalogue()
    taken = _reserved_property_names()
    specs = {}
    for item in provided:
        if isinstance(item, OutputSpec):
            if item.name in catalogue:
                raise WRTConfigError(f"Output '{item.name}' is part of the output catalogue. Declare it by name.")
            # route files contain the name of model-specific outputs; keep it and output_name unambiguous
            for property_name in {item.name, item.output_name}:
                if property_name in taken:
                    raise WRTConfigError(f"Model-specific output '{item.name}': the name '{property_name}' is "
                                         f"already used in route files ({taken[property_name]}).")
                taken[property_name] = f"model-specific output '{item.name}'"
            specs[item.name] = item
        elif item in catalogue:
            specs[item] = catalogue[item]
        else:
            raise WRTConfigError(f"Unknown output '{item}'. Use a name from the output catalogue "
                                 f"({', '.join(catalogue)}) or declare a model-specific output as OutputSpec.")
    return specs


def output_name_to_spec() -> dict[str, OutputSpec]:
    """Return the catalogue entries by their name in route files."""
    return {spec.output_name: spec for spec in output_catalogue().values()}
