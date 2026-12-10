"""
Mappings from source variables to the canonical variables of the variable catalogue.

A mapping describes how one data source (or one dataset of a source) expresses the catalogue variables: the source
variable names, the vertical level to select, the unit if the file does not state it correctly, packed encodings and
sign conventions. Mappings are YAML files; their schema is defined here and checked against the variable catalogue
when a mapping is loaded.

Mappings for the built-in sources are part of the package (``environmental_data/mappings``). Users can provide a
mapping for their own data file as ``<data file stem>.mapping.yaml`` next to the data file.
"""
import logging
import warnings
from importlib import resources
from pathlib import Path
from typing import Literal, Optional, Union

import yaml
from astropy import units as u
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from WeatherRoutingTool.environmental_data.catalogue import variable_catalogue
from WeatherRoutingTool.utils.errors import WRTEnvironmentalDataError

logger = logging.getLogger('WRT.environmental_data')

MAPPINGS_PACKAGE = 'WeatherRoutingTool.environmental_data'
MAPPINGS_DIR = 'mappings'
MAPPING_SUFFIX = '.mapping.yaml'

#: Unit spellings of CF/netCDF files that astropy does not parse, and their astropy equivalent.
UNIT_ALIASES = {
    'degrees_C': 'deg_C',
    'degree_C': 'deg_C',
    'degree_Celsius': 'deg_C',
    'degC': 'deg_C',
    'celsius': 'deg_C',
    'Celsius': 'deg_C',
    'degrees_K': 'K',
    'degree_K': 'K',
    'kelvin': 'K',
    'Kelvin': 'K',
    'degrees': 'deg',
    'degrees_north': 'deg',
    'degree_north': 'deg',
    'degrees_east': 'deg',
    'degree_east': 'deg',
    'meters': 'm',
    'meter': 'm',
    'metres': 'm',
    'metre': 'm',
    'psu': '1e-3',
    'PSU': '1e-3',
    '0.001': '1e-3',
}


def parse_source_unit(unit_string: str) -> u.UnitBase:
    """
    Parse the unit string of a data source, including CF spellings that astropy does not parse (``UNIT_ALIASES``).

    :param unit_string: unit as given in the file or mapping, e.g. ``'degrees_C'`` or ``'m s-1'``
    :type unit_string: str
    :return: parsed unit
    :rtype: astropy.units.UnitBase
    :raises WRTEnvironmentalDataError: if the unit cannot be parsed
    """
    unit_string = unit_string.strip()
    try:
        return u.Unit(UNIT_ALIASES.get(unit_string, unit_string))
    except ValueError:
        raise WRTEnvironmentalDataError(f"Unknown unit '{unit_string}'. Set 'units' in the mapping.")


class VariableMapping(BaseModel):
    """
    How one source variable is mapped to a catalogue variable.

    :param to: canonical name of the catalogue variable
    :param units: unit of the source variable; overrides the ``units`` attribute of the file
    :param select: dimensions to reduce, e.g. the vertical level ``{'depth': 0.5}``; the nearest value is selected
    :param scale: factor for packed or unusual encodings, applied before the unit conversion
    :param offset: offset for packed or unusual encodings, applied after ``scale`` and before the unit conversion
    :param positive: direction in which the source values increase (vertical quantities only)
    """
    model_config = ConfigDict(extra='forbid')

    to: str
    units: Optional[str] = None
    select: dict[str, Union[float, int, str]] = Field(default_factory=dict)
    scale: float = 1.0
    offset: float = 0.0
    positive: Optional[Literal['up', 'down']] = None


class CoordsMapping(BaseModel):
    """
    Coordinates of the source.

    :param rename: source coordinate name → WRT coordinate name (``time``, ``latitude``, ``longitude``) or name of a
        dimension used in ``select``. ``lat`` and ``lon`` are renamed by default.
    """
    model_config = ConfigDict(extra='forbid')

    rename: dict[str, str] = Field(default_factory=dict)


class SourceMapping(BaseModel):
    """
    Mapping of one data source to the variable catalogue.

    :param description: free text, e.g. the source and dataset
    :param source: name of the maridatadownloader downloader (informational, used by the download provider)
    :param dataset_id: dataset id of the source (informational, used by the download provider)
    :param coords: coordinates of the source
    :param variables: source variable name → mapping to a catalogue variable
    """
    model_config = ConfigDict(extra='forbid')

    description: Optional[str] = None
    source: Optional[str] = None
    dataset_id: Optional[str] = None
    coords: CoordsMapping = Field(default_factory=CoordsMapping)
    variables: dict[str, VariableMapping]

    @model_validator(mode='after')
    def _check_against_catalogue(self):
        catalogue = variable_catalogue()
        targets = set()
        for source_name, entry in self.variables.items():
            if entry.to not in catalogue:
                raise ValueError(f"'{source_name}': '{entry.to}' is not a canonical name of the variable catalogue")
            if entry.to in targets:
                raise ValueError(f"'{entry.to}' is the target of more than one source variable")
            targets.add(entry.to)
            spec = catalogue[entry.to]
            if entry.units is not None:
                unit = parse_source_unit(entry.units)
                if not unit.is_equivalent(spec.unit, u.temperature()):
                    raise ValueError(f"'{source_name}': unit '{entry.units}' cannot be converted to '{spec.unit}'")
            if entry.positive is not None and spec.positive is None:
                raise ValueError(f"'{source_name}': 'positive' is only allowed for vertical quantities")
        return self

    def source_name(self, canonical_name: str) -> Optional[str]:
        """Return the source variable that is mapped to ``canonical_name``, or None."""
        for source_name, entry in self.variables.items():
            if entry.to == canonical_name:
                return source_name
        return None


def parse_mapping(raw: dict, origin: str) -> SourceMapping:
    """
    Validate a mapping given as dictionary.

    :param raw: content of a mapping file
    :type raw: dict
    :param origin: name of the mapping for error messages, e.g. the file path
    :type origin: str
    :rtype: SourceMapping
    :raises WRTEnvironmentalDataError: if the mapping is invalid
    """
    try:
        return SourceMapping.model_validate(raw)
    except ValidationError as err:
        raise WRTEnvironmentalDataError(f"Invalid mapping '{origin}': {err}")


def load_mapping(path) -> SourceMapping:
    """
    Load a mapping file.

    :param path: path of the YAML file
    :type path: str or pathlib.Path
    :rtype: SourceMapping
    :raises WRTEnvironmentalDataError: if the file cannot be read or the mapping is invalid
    """
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    except (OSError, yaml.YAMLError) as err:
        raise WRTEnvironmentalDataError(f"Cannot read mapping '{path}': {err}")
    return parse_mapping(raw, str(path))


def builtin_mapping_names() -> list[str]:
    """Return the names of the mappings that are part of the package."""
    directory = resources.files(MAPPINGS_PACKAGE).joinpath(MAPPINGS_DIR)
    return sorted(entry.name[:-len('.yaml')] for entry in directory.iterdir() if entry.name.endswith('.yaml'))


def builtin_mapping(name: str) -> SourceMapping:
    """
    Load a mapping that is part of the package.

    :param name: name of the mapping, e.g. ``'cmems_wave'``
    :type name: str
    :rtype: SourceMapping
    :raises WRTEnvironmentalDataError: if there is no built-in mapping with this name or it is invalid
    """
    if name not in builtin_mapping_names():
        raise WRTEnvironmentalDataError(f"Unknown built-in mapping '{name}', must be one of {builtin_mapping_names()}")
    text = resources.files(MAPPINGS_PACKAGE).joinpath(MAPPINGS_DIR, f'{name}.yaml').read_text(encoding='utf-8')
    return parse_mapping(yaml.safe_load(text) or {}, name)


def mapping_path_for_file(data_path) -> Path:
    """Return the path of the user mapping that belongs to a data file: ``<stem>.mapping.yaml`` in the same folder."""
    data_path = Path(data_path)
    return data_path.with_name(data_path.stem + MAPPING_SUFFIX)


# ----------------------------------------------------------------------------------------------------------------
# DEPRECATED fallback for data files in the layout written by the WRT before the refactoring (CMEMS and GFS source
# names in one weather file, ETOPO 'z' in the depth file). To remove it, delete this constant, the marked block in
# ``mapping_for_file`` and ``mappings/legacy_wrt_files.yaml``.
LEGACY_MAPPING = 'legacy_wrt_files'
# ----------------------------------------------------------------------------------------------------------------


def mapping_for_file(data_path) -> SourceMapping:
    """
    Return the mapping for a user data file.

    The mapping ``<stem>.mapping.yaml`` next to the data file is used if it exists.

    :param data_path: path of the data file
    :type data_path: str or pathlib.Path
    :rtype: SourceMapping
    :raises WRTEnvironmentalDataError: if no mapping is found or it is invalid
    """
    mapping_path = mapping_path_for_file(data_path)
    if mapping_path.exists():
        logger.info(f"Using mapping '{mapping_path}' for '{data_path}'")
        return load_mapping(mapping_path)

    # --- DEPRECATED: legacy fallback (see LEGACY_MAPPING) ---
    if LEGACY_MAPPING:
        warnings.warn(f"No mapping '{mapping_path}' found for '{data_path}'. Falling back to the deprecated mapping "
                      "of the former WRT file layout; this fallback will be removed in a future version.",
                      DeprecationWarning, stacklevel=2)
        return builtin_mapping(LEGACY_MAPPING)
    # --- end of legacy fallback ---

    raise WRTEnvironmentalDataError(f"No mapping found for '{data_path}'. Provide it as '{mapping_path}'.")
