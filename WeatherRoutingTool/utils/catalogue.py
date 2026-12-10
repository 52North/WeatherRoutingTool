"""Helpers to load the YAML catalogues that are shipped with the WRT package."""
from importlib import resources

import yaml
from astropy import units as u


def load_package_yaml(package: str, filename: str) -> dict:
    """Load a YAML file that is part of ``package`` (always with ``yaml.safe_load``)."""
    text = resources.files(package).joinpath(filename).read_text(encoding='utf-8')
    return yaml.safe_load(text) or {}


def parse_unit(unit_string):
    """Parse an astropy unit string; None stays None and the empty string means dimensionless."""
    if unit_string is None:
        return None
    return u.Unit(unit_string)
