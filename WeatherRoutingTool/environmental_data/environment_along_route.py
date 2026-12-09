"""Environmental values along a route."""
from astropy import units as u

from WeatherRoutingTool.environmental_data.catalogue import get_variable
from WeatherRoutingTool.utils.errors import WRTEnvironmentalDataError
from WeatherRoutingTool.utils.quantity_table import QuantityTable


class EnvironmentAlongRoute(QuantityTable):
    """
    Environmental values (wave height, wind, currents, ...) at the points of a route.

    Entries have canonical names from the variable catalogue (``environmental_data/catalogue.yaml``) and the units
    defined there, e.g. ``env['sea_surface_wave_significant_height']`` in m.
    """

    def check_variables(self) -> 'EnvironmentAlongRoute':
        """
        Check that all entries are catalogue variables (by canonical name) and convert them to the catalogue units.

        :return: self
        :raises WRTEnvironmentalDataError: if a variable is unknown, given by alias or has an incompatible unit
        """
        for name, values in list(self.items()):
            spec = get_variable(name)
            if spec.name != name:
                raise WRTEnvironmentalDataError(f"Use the canonical name '{spec.name}' instead of '{name}'")
            if not isinstance(values, u.Quantity) or not values.unit.is_equivalent(spec.unit, u.temperature()):
                raise WRTEnvironmentalDataError(f"Variable '{name}' needs a unit convertible to '{spec.unit}'")
            if values.unit != spec.unit:
                self[name] = values.to(spec.unit, equivalencies=u.temperature())
        return self
