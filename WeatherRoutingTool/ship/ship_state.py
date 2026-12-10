"""State of the ship along a route."""
from typing import Mapping, Optional

from astropy import units as u

from WeatherRoutingTool.ship.output_catalogue import OutputSpec
from WeatherRoutingTool.utils.errors import WRTFuelConsumptionError
from WeatherRoutingTool.utils.quantity_table import QuantityTable


class ShipState(QuantityTable):
    """
    State of the ship per routing step: all values directly related to the ship, i.e. machine data (e.g. fuel rate,
    power, propeller revolutions), navigational data (e.g. speed) and model-specific values (e.g. resistances, status).

    Entries which might come as a result from the consumption model are described by the output catalogue
    (``ship/output_catalogue.yaml``). Entries are accessed by name (``state['power']``, or ``state.get('power')``
    for outputs that a model may not provide); no output is required. The fuel type is stored in
    ``meta['fuel_type']``.

    Environmental values along the route are not part of the ship state, see ``EnvironmentAlongRoute``.
    """

    @property
    def fuel_type(self) -> Optional[str]:
        return self.meta.get('fuel_type')

    def check_outputs(self, specs: Mapping[str, OutputSpec], model_name: str) -> 'ShipState':
        """
        Check that the ship state contains exactly the declared outputs and convert them to the catalogue units.

        :param specs: declared outputs by name, see ``Boat.output_specs``
        :param model_name: name of the consumption model for error messages
        :return: self
        :raises WRTFuelConsumptionError: if outputs are missing or not declared, or a unit is not convertible
        """
        missing = set(specs) - set(self.names())
        undeclared = set(self.names()) - set(specs)
        if missing or undeclared:
            raise WRTFuelConsumptionError(
                f"Result of consumption model '{model_name}' does not match its declared outputs. Missing: "
                f"{sorted(missing)}, not declared: {sorted(undeclared)}")
        for name, spec in specs.items():
            values = self[name]
            if spec.unit is None:
                continue
            if not isinstance(values, u.Quantity) or not values.unit.is_equivalent(spec.unit):
                unit = values.unit if isinstance(values, u.Quantity) else None
                raise WRTFuelConsumptionError(
                    f"Output '{name}' of consumption model '{model_name}' has unit {unit}, expected a unit "
                    f"convertible to {spec.unit}")
            if values.unit != spec.unit:
                self[name] = values.to(spec.unit)
        return self
