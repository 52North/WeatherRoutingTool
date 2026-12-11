"""
Prepare and provide environmental data (weather, ocean and depth data) for the weather routing.

Other modules of the Weather Routing Tool access environmental data only through the ``EnvironmentalDataService``
(``service.py``): they request the canonical variables of the variable catalogue they need and query them with
``sample`` and ``field``. The data comes from a provider (``providers.py``).
"""
from WeatherRoutingTool.environmental_data.combinator import WeatherCombinator
from WeatherRoutingTool.environmental_data.service import EnvironmentalDataService

__all__ = ['EnvironmentalDataService', 'WeatherCombinator']
