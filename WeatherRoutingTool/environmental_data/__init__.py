"""
Prepare and provide environmental data (weather, ocean and depth data) for the weather routing.

Other modules of the Weather Routing Tool access weather data only through ``WeatherCommunicator``, which stores
the data as ``xarray.Dataset`` with the canonical variables of the variable catalogue in the attribute ``ds``.
"""
from WeatherRoutingTool.environmental_data.combinator import WeatherCombinator
from WeatherRoutingTool.environmental_data.communicator import WeatherCommunicator

__all__ = ['WeatherCombinator', 'WeatherCommunicator']
