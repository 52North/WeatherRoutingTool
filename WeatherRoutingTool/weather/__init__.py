"""
Prepare and provide weather and ocean data for the weather routing.

Other modules of the Weather Routing Tool access weather data only through ``WeatherCommunicator``, which stores
the data as ``xarray.Dataset`` in the attribute ``ds``.
"""
from WeatherRoutingTool.weather.combinator import WeatherCombinator
from WeatherRoutingTool.weather.communicator import WeatherCommunicator

__all__ = ['WeatherCombinator', 'WeatherCommunicator']
