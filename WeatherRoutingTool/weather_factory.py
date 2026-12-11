"""
Deprecated entry point of the weather module. Use ``WeatherRoutingTool.environmental_data.WeatherCommunicator`` instead.
"""
import warnings

from WeatherRoutingTool.environmental_data import WeatherCommunicator


class WeatherFactory:
    """
    Deprecated wrapper around ``WeatherCommunicator``, kept for existing scripts.
    """

    @staticmethod
    def get_weather(data_mode, file_path, departure_time, time_forecast, time_resolution, default_map, **kwargs):
        warnings.warn("WeatherFactory is deprecated, use "
                      "WeatherRoutingTool.environmental_data.WeatherCommunicator instead.",
                      DeprecationWarning, stacklevel=2)
        if data_mode == 'skip':
            return None
        return WeatherCommunicator(data_mode, file_path, departure_time, time_forecast, time_resolution, default_map,
                                   **kwargs)
