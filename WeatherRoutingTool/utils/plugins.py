"""
Plugins of the WRT: classes that other packages provide via entry points
(https://packaging.python.org/en/latest/specifications/entry-points/).

The names of the entry point groups are part of the public API: plugin packages register their classes under these
names, so they must not change when code is moved.
"""
from importlib.metadata import EntryPoint, entry_points
from typing import Optional

from WeatherRoutingTool.utils.errors import WRTConfigError

#: entry point group of ship models (consumption models), selected by ``BOAT_TYPE``
SHIP_ENTRY_POINT_GROUP = 'WeatherRoutingTool.ships'

#: entry point group of environmental data providers
PROVIDER_ENTRY_POINT_GROUP = 'WeatherRoutingTool.environmental_data_providers'


def plugin_entry_points(group: str) -> dict[str, EntryPoint]:
    """
    Return the installed plugins of an entry point group.

    :param group: entry point group
    :type group: str
    :return: plugin name → entry point
    :rtype: dict
    """
    return {entry_point.name: entry_point for entry_point in entry_points(group=group)}


def load_plugin(name: str, group: str, kind: str, base_class: Optional[type] = None) -> type:
    """
    Load the class of a plugin.

    :param name: name of the plugin (name of the entry point)
    :type name: str
    :param group: entry point group
    :type group: str
    :param kind: kind of plugin, for messages (e.g. ``'ship type'``)
    :type kind: str
    :param base_class: class the plugin must be a subclass of, or None for no check
    :type base_class: type or None
    :return: class of the plugin
    :rtype: type
    :raises WRTConfigError: if there is no such plugin or it is not a subclass of ``base_class``
    """
    plugins = plugin_entry_points(group)
    if name not in plugins:
        raise WRTConfigError(f"Could not load {kind} '{name}' from any plugin (entry point group '{group}'). "
                             f"Installed plugins: {sorted(plugins)}")
    plugin_class = plugins[name].load()
    if base_class is not None and not (isinstance(plugin_class, type) and issubclass(plugin_class, base_class)):
        raise WRTConfigError(f"The {kind} '{name}' is not a subclass of {base_class.__name__}")
    return plugin_class
