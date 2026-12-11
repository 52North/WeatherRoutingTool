from importlib.metadata import EntryPoint

import pytest

import WeatherRoutingTool.utils.plugins as plugins_module
from WeatherRoutingTool.utils.errors import WRTConfigError
from WeatherRoutingTool.utils.plugins import SHIP_ENTRY_POINT_GROUP, load_plugin, plugin_entry_points


class _Base:
    pass


class _Plugin(_Base):
    pass


@pytest.fixture
def installed(monkeypatch):
    """Fake installed plugins, one of them in another group."""
    entry_points = [EntryPoint('plugin', f'{__name__}:_Plugin', SHIP_ENTRY_POINT_GROUP),
                    EntryPoint('other', 'builtins:dict', SHIP_ENTRY_POINT_GROUP),
                    EntryPoint('elsewhere', f'{__name__}:_Plugin', 'another.group')]
    monkeypatch.setattr(plugins_module, 'entry_points',
                        lambda group: [ep for ep in entry_points if ep.group == group])


def test_plugin_entry_points(installed):
    """
    Test that only the plugins of the given group are listed.
    """
    assert sorted(plugin_entry_points(SHIP_ENTRY_POINT_GROUP)) == ['other', 'plugin']


def test_load_plugin(installed):
    """
    Test that the class of a plugin is loaded, with and without check of the base class.
    """
    assert load_plugin('plugin', SHIP_ENTRY_POINT_GROUP, 'ship type', base_class=_Base) is _Plugin
    assert load_plugin('other', SHIP_ENTRY_POINT_GROUP, 'ship type') is dict


def test_load_plugin_errors(installed):
    """
    Test the errors for unknown plugins, plugins of other groups and plugins that are not subclasses of the base
    class.
    """
    with pytest.raises(WRTConfigError, match="Could not load ship type 'nope'"):
        load_plugin('nope', SHIP_ENTRY_POINT_GROUP, 'ship type')
    with pytest.raises(WRTConfigError, match="Could not load ship type 'elsewhere'"):
        load_plugin('elsewhere', SHIP_ENTRY_POINT_GROUP, 'ship type')
    with pytest.raises(WRTConfigError, match='not a subclass of _Base'):
        load_plugin('other', SHIP_ENTRY_POINT_GROUP, 'ship type', base_class=_Base)
