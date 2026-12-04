import warnings
from unittest.mock import patch

import pytest

import cli


def test_filter_warnings_applied_before_execute_routing(tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text("{}")

    def emit_warning(*_args, **_kwargs):
        warnings.warn("test routing warning", UserWarning)

    with (
        patch.object(cli, "set_up_logging"),
        patch.object(cli.Config, "assign_config", return_value=object()),
        patch.object(cli.ShipConfig, "assign_config", return_value=object()),
        patch.object(cli, "execute_routing", side_effect=emit_warning),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always")
        with pytest.raises(SystemExit) as exc_info:
            cli.main(["-f", str(cfg), "--filter-warnings", "ignore"])

    assert exc_info.value.code == 0
    assert len(caught) == 0
