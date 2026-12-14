from collections import defaultdict


def pytest_collection_modifyitems(items):
    """
    Store the boat type of every test parametrized with ``boat_type`` (see ``pytest_generate_tests`` in
    ``tests/ship/test_ship.py``) in ``item.user_properties`` so that it ends up in the test reports.
    """
    for item in items:
        callspec = getattr(item, "callspec", None)
        if callspec is not None and "boat_type" in callspec.params:
            item.user_properties.append(("boat_type", callspec.params["boat_type"]))


def pytest_terminal_summary(terminalreporter):
    """Add a summary of the boat types that were tested by the generic ship-model tests to the terminal output."""
    results = defaultdict(lambda: defaultdict(int))
    for outcome in ("passed", "failed", "skipped", "error"):
        for report in terminalreporter.stats.get(outcome, []):
            boat_type = dict(getattr(report, "user_properties", [])).get("boat_type")
            if boat_type is not None:
                results[boat_type][outcome] += 1

    if not results:
        return
    terminalreporter.write_sep("=", "generic ship-model tests per boat type")
    for boat_type, counts in sorted(results.items()):
        terminalreporter.write_line(f"{boat_type:<20} " + ", ".join(f"{n} {o}" for o, n in counts.items()))
