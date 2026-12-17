from collections import defaultdict
from datetime import datetime
import os

import pytest
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure


class ShipModelReport:
    """
    PDF report with the monitoring plots of the generic ship-model tests in ``tests/ship/test_ship.py``.

    Figures are collected during the test session and written at its end, so that the report has the same structure
    independent of the order in which the tests run:

    - title page with table of contents
    - one section per tested dependence (e.g. ``1 Speed dependence``), in the order in which they are first reported
    - one subsection per tested ship model (e.g. ``1.1 direct_power_method``), in alphabetical order

    The section heading is drawn on the first page of a section, the subsection heading on every page of a model.
    """

    TITLE = "Monitoring plots of the generic ship-model tests"
    SECTION_HEIGHT = 0.6  # space for a section heading [inch]
    SUBSECTION_HEIGHT = 0.45  # space for a subsection heading [inch]
    CAPTION_HEIGHT = 0.35  # space for the caption below the subsection heading [inch]

    def __init__(self, path):
        self.path = path
        self.figures = {}  # section -> model -> list of figures

    def add(self, section, model, fig):
        """
        Add a figure to the report.

        :param section: name of the tested dependence
        :type section: str
        :param model: name of the tested ship model (boat type)
        :type model: str
        :param fig: figure to add
        :type fig: matplotlib.figure.Figure
        """
        self.figures.setdefault(section, {}).setdefault(model, []).append(fig)

    def numbered_sections(self):
        """
        Iterate over the sections and models in the order of the report.

        :return: tuples (section number, section, list of (subsection number, model, figures))
        :rtype: generator
        """
        for i_section, (section, models) in enumerate(self.figures.items(), start=1):
            subsections = [(f"{i_section}.{i_model}", model, models[model])
                           for i_model, model in enumerate(sorted(models), start=1)]
            yield str(i_section), section, subsections

    def title_page(self):
        """
        Title page with date and table of contents (A4 portrait).

        :rtype: matplotlib.figure.Figure
        """
        fig = Figure(figsize=(8.27, 11.69))
        fig.text(0.1, 0.9, self.TITLE, fontsize=18, weight="bold")
        fig.text(0.1, 0.87, f"generated on {datetime.now():%Y-%m-%d %H:%M}", fontsize=10, color="gray")
        fig.text(0.1, 0.8, "Contents", fontsize=14, weight="bold")

        y = 0.76
        if not self.figures:
            fig.text(0.1, y, "No monitoring plots were generated.", fontsize=11)
        for number, section, subsections in self.numbered_sections():
            fig.text(0.1, y, f"{number}  {section}", fontsize=11, weight="bold")
            y -= 0.025
            for sub_number, model, _ in subsections:
                fig.text(0.14, y, f"{sub_number}  {model}", fontsize=10)
                y -= 0.022
            y -= 0.01
        return fig

    def add_headings(self, fig, model, subsection, section=None):
        """
        Make room at the top of ``fig`` and draw the subsection heading and, optionally, the section heading. The
        figure's suptitle would overlap the headings; it is therefore replaced by a caption below the subsection
        heading, without the leading ``<model>: ``.

        :param fig: figure to add the headings to
        :type fig: matplotlib.figure.Figure
        :param model: name of the ship model shown in ``fig``
        :type model: str
        :param subsection: subsection heading, e.g. ``1.1 direct_power_method``
        :type subsection: str
        :param section: section heading, e.g. ``1 Speed dependence``; ``None`` for no section heading
        :type section: str or None
        """
        caption = fig.get_suptitle()
        if caption:
            fig.suptitle("")
            caption = caption.removeprefix(f"{model}: ")

        width, height = fig.get_size_inches()
        head = (self.SUBSECTION_HEIGHT + (self.SECTION_HEIGHT if section else 0.)
                + (self.CAPTION_HEIGHT if caption else 0.))
        total = height + head
        fig.set_size_inches(width, total)

        y = 1. - 0.15 / total
        if section:
            fig.text(0.02, y, section, fontsize=16, weight="bold", va="top")
            y -= self.SECTION_HEIGHT / total
        fig.text(0.02, y, subsection, fontsize=13, weight="bold", va="top")
        if caption:
            y -= self.SUBSECTION_HEIGHT / total
            fig.text(0.02, y, caption, fontsize=10, style="italic", va="top")
        fig.tight_layout(rect=(0., 0., 1., height / total))

    def write(self):
        """Write all collected figures to the pdf file at ``self.path``."""
        dirname = os.path.dirname(self.path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)

        with PdfPages(self.path) as pdf:
            pdf.infodict()["Title"] = self.TITLE
            pdf.savefig(self.title_page())
            for number, section, subsections in self.numbered_sections():
                section_heading = f"{number}  {section}"
                for sub_number, model, figures in subsections:
                    for fig in figures:
                        self.add_headings(fig, model, f"{sub_number}  {model}", section_heading)
                        section_heading = None
                        pdf.savefig(fig)


@pytest.fixture(scope="session")
def ship_report(request):
    """
    Report to which the generic ship-model tests add their monitoring plots, or ``None`` if the command-line option
    ``--ship_report PATH`` is not given. The pdf is written to PATH at the end of the test session.

    :rtype: ShipModelReport or None
    """
    path = request.config.getoption("ship_report")
    if path is None:
        yield None
        return
    report = ShipModelReport(path)
    yield report
    report.write()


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
