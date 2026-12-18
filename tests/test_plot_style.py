"""The detector palette in AGENTS.md ("Detector colours") must match metrics/plot_style.py, its single source."""
import os
import re

from metrics.plot_style import DETECTOR_COLORS, DETECTOR_LABELS, DETECTOR_MARKERS, DETECTOR_ORDER

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROW = re.compile(r'^\| `(\w+)` \| (.+?) \| `(#[0-9a-fA-F]{6})` \| `(.)` \|$')


def agents_table():
    with open(os.path.join(REPO_DIR, 'AGENTS.md'), encoding='utf-8') as f:
        rows = [ROW.match(line.strip()) for line in f]
    return {m[1]: (m[2], m[3].lower(), m[4]) for m in rows if m}


def test_agents_md_palette_matches_plot_style():
    table = agents_table()
    code = {d: (DETECTOR_LABELS[d], DETECTOR_COLORS[d].lower(), DETECTOR_MARKERS[d]) for d in DETECTOR_ORDER}
    assert table == code


def test_palette_covers_every_algorithm_once():
    assert set(DETECTOR_COLORS) == set(DETECTOR_MARKERS) == set(DETECTOR_LABELS) == set(DETECTOR_ORDER)
    assert len(set(DETECTOR_COLORS.values())) == len(DETECTOR_COLORS)
    assert len(set(DETECTOR_MARKERS.values())) == len(DETECTOR_MARKERS)
