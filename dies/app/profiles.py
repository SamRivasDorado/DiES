"""
The Profiles tab of the app (Phase 4, 9 Dec 2026), without Streamlit: the fields that can
be profiled, the curves of a plot (a line and a field each) and their data, and how the
curves of a plot share its axes.

Sam's choices (9 Dec 2026):
- the profiles in their own tab, with a small map of reference, not under every map;
- any parameter along any line, and the curves grouped freely in plots (e.g. of five
  curves, two in one plot and three in another);
- how a plot shows its curves is chosen for each plot: one axis, two axes (two magnitudes,
  or one magnitude with very different values), stacked panels, or normalized curves.

A line is one of the shared profiles of the app (A–A′, B–B′...; st.session_state['profiles']);
a curve is the key '<line id>|<field label>'.
"""

import re
from collections import OrderedDict

import numpy as np

from dies.app import dynamic_views, figures, views

# How the curves of a plot share its axes
AXES = OrderedDict([
    ('auto', 'automatic'),
    ('one', 'one axis'),
    ('two', 'two axes (left and right)'),
    ('stacked', 'one panel per curve'),
    ('normalized', 'normalized (each curve ÷ its largest |value|)'),
])

# Values smaller than this (in the units of the plot: m, MPa, °) are numerical noise, drawn
# as 0: e.g. τ on the planes of the nodes that fail in mode I is 0, but comes out as 1e-16,
# and without this the axis would stretch that noise to its whole height (Sam, 9 Dec 2026)
NOISE = 1e-9


def single_fields():
    """
    The fields that can be profiled in the single model: label -> (field, source, factor,
    label), from the figures of every view (dies.app.views.VIEWS), each once.
    """
    fields = OrderedDict()
    for items in views.VIEWS.values():
        for item in items:
            for entry in item.profile:
                fields.setdefault(entry[3], entry)
    return fields


def dynamic_fields():
    """
    The fields that can be profiled in a step of the dynamic model: label -> (field,
    source, factor, label), from the outputs of the player plus θ and the step of the
    first failure.
    """
    fields = OrderedDict()
    for item in dynamic_views.OUTPUTS:
        for entry in item.profile:
            fields.setdefault(entry[3], entry)
    fields.setdefault('θ (°)', ('failure_theta', 'step', 1.0, 'θ (°)'))
    fields.setdefault('first failure (step)', ('first_failure_step', 'first', 1.0, 'first failure (step)'))
    return fields


def unit_of(label):
    """The unit of a field label, for grouping the curves by magnitude: 'σn (MPa, compression +)' -> 'MPa'."""
    found = re.findall(r'\(([^()]*)\)\s*$', label)
    return found[0].split(',')[0].strip() if found else ''


def curve_key(line_id, field):
    """The key of a curve: a line (its id) and a field (its label)."""
    return '%d|%s' % (line_id, field)


def parse_curve(key):
    """(line id, field label) of a curve key."""
    line, field = key.split('|', 1)
    return int(line), field


def line_name(lines, line_id):
    """The name (A, B...) of a line by its id, or None if it is not in the list."""
    for i, entry in enumerate(lines):
        if entry['id'] == line_id:
            return figures.profile_name(i)
    return None


def curve_label(lines, key):
    """The text of a curve, e.g. 'A–A′ · σn (MPa, compression +)'."""
    line_id, field = parse_curve(key)
    name = line_name(lines, line_id)
    return '%s–%s′ · %s' % (name, name, field) if name else field


def available_curves(lines, fields):
    """Every curve that can be drawn: each line (with two different ends) with each field."""
    return [curve_key(e['id'], field) for e in lines if (e['ax'], e['ay']) != (e['bx'], e['by'])
            for field in fields]


def curves_data(lines, keys, fields, values_for, n=200):
    """
    The data of the curves of a plot: a list of dicts with 'key', 'label' (of the
    legend), 'line' (A, B...), 'field', 'unit', 'distance', 'x', 'y' and 'values' (noise
    below NOISE set to 0). keys not drawable (a line or field no longer there) are left
    out. values_for(entry, A, B, n): the profile of field entry along A -> B, as
    (distance, x, y, values).
    """
    by_id = {e['id']: e for e in lines}
    curves = []
    for key in keys:
        line_id, field = parse_curve(key)
        line = by_id.get(line_id)
        if line is None or field not in fields or (line['ax'], line['ay']) == (line['bx'], line['by']):
            continue
        distance, x, y, values = values_for(fields[field], (line['ax'], line['ay']), (line['bx'], line['by']), n)
        values = np.asarray(values, dtype=float)
        values = np.where(np.abs(values) < NOISE, 0.0, values)
        curves.append({'key': key, 'label': curve_label(lines, key), 'line': line_name(lines, line_id),
                       'field': field, 'unit': unit_of(field), 'distance': np.asarray(distance), 'x': np.asarray(x),
                       'y': np.asarray(y), 'values': values})
    return curves


def layout(curves, axes='auto', right=None):
    """
    How the curves of a plot share its axes: (mode, right), mode one of 'one', 'two',
    'stacked' or 'normalized', right the keys of the curves on the right axis (mode 'two').
    'auto': one magnitude -> one axis; two magnitudes -> two axes (the second magnitude on
    the right); more -> one panel per curve. With 'two' and no curves chosen for the right
    axis: the second magnitude, or with one magnitude, the last curve.
    """
    units = list(OrderedDict.fromkeys(c['unit'] for c in curves))
    mode = axes
    if axes == 'auto':
        mode = 'one' if len(units) <= 1 else 'two' if len(units) == 2 else 'stacked'
    right = [key for key in (right or []) if key in {c['key'] for c in curves}]
    if mode == 'two' and not right and len(curves) > 1:
        right = ([c['key'] for c in curves if c['unit'] == units[1]] if len(units) >= 2 else [curves[-1]['key']])
    return mode, (right if mode == 'two' else [])


def single_values(run):
    """values_for of curves_data for the single model."""
    def values_for(entry, A, B, n):
        data = views.profile(run, _Item([entry]), A, B, n)
        return data['distance (m)'], data['x (m)'], data['y (m)'], data[entry[3]]
    return values_for


def dynamic_values(run, k):
    """values_for of curves_data for step k of the dynamic model."""
    def values_for(entry, A, B, n):
        data = dynamic_views.profile(run, k, _Item([entry]), A, B, n)
        return data['distance (m)'], data['x (m)'], data['y (m)'], data[entry[3]]
    return values_for


class _Item(object):
    # The fields of a profile, as views.profile and dynamic_views.profile take them
    def __init__(self, profile):
        self.profile = profile


def csv_text(curves):
    """The data of the curves of a plot as CSV text: one row per point of each curve."""
    import pandas as pd
    frames = [pd.DataFrame(OrderedDict([('curve', c['label']), ('distance (m)', c['distance']), ('x (m)', c['x']),
                                        ('y (m)', c['y']), ('value', c['values'])])) for c in curves]
    return pd.concat(frames, ignore_index=True).to_csv(index=False) if frames else ''
