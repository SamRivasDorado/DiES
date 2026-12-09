"""
Figures of the DiES app that plotting.py does not have (Phase 4, Nov 2026), and the
rendering of any figure to image bytes. No Streamlit here.

- plot_model(scenario): sketch of the model before computing it: the grid, the layers
  with their properties, the crack and the surface.
- render(draw, fmt, dpi): draws a figure, saves it to bytes (png, pdf or svg) and closes it.
- add_overlays(figure, probes, profiles): marks the probes and the profile lines on a map,
  with their labels kept inside it.
- plot_profile(data, colour, title, **options): the line plot of a profile.

pyplot keeps a global state and is not safe when several threads draw at the same time
(Streamlit serves each session in its own thread), so every figure is drawn and saved
inside DRAW_LOCK.
"""

import io
from collections import OrderedDict
import math
import re
import threading

import matplotlib
matplotlib.use('Agg')       # figures are only rendered to images, never shown in a window
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib import patheffects

from Helper_functions import model_locators

# One figure at a time (see the module docstring)
DRAW_LOCK = threading.RLock()

# Colours of the layers in the sketch, from the top down (light, so that the crack and
# the labels can be read); repeated if there are more layers
LAYER_COLOURS = ['#E8E1D3', '#D6CBB5', '#C4B596', '#B3A07A', '#A08B62']


def render(draw, fmt='png', dpi=150):
    """
    Calls draw() (a function returning a matplotlib figure), saves the figure to bytes
    in fmt ('png', 'pdf' or 'svg') and closes it. Returns the bytes.
    """
    with DRAW_LOCK:
        figure = draw()
        try:
            buffer = io.BytesIO()
            figure.savefig(buffer, format=fmt, dpi=dpi, bbox_inches='tight')
            return buffer.getvalue()
        finally:
            plt.close(figure)


def _layer_label(layer):
    # Properties of a layer in plotting units, e.g. 'host rock: E 30 GPa, ν 0.25, ...'
    return ('%s: E %g GPa, ν %g, ρ %g kg/m³, μ′ %g, T %g MPa (C %g MPa)'
            % (layer['name'], round(layer['E']/1e9, 3), layer['nu'], round(layer['density'], 1),
               layer['friction'], round(layer['T']/1e6, 3), round(2*abs(layer['T'])/1e6, 3)))


def plot_model(scenario):
    """
    Sketch of a checked scenario (dies.Scenario) before computing it: the grid limits
    and its cells, the layers with their properties, the crack (red) with its tips and
    the surface (y = 0). Returns the figure.
    """
    data = scenario.data
    (x_min, x_max), (y_base, y_top) = data['grid']['x'], data['grid']['y']
    cell_x, cell_y = data['grid']['cell']
    width, height = x_max - x_min, y_top - y_base

    # Same proportions as the model, within a readable size
    aspect = height/width if width > 0 else 1
    figure = plt.figure(figsize=(8, max(3.0, min(8.0, 8*aspect + 1.2))), tight_layout=True)
    ax = figure.add_subplot(111)

    # Layers: each one from its top to the top of the next one (the last one to the base)
    layers = data['layers']
    tops = [layer['top'] for layer in layers]
    bottoms = tops[1:] + [y_base]
    for i, (layer, top, bottom) in enumerate(zip(layers, tops, bottoms)):
        top_in, bottom_in = min(top, y_top), max(bottom, y_base)
        if top_in <= bottom_in:
            continue
        ax.add_patch(Rectangle((x_min, bottom_in), width, top_in - bottom_in,
                               fc=LAYER_COLOURS[i % len(LAYER_COLOURS)], ec='none', zorder=0))
        ax.text(x_min + 0.01*width, top_in - 0.015*height, _layer_label(layer), ha='left', va='top',
                fontsize=8, zorder=3, bbox=dict(fc='white', ec='none', alpha=0.75, pad=1.5))
        if i > 0:
            ax.axhline(top, c='0.35', lw=1, ls='--', zorder=1)

    # Model limits and the size of one cell, drawn at the lower right corner
    ax.add_patch(Rectangle((x_min, y_base), width, height, fc='none', ec='0.2', lw=1.2, zorder=2))
    ax.add_patch(Rectangle((x_max - cell_x, y_base), cell_x, cell_y, fc='0.2', ec='none', zorder=2))
    # Number of nodes, from the grid the core builds (cheap: no stresses are computed)
    ny, nx = scenario.build_model().grid()[0].shape
    ax.text(x_max - 0.01*width, y_base + 0.02*height + cell_y,
            'cell %g × %g m · %d × %d nodes' % (cell_x, cell_y, nx, ny),
            ha='right', va='bottom', fontsize=8, zorder=3, bbox=dict(fc='white', ec='none', alpha=0.75, pad=1.5))

    # The crack and its tips. Only the model is drawn (Sam, 30 Nov 2026): the part of the
    # crack beyond the grid is clipped by the model limits (it still counts in the
    # computation, which uses the whole crack), with a note
    c = data['cracks'][0]
    (ux, uy), (lx, ly) = c['upper_tip'], c['lower_tip']
    limits = Rectangle((x_min, y_base), width, height, transform=ax.transData)
    line, = ax.plot((ux, lx), (uy, ly), c='red', lw=3, zorder=4, solid_capstyle='round')
    line.set_clip_path(limits)
    inside = [(x, y) for x, y in ((ux, uy), (lx, ly)) if x_min <= x <= x_max and y_base <= y <= y_top]
    if inside:
        ax.scatter(*zip(*inside), c='red', s=18, zorder=5)
    length = math.hypot(lx - ux, ly - uy)
    beyond = len(inside) < 2
    # Its name and length, next to the upper tip (or the upper end inside the model)
    anchor = (ux, min(uy, y_top))
    ax.annotate('%s (%g km%s)' % (c['name'], round(length/1e3, 3), '; it goes on beyond the model' if beyond else ''),
                anchor, xytext=(8, 4), textcoords='offset points', fontsize=9, color='darkred', va='bottom',
                zorder=5, bbox=dict(fc='white', ec='none', alpha=0.75, pad=1.5))

    # The surface, above the top of the grid
    ax.axhline(0, c='black', lw=1.5, zorder=2)
    margin = 0.04*height
    ax.set_xlim(x_min - 0.02*width, x_max + 0.02*width)
    ax.set_ylim(y_base - margin, max(0.0, y_top) + margin)
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title('%s · g = %g m/s² · lithostatic %s' % (data['name'], data['gravity'],
                                                         'on' if data['lithostatic'] else 'off'), fontsize=10)
    model_locators(ax, (x_min, x_max), (y_base, y_top))
    return figure


def plot_crack(scenario):
    """
    Profile of the crack walls (plotting.plot_crack_displacements) of a checked scenario,
    with its final driving stresses and E and v of the layer at its centre, as
    ScenarioResults.figure('crack_displacements'), but without computing the model.
    """
    from Modeling_functions import crack_layer_properties
    import plotting
    current_model = scenario.build_model()
    disc = scenario.build_crack(current_model)
    E, v = crack_layer_properties(current_model, disc.up_tip(), disc.low_tip())
    return plotting.plot_crack_displacements(disc, v, E)


# Colours of the probes and profiles, in the order they are added: on the maps (bright,
# with a black halo, readable on any colour map) and in the profile plots (darker, readable
# on white). The same index gives the same probe or profile in both.
MARK_COLOURS = ['white', '#00e5ff', '#ff4fd8', '#ffd400', '#7cfc00', '#ff9f1c']
LINE_COLOURS = ['#1f5fad', '#00838f', '#c2185b', '#b8860b', '#2e7d32', '#e65100']


def mark_colour(index):
    """Colour of probe or profile number index (from 0) on the maps."""
    return MARK_COLOURS[index % len(MARK_COLOURS)]


def line_colour(index):
    """Colour of profile number index (from 0) in its plot."""
    return LINE_COLOURS[index % len(LINE_COLOURS)]


def _inward_label(ax, point, text, colour, halo, beside=True):
    """
    Writes text next to point, on the side towards the centre of the axes, so that it
    always stays inside the map (Sam, 27 Nov 2026: a label at the right edge ran out of it).
    beside: diagonally beside the point (the ends of a profile); otherwise just above or
    below it (the probes, so that the labels of two probes side by side do not run together).
    """
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    upper = point[1] > (y0 + y1)/2
    if beside:
        right = point[0] > (x0 + x1)/2
        dx, ha = (-5, 'right') if right else (5, 'left')
    else:
        # Centred on the point, unless it is near a side of the map
        third = (point[0] - x0)/(x1 - x0) if x1 != x0 else 0.5
        dx, ha = 0, ('left' if third < 0.1 else 'right' if third > 0.9 else 'center')
    dy = -7 if upper else 7
    ax.annotate(text, point, xytext=(dx, dy), textcoords='offset points', ha=ha, va='top' if upper else 'bottom',
                color=colour, fontsize=10, fontweight='bold', zorder=21, annotation_clip=True, **halo)


def add_overlays(figure, probes=(), profiles=()):
    """
    Marks the probes and the profiles on a map figure (its first axes), on top of everything:
    probes: (x, y, label) of each probe (the node used), a circle with its label;
    profiles: ((xa, ya), (xb, yb), label) of each profile, a dashed line with its ends
    labelled <label> and <label>′ (A and A′, B and B′...; Sam, 30 Nov 2026). The n-th probe or profile gets the n-th colour of
    MARK_COLOURS. The labels are kept inside the axes. Returns the figure.
    """
    ax = figure.axes[0]
    limits = ax.get_xlim(), ax.get_ylim()
    halo = dict(path_effects=[patheffects.withStroke(linewidth=3, foreground='black')])
    for i, ((xa, ya), (xb, yb), label) in enumerate(profiles):
        colour = mark_colour(i)
        ax.plot((xa, xb), (ya, yb), c=colour, lw=1.8, ls='--', zorder=20, **halo)
        _inward_label(ax, (xa, ya), label, colour, halo)
        _inward_label(ax, (xb, yb), label + '′', colour, halo)
    for i, (x, y, label) in enumerate(probes):
        colour = mark_colour(i)
        ax.scatter([x], [y], s=70, facecolors=colour, edgecolors='black', linewidths=1.5, zorder=22)
        _inward_label(ax, (x, y), label, colour, halo, beside=False)
    # The marks must not change the limits of the map
    ax.set_xlim(limits[0]) ; ax.set_ylim(limits[1])
    return figure


# Options of the profile plots (Sam, 27 Nov 2026), and their defaults
PROFILE_OPTIONS = {'major_grid': True, 'minor_grid': False, 'axis_labels': True, 'line_width': 1.8, 'markers': False}


def profile_name(index):
    """Name of profile number index (from 0): A, B, ... Z, then AA, AB..."""
    name = ''
    index += 1
    while index:
        index, rest = divmod(index - 1, 26)
        name = chr(65 + rest) + name
    return name


# Plain names of the fields -> mathtext, for the figures (Sam, 30 Nov 2026: subscripts
# wherever they belong). The tables and widgets of the app keep the plain names.
_GREEK = {'σ': r'\sigma', 'τ': r'\tau', 'θ': r'\theta'}


def math_label(text):
    """
    A field label with its subscripts in mathtext: 'σxx (MPa)' -> '$\\sigma_{xx}$ (MPa)',
    'σn', 'σ1', 'τmax', 'θ', 'ux', '|u|', 'r / r_c'... Other text is kept as it is.
    """
    text = re.sub(r'([στθ])([A-Za-z0-9]*)', lambda m: '$' + _GREEK[m.group(1)]
                  + ('_{' + m.group(2) + '}' if m.group(2) else '') + '$', text)
    text = re.sub(r'\bu([xyz])\b', r'$u_\1$', text)
    text = text.replace('|u|', '$|u|$').replace('r / r_c', '$r\\,/\\,r_c$')
    return text


def plot_profile(data, colour=LINE_COLOURS[0], title=None, distance_label='distance (m)', name='A', **options):
    """
    Line plot of a profile (dies.app.views.profile): one panel per field, against the
    distance from its start, in colour. name: of the profile (A, B...), for the x axis.
    options (PROFILE_OPTIONS): major_grid, minor_grid, axis_labels (the axis titles;
    without them, the field is written inside its panel), line_width, markers (one per
    sampled point). The field labels get their subscripts (math_label). Returns the figure.
    """
    style = dict(PROFILE_OPTIONS)
    style.update(options)
    fields = [label for label in data if label not in (distance_label, 'x (m)', 'y (m)')]
    figure, axes = plt.subplots(len(fields), 1, figsize=(5, 1.9*len(fields) + 0.9), sharex=True, squeeze=False,
                                tight_layout=True)
    for ax, label in zip(axes[:, 0], fields):
        ax.plot(data[distance_label], data[label], c=colour, lw=style['line_width'],
                marker='o' if style['markers'] else None, markersize=2.5)
        if not np.isfinite(np.asarray(data[label], dtype=float)).any():
            # Nothing to draw (e.g. the failure fields along a line where no node fails yet)
            ax.set_xlim(0, float(np.nanmax(data[distance_label])) or 1.0)
            ax.set_yticks([])
            ax.text(0.5, 0.5, 'No values along this line', transform=ax.transAxes, ha='center', va='center',
                    fontsize=9, color='0.4')
        # Grids: major and minor lines, each one optional
        if style['minor_grid']:
            ax.minorticks_on()
            ax.grid(which='minor', alpha=0.15, lw=0.5)
        if style['major_grid']:
            ax.grid(which='major', alpha=0.35)
        ax.tick_params(labelsize=8)
        if style['axis_labels']:
            ax.set_ylabel(math_label(label), fontsize=9)
        else:
            # The name of the field inside the panel, at its upper left corner
            ax.text(0.01, 0.97, math_label(label), transform=ax.transAxes, ha='left', va='top', fontsize=8,
                    bbox=dict(fc='white', ec='none', alpha=0.8, pad=1))
    if style['axis_labels']:
        axes[-1, 0].set_xlabel('Distance from %s (m)' % name, fontsize=9)
    if title:
        axes[0, 0].set_title(title, fontsize=10, color=colour, fontweight='bold')
    return figure


# Colours of the curves of a profile plot, in order (distinct on a white background)
CURVE_COLOURS = ['#1f5fad', '#d1495b', '#00838f', '#e08e0b', '#6a4c93', '#2e7d32', '#8c564b', '#c2185b',
                 '#455a64', '#b8860b']


def curve_colour(index):
    """Colour of curve number index of a profile plot."""
    return CURVE_COLOURS[index % len(CURVE_COLOURS)]


def _style_axis(ax, style):
    # Grids and tick labels of a panel of a profile plot
    if style['minor_grid']:
        ax.minorticks_on()
        ax.grid(which='minor', alpha=0.15, lw=0.5)
    if style['major_grid']:
        ax.grid(which='major', alpha=0.35)
    ax.tick_params(labelsize=8)
    # No offset or multiplier on the axis (such as '1e-16' over it): the values as they are
    try:
        ax.ticklabel_format(axis='y', useOffset=False)
    except AttributeError:
        pass


def _axis_label(curves):
    # The label of an axis: the field if all its curves show the same one, else the unit
    fields = list(OrderedDict.fromkeys(c['field'] for c in curves))
    if len(fields) == 1:
        return math_label(fields[0])
    units = list(OrderedDict.fromkeys(c['unit'] for c in curves))
    return ', '.join(u for u in units if u) or 'value'


def plot_curves(curves, mode='one', right=(), **options):
    """
    A plot of the Profiles tab (Phase 4, 9 Dec 2026): the curves (dies.app.profiles.curves_data,
    each a line and a field) against the distance along their line, in the colours of
    CURVE_COLOURS. mode (dies.app.profiles.layout): 'one' (one axis), 'two' (the curves of
    right on a second axis, at the right), 'stacked' (one panel per curve) or 'normalized'
    (each curve divided by its largest |value|, given in the legend). options: as
    plot_profile (grids, axis labels, sampled points, line width). The legend goes under
    the plot. Returns the figure.
    """
    style = dict(PROFILE_OPTIONS)
    unknown = set(options) - set(style)
    if unknown:
        raise ValueError('unknown profile option(s): ' + ', '.join(sorted(unknown)))
    style.update(options)
    colours = {c['key']: curve_colour(i) for i, c in enumerate(curves)}
    draw = dict(lw=style['line_width'], marker='o' if style['markers'] else None, markersize=2.5)

    def line(ax, c, values=None, label=None):
        return ax.plot(c['distance'], c['values'] if values is None else values, c=colours[c['key']],
                       label=label or c['label'], **draw)[0]

    handles = []
    if mode == 'stacked' and curves:
        figure, axes = plt.subplots(len(curves), 1, figsize=(7, 1.7*len(curves) + 1.1), sharex=True, squeeze=False,
                                    tight_layout=True)
        axes = list(axes[:, 0])
        for ax, c in zip(axes, curves):
            handles.append(line(ax, c))
            _style_axis(ax, style)
            if style['axis_labels']:
                ax.set_ylabel(math_label(c['field']), fontsize=9)
            # The line of the curve inside its panel
            ax.text(0.01, 0.95, '%s–%s′' % (c['line'], c['line']), transform=ax.transAxes, ha='left', va='top',
                    fontsize=8, color=colours[c['key']], fontweight='bold',
                    bbox=dict(fc='white', ec='none', alpha=0.8, pad=1))
    else:
        figure = plt.figure(figsize=(7, 3.6), tight_layout=True)
        ax = figure.add_subplot(111)
        axes = [ax]
        if mode == 'normalized':
            for c in curves:
                peak = np.nanmax(np.abs(c['values'])) if np.isfinite(c['values']).any() else 0.0
                values = c['values']/peak if peak > 0 else c['values']
                unit = (' ' + c['unit']) if c['unit'] else ''
                handles.append(line(ax, c, values, '%s (max |value| %.3g%s)' % (c['label'], peak, unit)))
            if style['axis_labels']:
                ax.set_ylabel('normalized (÷ max |value|)', fontsize=9)
            _style_axis(ax, style)
        else:
            left = [c for c in curves if c['key'] not in right]
            on_right = [c for c in curves if c['key'] in right] if mode == 'two' else []
            if mode != 'two':
                left = curves
            handles += [line(ax, c) for c in left]
            _style_axis(ax, style)
            if style['axis_labels'] and left:
                ax.set_ylabel(_axis_label(left), fontsize=9)
            if on_right:
                ax2 = ax.twinx()
                handles += [line(ax2, c) for c in on_right]
                ax2.tick_params(labelsize=8)
                try:
                    ax2.ticklabel_format(axis='y', useOffset=False)
                except AttributeError:
                    pass
                if style['axis_labels']:
                    ax2.set_ylabel(_axis_label(on_right), fontsize=9)
                # The tick labels of each axis in the colour of its first curve, to tell them apart
                ax.tick_params(axis='y', colors=colours[left[0]['key']] if left else 'black')
                ax2.tick_params(axis='y', colors=colours[on_right[0]['key']])
    if not any(np.isfinite(c['values']).any() for c in curves):
        axes[0].text(0.5, 0.5, 'No values along these lines', transform=axes[0].transAxes, ha='center',
                     va='center', fontsize=9, color='0.4')
    if style['axis_labels']:
        axes[-1].set_xlabel('Distance along the line (m)', fontsize=9)
    if handles:
        figure.legend(handles=handles, loc='lower center', ncol=min(len(handles), 2), fontsize=8, frameon=False,
                      bbox_to_anchor=(0.5, 0.0))
        # Room for the legend under the plot
        rows = (len(handles) + 1)//2
        figure.tight_layout(rect=(0, 0.06*rows + 0.02 if mode != 'stacked' else 0.035*rows + 0.01, 1, 1))
    return figure
