"""
The Profiles tab (Phase 4, 9 Dec 2026), in the Single model and in the Dynamic model.

Sam's design (9 Dec 2026): the profiles get their own tab, instead of sharing the page
with the maps. At the top, a small map of reference with the lines, and the table of the
lines (A–A′, B–B′..., shared by the whole app and drawn on every map); below, the plots,
two per row. Each plot has its own curves, each one a line and a parameter (e.g.
"A–A′ · uy" and "B–B′ · uy" in one plot, "A–A′ · σn" in another), and its own way of
sharing the axes (one axis, two axes, one panel per curve, or normalized), plot options
and CSV. In the dynamic model, the plots are those of one step, chosen with a slider kept
in step with the player.

The logic (fields, curves, axes) is in dies/app/profiles.py; the figure, figures.plot_curves.
"""

import json
import streamlit as st

from dies.app import compute, figures, profiles
from dies.app.ui import common, result_view


def _k(context, name):
    # Key of a widget of the tab: 'Profiles.<name>' (single model) or 'DynProfiles.<name>'
    return context + '.' + name


def _plots(context):
    """The plots of the tab, in the session state (one list per model: their fields differ)."""
    return st.session_state.setdefault('profile_plots:' + context, [])


def _add_plot(context, curves):
    # Callback of Add plot: a new plot with the given curves and the default options
    st.session_state['profile_plots_next'] = st.session_state.get('profile_plots_next', 0) + 1
    plot = {'id': st.session_state['profile_plots_next'], 'curves': list(curves), 'axes': 'auto', 'right': []}
    plot.update(figures.PROFILE_OPTIONS)
    _plots(context).append(plot)


def _remove_plot(context, ident):
    # Callback of the Remove button of a plot
    st.session_state['profile_plots:' + context] = [p for p in _plots(context) if p['id'] != ident]


def _store(plot, field, key):
    # Callback of a widget of a plot: its value goes to the plot
    plot[field] = st.session_state[key]


def render(context, run_state, run_key, fields, values_for, background, tag, step_slider=None):
    """
    Draws the tab. context: 'Profiles' (single model) or 'DynProfiles' (dynamic model), the
    prefix of the widget keys; run_state: the run (dies.app.compute.run); run_key: its cache
    key; fields: label -> field entry (profiles.single_fields or dynamic_fields);
    values_for: the profile of a field along a line (profiles.single_values or
    dynamic_values); background: OrderedDict label -> draw() of the maps that can be the
    small map of reference; tag: what the plots show (part of their cache keys and CSV
    names, e.g. 'single' or 'step12'); step_slider: in the dynamic model, a function that
    draws the step slider (called at the top).
    """
    run = run_state['results']
    if step_slider is not None:
        step_slider()

    # The small map of reference and the table of the lines
    left, right = st.columns([1, 1.6], gap='medium')
    with left:
        chosen = st.selectbox('Map of reference', list(background), key=_k(context, 'background'))
        _, profile_marks = result_view.marks(run)
        label = json.dumps({'map': chosen, 'tag': tag, 'lines': profile_marks}, default=list)
        common.show_png(compute.figure_bytes('reference:' + context, run_key, label, 'png', common.SCREEN_DPI,
                                             lambda: figures.add_overlays(background[chosen](), [], profile_marks)))
    with right:
        result_view.profile_lines(context, run)

    lines = result_view._items('profiles')
    available = profiles.available_curves(lines, fields)
    st.divider()
    # A new plot starts with one curve: the next line (plot 1 line A, plot 2 line B...) and
    # uy in the single model (the surface profile of Sam's grabens), else the first field
    field = 'uy (m)' if 'uy (m)' in fields else next(iter(fields))
    drawable = [e for e in lines if (e['ax'], e['ay']) != (e['bx'], e['by'])]
    default = []
    if available:
        line = drawable[len(_plots(context)) % len(drawable)]
        default = [profiles.curve_key(line['id'], field)]
    common.section_header(
        'Plots', 'Each plot has its own curves, each a line and a parameter (e.g. A–A′ · uy and B–B′ · uy in one '
        'plot, A–A′ · σn in another), and its own axes: automatic (one magnitude, one axis; two, two axes; more, '
        'one panel per curve), one axis, two axes (choose the curves of the right one; also for one magnitude '
        'whose curves have very different values), one panel per curve, or normalized (each curve divided by its '
        'largest |value|). A new plot starts with one curve on the next line.', 'Add plot',
        _k(context, 'add_plot'), _add_plot, args=(context, default), disabled=not available,
        button_help=None if available else 'Add a line first')
    plots = _plots(context)
    if not available or not plots:
        return
    labels = {key: profiles.curve_label(lines, key) for key in available}
    for start in range(0, len(plots), 2):
        columns = st.columns(2)
        for column, (index, plot) in zip(columns, list(enumerate(plots))[start:start + 2]):
            with column.container(border=True):
                _plot_card(context, run_key, tag, plot, index, lines, fields, values_for, available, labels)


def _plot_card(context, run_key, tag, plot, index, lines, fields, values_for, available, labels):
    """One plot: its curves, how they share the axes, its options, the figure and its CSV."""
    key = lambda name: _k(context, 'plot%d.%s' % (plot['id'], name))
    # Curves no longer drawable (a line removed) are dropped from the plot
    plot['curves'] = [c for c in plot['curves'] if c in available]
    plot['right'] = [c for c in plot.get('right', []) if c in plot['curves']]
    st.markdown('**Plot %d**' % (index + 1))
    st.session_state[key('curves')] = plot['curves']
    st.multiselect('Curves', available, key=key('curves'), format_func=labels.get,
                   on_change=_store, args=(plot, 'curves', key('curves')), placeholder='Choose line · parameter')
    c1, c2 = st.columns([1.6, 1], vertical_alignment='bottom')
    st.session_state[key('axes')] = plot['axes']
    c1.selectbox('Axes', list(profiles.AXES), key=key('axes'), format_func=profiles.AXES.get,
                 on_change=_store, args=(plot, 'axes', key('axes')),
                 help='Automatic: one magnitude, one axis; two, two axes; more, one panel per curve. Two axes also '
                      'help with one magnitude whose curves have very different values; normalized curves too')
    with c2:
        result_view.plot_options_popover(context, 'plot%d' % plot['id'], plot)
    curves = profiles.curves_data(lines, plot['curves'], fields, values_for)
    mode, right = profiles.layout(curves, plot['axes'], plot['right'])
    if plot['axes'] == 'two' and len(curves) > 1:
        # Which curves go on the right axis (by default the second magnitude, or the last curve)
        st.session_state[key('right')] = right
        st.multiselect('On the right axis', [c['key'] for c in curves], key=key('right'), format_func=labels.get,
                       on_change=_store, args=(plot, 'right', key('right')))
    if not curves:
        st.caption('Choose at least one curve.')
    else:
        options = {name: plot[name] for name in figures.PROFILE_OPTIONS}
        label = json.dumps([tag, mode, right, options,
                            [(c['key'], c['label'], float(c['distance'][-1])) for c in curves],
                            [(e['id'], e['ax'], e['ay'], e['bx'], e['by']) for e in lines]], sort_keys=True)
        png = compute.figure_bytes('profiles:' + context, run_key, label, 'png', common.SCREEN_DPI,
                                   lambda: figures.plot_curves(curves, mode, right, **options))
        common.show_png(png)
    d1, d2 = st.columns(2)
    if curves:
        d1.download_button('CSV', profiles.csv_text(curves), file_name='plot%d_%s.csv' % (index + 1, tag),
                           mime='text/csv', key=key('csv'), on_click='ignore', width='stretch')
    d2.button('Remove plot', key=key('remove'), on_click=_remove_plot, args=(context, plot['id']), width='stretch')
