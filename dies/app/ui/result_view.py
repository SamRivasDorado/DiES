"""
One view of the results of the Single model (Phase 4, step 2, Nov 2026; layout of Sam's
sketch of 27 Nov 2026): a selector of its figures and the drawing options, the figure,
under it the table of the probes, and under that the profiles, two per row. Probes and
profiles are added with buttons (none at first) and removed one by one. The figures and
what they take are listed in dies/app/views.py.

State:
- Every tab of Streamlit is drawn at every run of the script, so each view has its own
  widgets (keys start with the name of the view). The option widgets are always drawn,
  and disabled when the figure does not take them, so that their values are kept when
  switching between figures.
- The probes and profiles are shared by all the views: their positions live in
  st.session_state['probes'] and ['profiles'] (lists of dicts, each with an id). The
  widgets of each view are set from those lists before they are drawn, and write back to
  them when changed (on_change), so that a probe moved in one view is moved in all. The
  probes are edited in their table (st.data_editor): its edits are applied to the list
  (views.apply_table_edits) and a version number in the keys of the tables makes every
  view draw its table again from the list.
"""

import json
import re
from collections import OrderedDict

import numpy as np
import pandas as pd
import streamlit as st

from dies.app import compute, figures, session, views
from dies.app.ui import common


def _key(view, name):
    # Key of a widget of a view, e.g. 'Stresses.cmap'
    return view + '.' + name


# ------------------------------------------------------------------- drawing options

def _spacing_label(spacing, cell):
    # Text of an arrow spacing: 'default' or 'every 3 nodes (300 m)'
    if not spacing:
        return 'default (as dies run)'
    return 'every node (%g m)' % cell if spacing == 1 else 'every %d nodes (%g m)' % (spacing, spacing*cell)


def drawing_options(view, item, cell):
    """
    The drawing options of a view, in an expander. Returns a dict with the options of
    plotting.STYLE_DEFAULTS, 'step' and 'arrow_spacing' (None where automatic or not set).
    cell: the smallest spacing of the grid nodes, in m (for the labels of the arrow spacing).
    """
    k = lambda name: _key(view, name)
    takes = lambda name: name in item.options
    unit = (' (' + item.unit + ')') if item.unit else ''
    options = {}
    with st.expander('Drawing options', expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            options['cmap'] = st.selectbox('Colour map', views.COLOUR_MAPS, key=k('cmap'), disabled=not takes('cmap'),
                                           format_func=lambda name: name or 'figure default') or None
            options['center_zero'] = st.checkbox('Colours centred on 0', key=k('center_zero'),
                                                 disabled=not takes('center_zero'),
                                                 help='Symmetric colours around 0: with a diverging map (RdBu_r, '
                                                      'coolwarm, seismic), tension and compression get opposite '
                                                      'colours and 0 is white')
        with c2:
            manual = st.checkbox('Manual colour limits', key=k('manual_limits'), disabled=not takes('limits'))
            low, high = st.columns(2)
            vmin = low.number_input('min' + unit, key=k('vmin'), value=None, format='%g', disabled=not manual)
            vmax = high.number_input('max' + unit, key=k('vmax'), value=None, format='%g', disabled=not manual)
            options['limits'] = None
            if takes('limits') and manual:
                if vmin is None or vmax is None or not vmin < vmax:
                    st.caption('Give min < max to use them.')
                else:
                    options['limits'] = (vmin, vmax)
        with c3:
            options['contours'] = st.checkbox('Contours', key=k('contours'), value=True,
                                              disabled=not takes('contours'))
            options['contour_labels'] = st.checkbox('Contour labels', key=k('contour_labels'), value=True,
                                                    disabled=not (takes('contour_labels') and options['contours']))
            manual_step = st.checkbox('Manual contour step', key=k('manual_step'), disabled=not takes('step'))
            step = st.number_input('step' + unit, key=k('step'), value=None, format='%g',
                                   disabled=not (takes('step') and manual_step))
            options['step'] = step if (takes('step') and manual_step and step and step > 0) else None
        with c4:
            options['info_box'] = st.selectbox('Text box', views.INFO_BOX_PLACES, key=k('info_box'),
                                               format_func=views.INFO_BOX_LABELS.get, disabled=not takes('info_box'),
                                               help='The box with the driving stresses (and the material)')
            options['arrow_scale'] = st.slider('Arrow length', 0.25, 4.0, 1.0, 0.25, key=k('arrow_scale'),
                                               disabled=not takes('arrow_scale'),
                                               help='Length of the arrows and trajectory segments, relative to '
                                                    'the default')
            spacing = st.selectbox('Arrow density', views.ARROW_SPACINGS, key=k('arrow_spacing'),
                                   disabled=not takes('arrow_spacing'),
                                   format_func=lambda n: _spacing_label(n, cell),
                                   help='One arrow every n nodes of the grid. Default: the coarser grid of the '
                                        'scenario figures (2.5 times the cell along x, 3 times along y)')
            options['arrow_spacing'] = (spacing or None) if takes('arrow_spacing') else None
    return options


# ------------------------------------------------------------- probes and profiles: state

def _items(kind):
    # The shared list of probes ('probes') or profiles ('profiles'). Each profile carries
    # its own plot options (Sam, 30 Nov 2026), added here to profiles made before them
    items = st.session_state.setdefault(kind, [])
    if kind == 'profiles':
        for entry in items:
            for name, value in figures.PROFILE_OPTIONS.items():
                entry.setdefault(name, value)
    return items


def _add(kind, values):
    # Callback of the Add buttons: a new probe or profile, with a new id (and, for a
    # profile, the default plot options)
    st.session_state[kind + '_next'] = st.session_state.get(kind + '_next', 0) + 1
    entry = dict(values, id=st.session_state[kind + '_next'], show=True)
    if kind == 'profiles':
        entry.update({name: value for name, value in figures.PROFILE_OPTIONS.items() if name not in entry})
    _items(kind).append(entry)


def marks(run):
    """
    The marks of the probes and profiles for the maps, from the shared lists (without
    drawing any widget), so that a figure can be drawn before its probe table and profiles:
    the probes at the node nearest to each point, P1, P2...; the profiles A-A', B-B'...
    Only those with 'On the map' ticked. Returns (probe marks, profile marks).
    """
    probe_marks = []
    for i, entry in enumerate(_items('probes')):
        if entry.get('show', True):
            node = run.static.probe(entry['x'], entry['y'], names=[])
            probe_marks.append((node['x'], node['y'], 'P%d' % (i + 1)))
    profile_marks = [((e['ax'], e['ay']), (e['bx'], e['by']), figures.profile_name(i))
                     for i, e in enumerate(_items('profiles'))
                     if e.get('show', True) and (e['ax'], e['ay']) != (e['bx'], e['by'])]
    return probe_marks, profile_marks


def _probe_default(run, count):
    """
    Starting point of a new probe: above the upper tip of the crack, halfway to the top of
    the grid (where a graben forms above a dike), moved along x for each probe already there.
    """
    static = run.static
    (ux, uy) = run.crack.up_tip()
    top = float(np.max(static.y_nodes()))
    x_nodes = static.x_nodes()
    shift = (float(x_nodes.max()) - float(x_nodes.min()))/10*count
    return {'x': round(float(ux) + shift, 1), 'y': round((float(uy) + top)/2, 1)}


def _profile_default(run, count):
    """
    Starting line of a new profile: the first one along the top row of nodes (the surface
    profile, Sam's choice), the second one horizontal through the centre of the crack, then
    vertical lines across the grid beside the crack.
    """
    static = run.static
    (xa, ya), (xb, yb) = views.default_profile(static)
    cx, cy = run.crack.c()
    if count == 1:
        ya = yb = float(cy)
    elif count >= 2:
        y_nodes = static.y_nodes()
        x = float(cx) + (xb - xa)/8*(count - 1)
        xa = xb = min(max(x, xa), xb)
        ya, yb = float(y_nodes.max()), float(y_nodes.min())
    return {'ax': round(xa, 1), 'ay': round(ya, 1), 'bx': round(xb, 1), 'by': round(yb, 1)}


def _swatch(text, colour):
    # A label in the colour of its marks on the map (with a dark outline, readable on any theme)
    return ('<span style="color:%s; font-weight:700; text-shadow: 0 0 2px #000, 0 0 2px #000">%s</span>'
            % (colour, text))


# -------------------------------------------------------------------- probes and profiles

def _apply_probe_edits(key, default):
    """
    Callback of the probe table: its edits go to the shared list of probes, and the
    version of the tables goes up, so that the table of every view is drawn again from
    the list (a table keeps its own edits until its key changes). default: the starting
    point of a probe added as an empty row.
    """
    def new_entry(values):
        st.session_state['probes_next'] = st.session_state.get('probes_next', 0) + 1
        return dict(default, show=True, **values, id=st.session_state['probes_next'])

    st.session_state['probes'] = views.apply_table_edits(_items('probes'), st.session_state[key], new_entry)
    st.session_state['probes_version'] = st.session_state.get('probes_version', 0) + 1


def _add_probe(values):
    # Callback of Add probe: a new probe, and the tables drawn again
    _add('probes', values)
    st.session_state['probes_version'] = st.session_state.get('probes_version', 0) + 1


def probes(view, run, table=None):
    """
    The probes, in one table (Sam, 27 Nov 2026: their definition and their values together):
    x, y and 'On the map' are edited in the table; the node used and the values at it are
    computed. Rows are added with Add probe (or the + of the table) and removed by selecting
    them and deleting them in the table. Returns the marks for the map.

    table(points): the rows of the table for the probes (x, y, label), each starting with
    'Probe', 'node x (m)' and 'node y (m)'; by default those of the single model
    (views.probe_table). The dynamic model passes the values at its step.
    """
    table = table or (lambda points: views.probe_table(run, points))
    probes = _items('probes')
    default = _probe_default(run, len(probes))
    head, button = st.columns([3, 1.2])
    head.markdown('**Probes**: the values at the node nearest to each point')
    button.button('Add probe', key=_key(view, 'add_probe'), width='stretch',
                  on_click=lambda: _add_probe(_probe_default(run, len(_items('probes')))))
    if not probes:
        st.caption('No probe yet: add one to read the values of every field at a point.')
        return []
    labels = ['P%d' % (i + 1) for i in range(len(probes))]
    rows = table([(e['x'], e['y'], label) for e, label in zip(probes, labels)])
    # The table: label, the inputs, then the node used and the values (computed)
    frame = pd.DataFrame([OrderedDict([('Probe', row['Probe']), ('x (m)', e['x']), ('y (m)', e['y']),
                                       ('On the map', bool(e['show']))]
                                      + [(name, value) for name, value in row.items() if name != 'Probe'])
                          for e, row in zip(probes, rows)])
    computed = [name for name in frame.columns if name not in views.PROBE_INPUTS]
    # Computed columns: numbers with 4 significant digits, texts as they are
    config = {name: (st.column_config.TextColumn(name, disabled=True) if frame[name].dtype == object
                     else st.column_config.NumberColumn(name, format='%.4g', disabled=True)) for name in computed}
    config['Probe'] = st.column_config.TextColumn('Probe', disabled=True, width='small')
    config['x (m)'] = st.column_config.NumberColumn('x (m)', format='%g', step=1.0, required=False)
    config['y (m)'] = st.column_config.NumberColumn('y (m)', format='%g', step=1.0, required=False)
    config['On the map'] = st.column_config.CheckboxColumn('On the map')
    key = _key(view, 'probe_table@%d' % st.session_state.get('probes_version', 0))
    # The hint goes above the table: the toolbar of the table, shown above it on hover, then
    # covers the hint instead of the Add probe button
    st.caption('Edit x, y and "On the map" in the table; the node used and its values follow. To remove probes, '
               'select their rows (left edge of the table) and delete them.')
    st.data_editor(frame, key=key, num_rows='dynamic', hide_index=True, column_config=config, width='stretch',
                   on_change=_apply_probe_edits, args=(key, default))
    return [(row['node x (m)'], row['node y (m)'], row['Probe']) for e, row in zip(probes, rows) if e['show']]


def _apply_profile_edits(key, run):
    """
    Callback of the profile table (as _apply_probe_edits): its edits go to the shared list
    of profiles, and the tables of every view are drawn again. A row added with the + of
    the table starts on the line Add profile would give.
    """
    def new_entry(values):
        st.session_state['profiles_next'] = st.session_state.get('profiles_next', 0) + 1
        entry = dict(_profile_default(run, len(_items('profiles'))), show=True, **values,
                     id=st.session_state['profiles_next'])
        entry.update({name: value for name, value in figures.PROFILE_OPTIONS.items() if name not in entry})
        return entry

    st.session_state['profiles'] = views.apply_table_edits(_items('profiles'), st.session_state[key], new_entry,
                                                           views.PROFILE_INPUTS)
    st.session_state['profiles_version'] = st.session_state.get('profiles_version', 0) + 1


def _add_profile(run):
    # Callback of Add profile: a new profile on the next default line, and the tables drawn again
    _add('profiles', _profile_default(run, len(_items('profiles'))))
    st.session_state['profiles_version'] = st.session_state.get('profiles_version', 0) + 1


def _plot_options(view, name, options):
    """
    The plot options (grids, axis labels, sampled points, line width) in a popover, kept in
    options (a dict in the session state, or one profile of the shared list). name: what
    they belong to, for the widget keys. Returns them.
    """
    def bound(widget, label, field, **kwargs):
        key = _key(view, 'plot_options.%s.%s' % (name, field))
        st.session_state[key] = options[field]
        return widget(label, key=key, on_change=lambda: options.update({field: st.session_state[key]}), **kwargs)

    with st.popover('Plot options', width='stretch'):
        return {
            'major_grid': bound(st.checkbox, 'Major grid', 'major_grid'),
            'minor_grid': bound(st.checkbox, 'Minor grid', 'minor_grid'),
            'axis_labels': bound(st.checkbox, 'Axis labels', 'axis_labels',
                                 help='Without them, the name of each field is written inside its plot'),
            'markers': bound(st.checkbox, 'Sampled points', 'markers'),
            'line_width': bound(st.slider, 'Line width', 'line_width', min_value=0.5, max_value=4.0, step=0.1),
        }


def _combined_options():
    # The plot options of the plot with all the profiles (one set, in the session state)
    options = st.session_state.setdefault('profiles_plot', dict(figures.PROFILE_OPTIONS))
    for name, value in figures.PROFILE_OPTIONS.items():
        options.setdefault(name, value)
    return options


def profile_images(view, run_key, tag, data_for):
    """
    The plots of the profiles (PNG bytes, cached) and their data, as on screen: one plot
    with all the profiles (the default), or one per profile with its own options
    ('Separate plots'). data_for(A, B): the data along A -> B; tag: what they show (e.g.
    the figure key and the step). Returns ([(name or None, png)], [(name, data)]). Used by
    the Profiles tab and to draw a movie beforehand.
    """
    entries = [(figures.profile_name(i), i, e) for i, e in enumerate(_items('profiles'))
               if (e['ax'], e['ay']) != (e['bx'], e['by'])]
    datasets = [(name, data_for((e['ax'], e['ay']), (e['bx'], e['by']))) for name, i, e in entries]
    if not entries:
        return [], []
    images = []
    if st.session_state.get('profiles_separate', False):
        for (name, i, entry), (_, data) in zip(entries, datasets):
            options = {option: entry[option] for option in figures.PROFILE_OPTIONS}
            colour = figures.line_colour(i)
            cache = json.dumps([tag, 'one', name, entry['ax'], entry['ay'], entry['bx'], entry['by'], options],
                               sort_keys=True)
            images.append((name, compute.figure_bytes(
                'profile:' + view, run_key, cache, 'png', common.SCREEN_DPI,
                lambda data=data, colour=colour, name=name, options=options:
                figures.plot_profile(data, colour, name=name, **options))))
    else:
        options = dict(_combined_options())
        lines = [(name, figures.line_colour(i)) for name, i, e in entries]
        cache = json.dumps([tag, 'all', [(n, e['ax'], e['ay'], e['bx'], e['by']) for n, i, e in entries], options],
                           sort_keys=True)
        plot = [(name, colour, data) for (name, colour), (_, data) in zip(lines, datasets)]
        images.append((None, compute.figure_bytes('profile:' + view, run_key, cache, 'png', common.SCREEN_DPI,
                                                  lambda: figures.plot_profiles(plot, **options))))
    return images, datasets


def _profiles_csv(datasets):
    # One CSV with every profile: a column with its name, then its distance, x, y and fields
    frames = []
    for name, data in datasets:
        frame = pd.DataFrame(data)
        frame.insert(0, 'profile', '%s-%s\'' % (name, name))
        frames.append(frame)
    return pd.concat(frames, ignore_index=True).to_csv(index=False)


def profiles(view, run, run_key, tag, data_for):
    """
    The profiles (Sam, 9 Dec 2026: defined in a table, as the probes, and drawn together):
    a table with a row per profile, A–A′, B–B′... (the start and end of its line and 'On the
    map', edited in the table; rows added with Add profile or the + of the table, removed by
    deleting them in the table), then one plot with all of them in their colours, or one
    plot per profile ('Separate plots', each with its own plot options), and a CSV of all.
    run_key: identifies the cached plots; tag: what the profiles show (part of their cache
    key and of the CSV name, e.g. the figure key and the step); data_for(A, B): the profile
    data along A -> B (views.profile or its dynamic version). Returns the marks for the map.
    """
    profiles = _items('profiles')
    head, button = st.columns([3, 1.2])
    head.markdown('**Profiles**: the fields of the figure along lines A → A′, B → B′...')
    button.button('Add profile', key=_key(view, 'add_profile'), width='stretch', on_click=_add_profile, args=(run,),
                  help='The first one runs along the surface (the top row of nodes), the second one through the '
                       'centre of the crack, the next ones vertically beside it')
    if not profiles:
        st.caption('No profile yet: add one (the first one runs along the surface, the top row of nodes).')
        return []
    names = [figures.profile_name(i) for i in range(len(profiles))]
    frame = pd.DataFrame([OrderedDict([('Profile', '%s – %s′' % (name, name)), ('From x (m)', e['ax']),
                                       ('From y (m)', e['ay']), ('To x (m)', e['bx']), ('To y (m)', e['by']),
                                       ('On the map', bool(e.get('show', True)))])
                          for name, e in zip(names, profiles)])
    config = {'Profile': st.column_config.TextColumn('Profile', disabled=True, width='small'),
              'On the map': st.column_config.CheckboxColumn('On the map')}
    for column in ('From x (m)', 'From y (m)', 'To x (m)', 'To y (m)'):
        config[column] = st.column_config.NumberColumn(column, format='%g', step=1.0, required=False)
    key = _key(view, 'profile_table@%d' % st.session_state.get('profiles_version', 0))
    st.caption('Edit the ends of each line and "On the map" in the table. To remove profiles, select their rows '
               '(left edge of the table) and delete them.')
    st.data_editor(frame, key=key, num_rows='dynamic', hide_index=True, column_config=config, width='stretch',
                   on_change=_apply_profile_edits, args=(key, run))

    # One plot with all the profiles, or one per profile
    c1, c2, c3 = st.columns([1.3, 1, 1])
    separate = c1.toggle('Separate plots', key=_key(view, 'profiles_separate'),
                         value=st.session_state.get('profiles_separate', False),
                         on_change=lambda: st.session_state.update(
                             {'profiles_separate': st.session_state[_key(view, 'profiles_separate')]}),
                         help='One plot per profile, each with its own plot options')
    images, datasets = profile_images(view, run_key, tag, data_for)
    if not datasets:
        st.caption('Both ends of every line are the same point.')
        return []
    if not separate:
        with c2:
            _plot_options(view, 'all', _combined_options())
    c3.download_button('CSV', _profiles_csv(datasets), file_name='profiles_%s.csv' % tag, mime='text/csv',
                       key=_key(view, 'profiles_csv'), on_click='ignore', width='stretch')
    by_name = {figures.profile_name(i): e for i, e in enumerate(profiles)}
    for name, png in images:
        if name is not None:
            # A separate plot: its title in the colour of its line, and its own options
            title, options = st.columns([2, 1])
            index = names.index(name)
            title.markdown(_swatch('%s – %s′' % (name, name), figures.mark_colour(index)), unsafe_allow_html=True)
            with options:
                _plot_options(view, 'profile%d' % by_name[name]['id'], by_name[name])
        common.show_png(png)
    return [((e['ax'], e['ay']), (e['bx'], e['by']), name) for name, e in zip(names, profiles)
            if e.get('show', True) and (e['ax'], e['ay']) != (e['bx'], e['by'])]


def results_columns(view):
    """
    The two columns of a view of results (Sam, 9 Dec 2026: less scrolling): the figure on
    the left, which stays in view while the page scrolls (CSS in ui/style.py, on the
    figure_col keys), and the probes and profiles on the right, in two tabs. Returns
    (left, probes tab, profiles tab).
    """
    left, right = st.columns([1.15, 1], gap='medium')
    figure_col = left.container(key='figure_col_' + re.sub(r'\W', '_', view))
    probes_tab, profiles_tab = right.tabs(['Probes', 'Profiles'])
    return figure_col, probes_tab, profiles_tab


# ------------------------------------------------------------------------------- view

def render(view, run_state, form):
    """
    Draws a view. run_state: the last run of the single model (dies.app.compute.run), or
    None; form: the form as it is now (for the label of the plane figures).
    """
    if run_state is None:
        st.info('Press **Run single model** to compute the model and see this view.')
        return
    run = run_state['results']
    items = views.VIEWS[view]
    labels = {item.key: item.label for item in items}
    keys = [item.key for item in items]

    # The figure, and the label of the plane figures (Planes & failure)
    if view == 'Planes & failure':
        left, right = st.columns([3, 2])
        chosen = left.selectbox('Figure', keys, format_func=labels.get, key=_key(view, 'figure'))
        right.number_input('Plane angle α in the label (°)', key=session.key('plane_angle'), value=None, format='%g',
                           placeholder='optimal: %g' % views.optimal_plane_angle(run),
                           help='Only the label of the σn and τ figures: the stresses are always those on the '
                                'optimal shear planes. Empty: the optimal angle.')
    else:
        left, _ = st.columns([3, 2])
        chosen = left.selectbox('Figure', keys, format_func=labels.get, key=_key(view, 'figure'))
    item = views.figure(view, chosen)
    cell = min(float(np.min(np.abs(np.diff(v)))) for v in (run.static.x_nodes(), run.static.y_nodes()))
    options = drawing_options(view, item, cell)
    style, step = views.style_for(item, options)
    extra = {'plane_angle': form.get('plane_angle')}

    # The figure (left), with the marks of the probes and profiles (from the shared lists),
    # and the probes and profiles (right, in two tabs)
    probe_marks, profile_marks = marks(run)
    middle, probes_tab, profiles_tab = results_columns(view)
    with middle:
        res = item.results(run, options)
        # Everything that changes the figure goes into the label of its cache entry
        label = json.dumps({'style': style, 'step': step, 'spacing': options.get('arrow_spacing'), 'extra': extra,
                            'probes': probe_marks, 'profiles': profile_marks}, sort_keys=True, default=list)

        def draw():
            return figures.add_overlays(item.draw(res, run, style, step, extra), probe_marks, profile_marks)

        common.show_figure(view + ':' + item.key, run_state['key'], label, draw, file_stem=item.key)
    with probes_tab:
        probes(view, run)
    with profiles_tab:
        profiles(view, run, run_state['key'], item.key, lambda A, B: views.profile(run, item, A, B))
