"""
The Dynamic model tab: the driving stresses of the crack grow step by step and the
failure of each node is followed (Scenario.run with a dynamic analysis, i.e.
compute_dynamic_model).

Phase 4, step 1: the increment, the Run button and a summary of the final step.
Phase 4, step 3 (28 Nov 2026, Sam: "movernos paso a paso ... y darle al play y ver la
pelicula"): a player of the steps, for every output of dies/app/dynamic_views.py. A
slider and buttons move through the steps; Play shows them as a movie. The probes and
profiles (shared with the Single model) give their values at the step shown.

The player is a fragment (st.fragment): while it plays, only the fragment runs again,
every 1/fps seconds, and moves on one step. Before playing, the figures of all the steps
are drawn once (with a progress bar) and cached, so that the movie runs smoothly.
"""

import json
from collections import OrderedDict

import numpy as np
import pandas as pd
import streamlit as st

import plotting

from dies.app import compute, dynamic_views, export, figures, profiles, session, views
from dies.app.ui import common, profiles_tab, result_view
from dies.app.ui.single_model import show_run_status

# Name of the player in the keys of its widgets (and of the probe and profile widgets)
VIEW = 'Dynamic'

# Speeds of the movie, in steps (frames) per second
SPEEDS = [0.5, 1, 2, 3, 4, 6]


def render_increment():
    """
    The increment of the driving stresses: the stress added at each step, or the number
    of steps. Both fields are always drawn (the one not chosen is disabled), so that the
    value of each one is kept when switching between them.
    """
    choice = st.radio('Increment', ['step', 'steps'], horizontal=True, key=session.key('dynamic.increment'),
                      format_func=lambda c: 'Driving stress per step' if c == 'step' else 'Number of steps',
                      help='With a stress per step, the number of steps is rounded so that the last one reaches '
                           'the final load exactly (8 MPa with 0.25 MPa: 32 steps).')
    left, right, _ = st.columns([1, 1, 2])
    with left:
        st.number_input('Step (MPa)', key=session.key('dynamic.step'), value=None, step=0.05, format='%g',
                        disabled=choice != 'step')
    with right:
        st.number_input('Steps', key=session.key('dynamic.steps'), value=None, step=1, min_value=1, format='%d',
                        disabled=choice != 'steps')


def render(scenario, problems, key, form=None):
    """
    Draws the tab. scenario: the checked dynamic scenario (None if it has problems);
    problems: the problems of the dynamic analysis itself (those shared with the single
    model are shown next to their fields); key: its cache key; form: the form as it is now
    (for the trace spacing of the scenario file, output.figures.dynamic.downscaling).
    """
    render_increment()
    common.show_problems(st, problems)

    left, right = st.columns([1, 3])
    with left:
        pressed = st.button('Run dynamic model', key='run_dynamic', type='primary', disabled=scenario is None,
                            width='stretch')
    if pressed:
        with st.spinner('Computing the dynamic model, step by step...'):
            st.session_state['dynamic_run'] = compute.run(scenario.raw, key)
    run = st.session_state.get('dynamic_run')
    with right:
        if scenario is None:
            st.error('Problems to fix before running: see the messages above and next to the fields.')
        else:
            show_run_status(run, key, 'Dynamic model')

    if run is None:
        return
    # Summary of the run: steps, final driving stresses and the failure mode of the nodes
    # at the last step
    dyn = run['results'].dynamic
    last = dyn[-1].metadata
    st.markdown('**%d steps.** Final driving stresses: σI = %g MPa, σII = %g MPa, σIII = %g MPa.'
                % (len(dyn), round(last['dx']/1e6, 3), round(last['dy']/1e6, 3), round(last['dz']/1e6, 3)))
    # Nodes of each failure state at the last step, with their share of the nodes that fail
    # (as in the legend of the failure-mode map; Sam, 27 Nov 2026): 'Below' is left out
    shares = plotting.failure_mode_shares(dyn.final_mode())
    rows = [(mode, n, '%.1f %%' % percent if percent is not None else '') for mode, n, percent in shares
            if mode != 'Below']
    below = sum(n for mode, n, _ in shares if mode == 'Below')
    if rows:
        table = pd.DataFrame(rows, columns=['Failure state at the last step', 'Nodes', 'Share of the nodes that fail'])
        st.dataframe(table, hide_index=True, width='content')
    first = dyn.failure_step()
    failed = first > 0
    st.caption('Nodes below failure at the last step: %d of %d.' % (below, first.size)
               + (' First failures at step %d.' % int(first[failed].min()) if failed.any() else ''))
    # The steps, the profiles and the export, in three tabs (9 Dec 2026)
    steps_tab, profiles_tab, export_tab = st.tabs(['Steps', 'Profiles', 'Export'])
    with steps_tab:
        render_player(run, trace_spacing(form))
    with profiles_tab:
        render_profiles(run, trace_spacing(form))
    with export_tab:
        render_export(run, form or {}, trace_spacing(form))


def _profile_step_changed():
    # Callback of the step slider of the Profiles tab: the player follows it
    st.session_state[_k('step')] = st.session_state['DynProfiles.step']
    st.session_state[_k('playing')] = False


def render_profiles(run_state, downscaling=1):
    """
    The Profiles tab of the dynamic model (ui/profiles_tab.py): the plots of one step,
    chosen with a slider kept in step with the player (Sam, 9 Dec 2026: moving through the
    steps is enough, no movie here). The map of reference: an output of the player at that
    step, with its default options.
    """
    run = run_state['results']
    dyn = run.dynamic
    n = len(dyn)
    k = min(max(int(st.session_state.get(_k('step'), n)), 1), n)

    def slider():
        st.session_state['DynProfiles.step'] = k
        st.slider('Step', 1, n, key='DynProfiles.step', on_change=_profile_step_changed,
                  help='The same step as in the Steps tab')
        st.caption(dynamic_views.step_label(dyn, k))

    background = OrderedDict()
    for item in dynamic_views.OUTPUTS:
        if item.is_map:
            options = {'arrow_spacing': downscaling} if item.key == 'planes' else {}
            background[item.label] = (lambda item=item, options=options:
                                      item.draw(dyn, k, dynamic_views.style_for(item, {}), options))
    profiles_tab.render('DynProfiles', run_state, run_state['key'], profiles.dynamic_fields(),
                        profiles.dynamic_values(run, k), background, 'step%d' % k, step_slider=slider)


def trace_spacing(form):
    """
    The spacing of the plane traces in the scenario file (output.figures.dynamic.downscaling;
    the scenarios computed by the app have no output section), 1 if it does not give one.
    """
    output = (form or {}).get('output') or {}
    try:
        return max(int(((output.get('figures') or {}).get('dynamic') or {}).get('downscaling', 1)), 1)
    except (TypeError, ValueError):
        return 1


# ---------------------------------------------------------------------- drawing options

def _k(name):
    # Key of a widget of the player
    return VIEW + '.' + name


def _spacing_label(spacing, cell, default):
    # Text of a trace spacing: 'as the scenario (every 2 nodes)' or 'every 3 nodes (300 m)'
    if not spacing:
        return 'as the scenario (every %d node%s)' % (default, '' if default == 1 else 's')
    return 'every node (%g m)' % cell if spacing == 1 else 'every %d nodes (%g m)' % (spacing, spacing*cell)


def drawing_options(item, cell, downscaling):
    """
    The drawing options of an output of the player, beside its figure, in groups as those
    of the Single model (Sam, 9 Dec 2026: a consistent panel; the widgets the output does
    not take are disabled): colours, contours, failure planes, values, and what else goes on
    the map (the text box, the profile lines). Returns
    a dict with the options of plotting.STYLE_DEFAULTS and those of the app
    (dynamic_views.APP_OPTIONS, 'profile_lines'). cell: the smallest spacing of the nodes
    (m); downscaling: the trace spacing of the scenario.
    """
    takes = lambda name: name in item.options
    unit = (' (' + item.unit + ')') if item.unit else ''
    options = {}

    common.group('Colours')
    options['cmap'] = st.selectbox('Colour map', views.COLOUR_MAPS, key=_k('cmap'), disabled=not takes('cmap'),
                                   format_func=lambda name: name or 'figure default') or None
    options['limits'] = common.limits_inputs(_k, unit, takes('limits'))
    c1, c2 = st.columns(2)
    options['same_range'] = c1.checkbox('Same in every step', key=_k('same_range'), value=True,
                                        disabled=not takes('same_range'),
                                        help='The colour range of the final step in every step, so that the colours '
                                             'of the movie can be compared')
    options['center_zero'] = c2.checkbox('Centred on 0', key=_k('center_zero'), disabled=not takes('center_zero'))

    common.group('Contours')
    c1, c2 = st.columns(2)
    options['contours'] = c1.checkbox('Contours', key=_k('contours'), value=True, disabled=not takes('contours'),
                                      help='In the σn map: the line σn = 0')
    options['contour_labels'] = c2.checkbox('Labels', key=_k('contour_labels'), value=True,
                                            disabled=not (takes('contour_labels') and options['contours']))

    common.group('Failure planes')
    options['planes'] = st.selectbox('Planes', list(dynamic_views.PLANE_SET_LABELS), key=_k('planes'),
                                     format_func=dynamic_views.PLANE_SET_LABELS.get, disabled=not takes('planes'),
                                     help='The two conjugate shear planes of each node (green: σ1 − δ, red: σ1 + δ, as '
                                          'in the trajectories with planes), or only those dipping towards the crack '
                                          '(the figure of the original scripts) or away from it, in the colour of '
                                          'their failure mode. Mode I planes, blue')
    c1, c2 = st.columns(2)
    options['traces'] = c1.checkbox('Traces', key=_k('traces'), value=True, disabled=not takes('traces'),
                                    help='The traces of the failure planes')
    options['above'] = c2.checkbox('Nodes above failure', key=_k('above'), value=True, disabled=not takes('above'),
                                   help='Red mesh over the nodes that fail')
    c1, c2 = st.columns(2, vertical_alignment='bottom')
    spacing = c1.selectbox('Density', views.ARROW_SPACINGS, key=_k('arrow_spacing'),
                           disabled=not (takes('arrow_spacing') and options['traces']),
                           format_func=lambda n: _spacing_label(n, cell, downscaling),
                           help='One trace every n nodes of the grid')
    options['arrow_spacing'] = spacing or downscaling
    options['arrow_scale'] = c2.slider('Length', 0.25, 4.0, 1.0, 0.25, key=_k('arrow_scale'),
                                       disabled=not (takes('arrow_scale') and options['traces']),
                                       help='Length of the traces, relative to the default')

    common.group('Values')
    c1, _ = st.columns(2)
    options['unit'] = c1.selectbox('First failure as', list(dynamic_views.FIRST_FAILURE_UNITS), key=_k('unit'),
                                   disabled=not takes('unit'), format_func=dynamic_views.FIRST_FAILURE_UNITS.get)
    options['share'] = st.checkbox('Evolution as % of all the nodes', key=_k('share'), disabled=not takes('share'))

    common.group('On the map')
    options['info_box'] = st.selectbox('Text box', views.INFO_BOX_PLACES, key=_k('info_box'),
                                       format_func=views.INFO_BOX_LABELS.get, disabled=not takes('info_box'),
                                       help='The box with the driving stresses of the step')
    # The lines of the profiles: off by default (Sam, 9 Dec 2026)
    options['profile_lines'] = st.checkbox('Profile lines', key=_k('profile_lines'), value=False,
                                           disabled=not item.is_map, help='The lines A–A′, B–B′... of the Profiles tab')
    return options


# -------------------------------------------------------------------------------- player

def _move(where, n):
    # Callback of the step buttons ('first', 'previous', 'next', 'last'): the movie pauses
    step = st.session_state[_k('step')]
    st.session_state[_k('step')] = {'first': 1, 'previous': max(step - 1, 1), 'next': min(step + 1, n),
                                    'last': n}[where]
    st.session_state[_k('playing')] = False


def _frame_label(item, style, options, probe_marks, profile_marks, k):
    # Everything that changes a frame, for its cache entry
    return json.dumps({'output': item.key, 'style': style, 'options': {name: options.get(name)
                                                                         for name in dynamic_views.APP_OPTIONS},
                       'probes': probe_marks, 'profiles': profile_marks, 'step': k}, sort_keys=True, default=list)


def _frame_bytes(run_state, item, style, options, probe_marks, profile_marks, k):
    # The PNG of step k on screen (cached)
    dyn = run_state['results'].dynamic
    overlays = (probe_marks, profile_marks) if item.is_map else ([], [])

    def draw():
        return figures.add_overlays(item.draw(dyn, k, dict(style), options), *overlays)

    label = _frame_label(item, style, options, probe_marks, profile_marks, k)
    return label, draw


def render_player(run_state, downscaling=1):
    """
    The player of the steps of a dynamic run (run_state: dies.app.compute.run): the step
    controls in one row; under them, the figure of the step (left) beside the output
    selector and its drawing options (right, the same height); under them, the probe table
    across the page (Sam, 9 Dec 2026). The plots of the profiles are in the Profiles tab.
    downscaling: the default spacing of the plane traces (trace_spacing).

    The whole player is a fragment (st.fragment): its widgets run only the player again,
    and while it plays it runs again every 1/fps seconds, one step on. Before a movie, all
    its frames are drawn once, outside the fragment (the figures of the last run of the
    player are kept in the session for that), with a progress bar in a place of its own.
    The pictures are embedded in the page and the player does not fade while it runs
    again, so the frames follow each other without flashing (30 Nov 2026). An output of
    the whole run (the evolution chart) has no step controls or probes.
    """
    run = run_state['results']
    dyn = run.dynamic
    n = len(dyn)
    st.session_state.setdefault(_k('step'), n)
    st.session_state.setdefault(_k('playing'), False)
    if st.session_state[_k('step')] > n:
        st.session_state[_k('step')] = n
    static = dyn[0]
    cell = min(float(np.min(np.abs(np.diff(v)))) for v in (static.x_nodes(), static.y_nodes()))

    # A place for the progress bar of the drawing before a movie, always there (empty
    # otherwise), so that the bar does not take the place of the player meanwhile
    status = st.empty()
    playing = st.session_state[_k('playing')]
    fps = st.session_state.get(_k('fps'), 2)
    last = st.session_state.get(_k('drawn'))
    if playing and last and last[0] == run_state['key']:
        # Every frame of the movie, as the player drew its last one, drawn once before it plays
        item = dynamic_views.output(last[1])
        probe_marks, profile_marks = result_view.marks(run, last[3].get('profile_lines')) if item.is_map else ([], [])
        _prepare(run_state, item, last[2], last[3], probe_marks, profile_marks, n, status)

    @st.fragment(run_every=1.0/fps if playing else None)
    def player():
        playing = st.session_state[_k('playing')]
        outputs = [item.key for item in dynamic_views.OUTPUTS]
        item = dynamic_views.output(st.session_state.get(_k('output'), outputs[0]))
        if playing and st.session_state.get(_k('ticked')):
            # One step on (the first run after Play shows the current step)
            step = st.session_state[_k('step')] + 1
            if step > n:
                if st.session_state.get(_k('loop')):
                    step = 1
                else:
                    st.session_state[_k('playing')] = False
                    st.session_state[_k('ticked')] = False
                    st.rerun()
            st.session_state[_k('step')] = step
        st.session_state[_k('ticked')] = playing
        with st.container(key='player'):
            k = n
            if item.stepwise:
                k = _controls(n, fps, playing, dyn)
            else:
                st.session_state[_k('playing')] = playing = False
                st.caption('The whole run in one chart: no steps to move through.')
            # The figure (left) and, beside it, the output selector and drawing options (right)
            middle, side = st.columns([1.6, 1], gap='medium')
            with side:
                labels = {output.key: output.label for output in dynamic_views.OUTPUTS}
                item = dynamic_views.output(st.selectbox('Output', outputs, format_func=labels.get, key=_k('output')))
                options = drawing_options(item, cell, downscaling)
            style = dynamic_views.style_for(item, options)
            # What the player draws, kept for the drawing before a movie
            st.session_state[_k('drawn')] = (run_state['key'], item.key, style, options)
            probe_marks, profile_marks = (result_view.marks(run, options.get('profile_lines')) if item.is_map
                                          else ([], []))
            label, draw = _frame_bytes(run_state, item, style, options, probe_marks, profile_marks, k)
            png = compute.figure_bytes('dynamic', run_state['key'], label, 'png', common.SCREEN_DPI, draw)
            with middle:
                common.show_png(png)
                if not item.stepwise:
                    common.gap()
                    st.download_button('PNG', png, file_name='%s.png' % item.key, mime='image/png',
                                       key=_k('download_whole'), on_click='ignore')
                elif not playing:
                    # The PNG on screen, and the movie of the output as it is drawn (GIF)
                    _downloads(run_state, item, style, options, probe_marks, profile_marks, n, k, png)
            if item.stepwise:
                result_view.probes(VIEW, run, table=lambda points: dynamic_views.probe_table(run, k, points))

    player()


def _controls(n, fps, playing, dyn):
    """
    The step controls in one row (Sam, 9 Dec 2026: less scrolling): first, previous,
    Play/Pause, next, last, the slider, the speed and Loop; and the text of the step.
    Play, Pause and a new speed run the whole page again, so that the player gets its new
    timer. Returns the step shown.
    """
    c1, c2, c3, c4, c5, c6, c7, c8 = st.columns([0.55, 0.55, 1, 0.55, 0.55, 4, 1.2, 0.8],
                                                vertical_alignment='center')
    c1.button('⏮', key=_k('first'), on_click=_move, args=('first', n), help='First step', width='stretch')
    c2.button('◀', key=_k('previous'), on_click=_move, args=('previous', n), help='Previous step', width='stretch')
    if c3.button('⏸ Pause' if playing else '▶ Play', key=_k('play'), type='primary', width='stretch'):
        st.session_state[_k('playing')] = not playing
        st.session_state[_k('ticked')] = False
        if not playing and st.session_state[_k('step')] >= n:
            st.session_state[_k('step')] = 1   # Play at the last step: from the start
        st.rerun()
    c4.button('▶', key=_k('next'), on_click=_move, args=('next', n), help='Next step', width='stretch')
    c5.button('⏭', key=_k('last'), on_click=_move, args=('last', n), help='Last step', width='stretch')
    k = c6.slider('Step', 1, n, key=_k('step'), disabled=playing, label_visibility='collapsed')
    new_fps = c7.selectbox('Speed', SPEEDS, index=2, key=_k('fps'), format_func=lambda v: '%g steps/s' % v,
                           label_visibility='collapsed')
    c8.checkbox('Loop', key=_k('loop'), help='Start again after the last step')
    # The player runs with a timer while playing ('timed'). A new speed while playing, or a
    # pause from a step button (which runs only the player): the whole page runs again, so
    # that the timer changes
    retime = (playing and new_fps != fps) or (st.session_state.get(_k('timed')) and not playing)
    st.session_state[_k('timed')] = playing
    if retime:
        st.rerun()
    st.caption(dynamic_views.step_label(dyn, k))
    return k


def _prepare(run_state, item, style, options, probe_marks, profile_marks, n, place=None):
    """
    Before a movie: the figures of all its steps, drawn once and cached (with a progress
    bar, in place if given), so that it then plays at its speed. Skipped if they are
    already cached.
    """
    done = st.session_state.setdefault(_k('prepared'), set())
    ident = (run_state['key'], _frame_label(item, style, options, probe_marks, profile_marks, 0))
    if ident in done:
        return
    bar = (place or st).progress(0.0, text='Drawing the steps of the movie...')
    for k in range(1, n + 1):
        label, draw = _frame_bytes(run_state, item, style, options, probe_marks, profile_marks, k)
        compute.figure_bytes('dynamic', run_state['key'], label, 'png', common.SCREEN_DPI, draw)
        bar.progress(k/n, text='Drawing the steps of the movie: %d of %d' % (k, n))
    bar.empty()
    done.add(ident)


def _downloads(run_state, item, style, options, probe_marks, profile_marks, n, k, png):
    """
    Under the figure of the player: the PNG of the step, and the movie of all the steps as
    an animated GIF (made when asked, at the speed of the player, and kept for the same
    figures and speed).
    """
    common.gap()
    c1, c2, c3 = st.columns([1, 1, 1.4])
    c1.download_button('PNG of this step', png, file_name='%s_step_%d.png' % (item.key, k), mime='image/png',
                       key=_k('download'), on_click='ignore', width='stretch')
    fps = st.session_state.get(_k('fps'), 2)
    request = (run_state['key'], _frame_label(item, style, options, probe_marks, profile_marks, 0), fps)
    if c2.button('Movie (GIF)', key=_k('movie'), width='stretch',
                 help='All the steps of this output as an animated GIF, at the speed of the player'):
        _prepare(run_state, item, style, options, probe_marks, profile_marks, n)
        frames = []
        for step in range(1, n + 1):
            label, draw = _frame_bytes(run_state, item, style, options, probe_marks, profile_marks, step)
            frames.append(compute.figure_bytes('dynamic', run_state['key'], label, 'png', common.SCREEN_DPI, draw))
        with st.spinner('Making the GIF...'):
            st.session_state[_k('gif')] = (request, export.movie_gif(frames, fps))
    movie = st.session_state.get(_k('gif'))
    if movie and movie[0] == request:
        c3.download_button('Download the GIF (%.1f MB)' % (len(movie[1])/1e6), movie[1],
                           file_name='%s_movie.gif' % item.key, mime='image/gif', type='primary',
                           key=_k('gif_download'), on_click='ignore', width='stretch')


def render_export(run_state, form, downscaling):
    """
    Export of the dynamic run: a ZIP with what `dies run` writes for a dynamic scenario (the
    scenario, the static and dynamic results, the static figures chosen and the figure of
    one step in n), drawn with their default options (dies/app/export.py).
    """
    from dies.scenario import STATIC_FIGURES
    run = run_state['results']
    st.markdown('**Export**: a ZIP file with what `dies run` writes for this dynamic scenario: the scenario, the '
                'results of the final load (static) and of every step (dynamic), and the figures chosen, drawn '
                'with their default options.')
    c1, c2, c3, c4 = st.columns([2, 4, 2, 2])
    results = c1.multiselect('Results files', ['npz', 'csv'], default=['npz', 'csv'], key='dynexport.results',
                             help='npz: every field, of the final load and of every step; csv: one row per node, '
                                  'of the final load and of the last step (with the step of first failure)')
    chosen = c2.multiselect('Figures of the final load', list(STATIC_FIGURES), default=['failure_mode'],
                            key='dynexport.figures', help='Names as in the output section of a scenario')
    every = c3.number_input('Figure of one step in', 0, len(run.dynamic), min(4, len(run.dynamic)), 1,
                            key='dynexport.every', help='dynamic_step_<step> figures (σn and failure planes): one '
                                                        'step in n, and the last one; 0: none')
    spacing = c3.number_input('Trace spacing (nodes)', 1, 50, downscaling, 1, key='dynexport.spacing')
    planes = c2.selectbox('Failure planes of the step figures', list(dynamic_views.PLANE_SET_LABELS),
                          key='dynexport.planes', format_func=dynamic_views.PLANE_SET_LABELS.get)
    fmt = c4.selectbox('Figure format', ['png', 'pdf', 'svg'], key='dynexport.format')
    dpi = c4.number_input('Resolution (dpi)', 50, 600, 200, 50, key='dynexport.dpi', disabled=fmt != 'png')
    request = json.dumps([run_state['key'], form.get('plane_angle'), results, chosen, every, spacing, planes, fmt, dpi])
    if st.button('Prepare the ZIP', key='dynexport.prepare', disabled=not (results or chosen or every)):
        with st.spinner('Writing the results and drawing the figures...'):
            data, files = export.export_zip(run, form.get('plane_angle'), results, chosen, fmt, dpi,
                                            dynamic={'show_every': every, 'downscaling': spacing, 'planes': planes})
        st.session_state['dynexport.zip'] = (request, data, files)
    prepared = st.session_state.get('dynexport.zip')
    if prepared and prepared[0] == request:
        _, data, files = prepared
        st.download_button('Download the ZIP (%.1f MB)' % (len(data)/1e6), data,
                           file_name=export.folder_name(run.scenario.name) + '_dynamic.zip', mime='application/zip',
                           type='primary', key='dynexport.download', on_click='ignore')
        st.caption('%d files: %s' % (len(files), ', '.join(files)))
    elif prepared:
        st.caption('The choices or the results have changed: prepare the ZIP again.')
