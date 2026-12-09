"""
Tests of the interface of the DiES app with Streamlit's AppTest (Phase 4, Nov 2026):
the app starts, both tabs compute and give the results of Scenario.run(), the problems
of the inputs disable Run, and a scenario already computed comes from the cache.
Skipped if Streamlit is not installed (it is an optional dependency: pip install -e .[app]).
"""

import os
import sys
import warnings

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
warnings.filterwarnings('ignore')

pytest.importorskip('streamlit')
from streamlit.testing.v1 import AppTest

import dies
from dies.app.defaults import DEFAULT_SCENARIO

APP = os.path.join(ROOT, 'dies', 'app', 'streamlit_app.py')


def _start():
    app = AppTest.from_file(APP, default_timeout=180)
    app.run()
    assert not app.exception
    return app


def _key(app, name):
    # Key of a widget in the current version of the form (dies.app.session.key)
    return name + '@' + str(app.session_state['version'])


def test_app_starts_with_the_example():
    app = _start()
    assert [e.value for e in app.error] == []
    assert app.session_state[_key(app, 'gravity')] == 9.81
    assert not app.button(key='run_static').disabled and not app.button(key='run_dynamic').disabled


def test_style_targets_the_box_of_the_models():
    """The CSS of ui/style.py styles the tabs of the box with key 'models', the one around the two
    tabs in streamlit_app.py (checked by eye in a browser: AppTest does not render CSS)."""
    from dies.app.ui import style
    assert '.st-key-models [data-testid="stTab"]' in style.CSS
    with open(APP, encoding='utf-8') as f:
        assert "st.container(border=True, key='models')" in f.read()


def test_single_model_gives_the_results_of_the_scenario():
    """Run single model: the static results are those of Scenario.run(), bit for bit."""
    app = _start()
    app.button(key='run_static').click().run()
    assert not app.exception
    results = app.session_state['static_run']['results']
    raw = dict(DEFAULT_SCENARIO, analysis={'type': 'static', 'plane_angle': '60 deg'})
    raw.pop('output')
    expected = dies.Scenario.from_dict(raw).run()
    for name in ('ux', 'uy', 'sxx', 'syy', 'sxy', 's1', 's3', 'sn', 'ss'):
        np.testing.assert_array_equal(results.static[name], expected.static[name])
    assert results.dynamic is None


def test_dynamic_model_runs_and_is_cached():
    """Run dynamic model: 32 steps (0.25 MPa up to 8 MPa); the same inputs again come from the cache."""
    app = _start()
    app.button(key='run_dynamic').click().run()
    assert not app.exception
    run = app.session_state['dynamic_run']
    assert len(run['results'].dynamic) == 32
    app.button(key='run_dynamic').click().run()
    assert app.session_state['dynamic_run']['cached']


def test_problems_disable_run_and_are_shown():
    """An invalid value shows its problem next to its field and disables Run; fixing it enables Run."""
    app = _start()
    app.number_input(key=_key(app, 'grid.y_top')).set_value(10.0).run()
    messages = ' '.join(e.value for e in app.error)
    assert 'the top of the model must be below the surface' in messages
    assert app.button(key='run_static').disabled and app.button(key='run_dynamic').disabled
    app.number_input(key=_key(app, 'grid.y_top')).set_value(-10.0).run()
    assert not app.button(key='run_static').disabled


def test_empty_gravity_is_missing_and_step_only_blocks_the_dynamic_model():
    app = _start()
    app.number_input(key=_key(app, 'gravity')).set_value(None).run()
    assert any('gravity: missing' in e.value for e in app.error)
    app.number_input(key=_key(app, 'gravity')).set_value(3.71).run()
    app.number_input(key=_key(app, 'dynamic.step')).set_value(0.0).run()
    assert any('step: must be larger than 0' in e.value for e in app.error)
    assert not app.button(key='run_static').disabled and app.button(key='run_dynamic').disabled


def test_changed_inputs_mark_the_results_as_old():
    app = _start()
    app.button(key='run_static').click().run()
    app.number_input(key=_key(app, 'gravity')).set_value(3.71).run()
    assert any('The inputs have changed since the last run' in w.value for w in app.warning)


def test_launcher_and_back_to_the_example():
    """The dies-app entry point exists; 'Back to the example' opens a new version of the form."""
    from dies.app import launcher
    assert callable(launcher.main)
    app = _start()
    version = app.session_state['version']
    app.number_input(key=_key(app, 'gravity')).set_value(3.71).run()
    app.button[[b.label for b in app.button].index('Back to the example')].click().run()
    assert app.session_state['version'] == version + 1
    assert app.session_state[_key(app, 'gravity')] == 9.81


def test_views_of_the_single_model():
    """After Run, every figure of every view is shown without errors, with drawing options too;
    the probe table and the profile are there; the plane angle (a label) does not make the
    results old."""
    from dies.app import views
    app = _start()
    app.button(key='run_static').click().run()
    assert not app.exception
    for view, items in views.VIEWS.items():
        for item in items:
            app.selectbox(key=view + '.figure').set_value(item.key).run()
            assert not app.exception, (view, item.key)
    # Drawing options on a stress map
    app.selectbox(key='Stresses.cmap').set_value('RdBu_r').run()
    app.checkbox(key='Stresses.center_zero').check().run()
    app.checkbox(key='Stresses.contour_labels').uncheck().run()
    assert not app.exception
    # Arrow density on the arrows
    app.selectbox(key='Displacements.figure').set_value('uxy').run()
    app.selectbox(key='Displacements.arrow_spacing').set_value(3).run()
    assert not app.exception
    # The plane angle only changes a label
    app.number_input(key=_key(app, 'plane_angle')).set_value(45.0).run()
    assert not any('The inputs have changed' in w.value for w in app.warning)


def test_probes_and_profiles_are_added_and_shared():
    """No probe or profile at first; Add creates them (the first profile along the surface); a probe
    moved in one view is moved in all; Remove takes it out; the dynamic table shows the shares."""
    app = _start()
    app.button(key='run_static').click().run()
    assert app.session_state['probes'] == [] and app.session_state['profiles'] == []
    app.button(key='Stresses.add_probe').click().run()
    app.button(key='Stresses.add_probe').click().run()
    app.button(key='Profiles.add_profile').click().run()
    assert not app.exception
    probes, profiles = app.session_state['probes'], app.session_state['profiles']
    assert len(probes) == 2 and len(profiles) == 1
    top = app.session_state['static_run']['results'].static.y_nodes().max()
    assert profiles[0]['ay'] == profiles[0]['by'] == round(top, 1)
    # The probes are defined in their table: one row per probe in every view, with its label,
    # its inputs and the node used (the edits themselves are tested in test_app_state.py)
    tables = [d.value for d in app.data_editor if 'Probe' in d.value.columns]
    assert len(tables) == 4 and all(list(t['Probe']) == ['P1', 'P2'] for t in tables)
    assert list(tables[0].columns[:6]) == ['Probe', 'x (m)', 'y (m)', 'On the map', 'node x (m)', 'node y (m)']
    # The lines of the profiles are defined in their own table, in the Profiles tab (9 Dec 2026)
    tables = [d.value for d in app.data_editor if 'Line' in d.value.columns]
    assert len(tables) == 1 and list(tables[0]['Line']) == ['A – A′']
    assert list(tables[0].columns) == ['Line', 'From x (m)', 'From y (m)', 'To x (m)', 'To y (m)', 'On the map']
    # Dynamic model: the table of the last step with the shares of the nodes that fail
    app.button(key='run_dynamic').click().run()
    tables = [d.value for d in app.dataframe if 'Share of the nodes that fail' in d.value.columns]
    assert tables and 'Below' not in list(tables[0].iloc[:, 0])


def test_export_view():
    """Export: the ZIP is prepared when asked, offered for download, and marked as old when the
    choices change."""
    app = _start()
    app.button(key='run_static').click().run()
    app.multiselect(key='export.figures').set_value(['s1']).run()
    app.button(key='export.prepare').click().run()
    assert not app.exception
    request, data, files = app.session_state['export.zip']
    assert files == ['scenario.yaml', 'static_results.npz', 'static_results.csv', 's1.png']
    app.multiselect(key='export.figures').set_value(['s1', 's3']).run()
    assert any('prepare the ZIP again' in c.value for c in app.caption)


def test_player_of_the_dynamic_model():
    """Dynamic model (step 3): the player starts at the last step, the buttons move through the
    steps, every output is drawn, and the probes give their values at the step shown."""
    app = _start()
    app.button(key='run_dynamic').click().run()
    assert app.session_state['Dynamic.step'] == 32 and not app.session_state['Dynamic.playing']
    app.button(key='Dynamic.previous').click().run()
    assert app.session_state['Dynamic.step'] == 31
    app.button(key='Dynamic.first').click().run()
    app.button(key='Dynamic.next').click().run()
    assert app.session_state['Dynamic.step'] == 2
    assert any(c.value.startswith('Step 2 of 32') for c in app.caption)
    app.button(key='Dynamic.last').click().run()
    # The sets of failure planes (9 Dec 2026): both by default, towards or away from the crack
    assert app.selectbox(key='Dynamic.planes').value == 'both'
    for planes in ('towards', 'away', 'both'):
        app.selectbox(key='Dynamic.planes').set_value(planes).run()
        assert not app.exception, planes
    for output in ('planes', 'shear', 'failure_mode', 'first_failure', 'evolution'):
        app.selectbox(key='Dynamic.output').set_value(output).run()
        assert not app.exception, output
    # A probe: its failure state at the step, and the step of its first failure
    app.selectbox(key='Dynamic.output').set_value('planes').run()
    app.button(key='Dynamic.add_probe').click().run()
    table = [d.value for d in app.data_editor if 'Failure state' in d.value.columns][-1]
    assert 'First failure (step)' in table.columns and table['Failure state'].iloc[0]
    # The Profiles tab of the dynamic model: a line and a plot of σn at the step of the player
    app.button(key='DynProfiles.add_profile').click().run()
    app.button(key='DynProfiles.add_plot').click().run()
    plot, = app.session_state['profile_plots:DynProfiles']
    assert plot['curves'] == ['%d|σn (MPa)' % app.session_state['profiles'][0]['id']] and not app.exception
    assert app.slider(key='DynProfiles.step').value == app.session_state['Dynamic.step']
    app.slider(key='DynProfiles.step').set_value(5).run()
    assert app.session_state['Dynamic.step'] == 5 and not app.exception
    # Play: the page runs again with the player playing (the movie itself runs in the browser)
    app.button(key='Dynamic.first').click().run()
    app.button(key='Dynamic.play').click().run()
    assert app.session_state['Dynamic.playing'] and not app.exception
    app.button(key='Dynamic.play').click().run()
    assert not app.session_state['Dynamic.playing']


def test_dynamic_export_and_movie():
    """Dynamic model: the ZIP holds the dynamic results and step figures; the GIF has one frame per step."""
    from PIL import Image
    import io
    app = _start()
    app.button(key='run_dynamic').click().run()
    app.multiselect(key='dynexport.figures').set_value([]).run()
    app.number_input(key='dynexport.every').set_value(16).run()
    app.button(key='dynexport.prepare').click().run()
    assert not app.exception
    request, data, files = app.session_state['dynexport.zip']
    assert 'dynamic_results.npz' in files and 'dynamic_final_step.csv' in files
    assert [f for f in files if f.startswith('dynamic_step_')] == ['dynamic_step_016.png', 'dynamic_step_032.png']
    app.selectbox(key='Dynamic.output').set_value('failure_mode').run()
    app.button(key='Dynamic.movie').click().run()
    assert not app.exception
    gif = Image.open(io.BytesIO(app.session_state['Dynamic.gif'][1]))
    assert gif.n_frames == 32


def test_review_of_30_november():
    """Sam's reviews of step 3: lines A–A′, B–B′; plots in the Profiles tab with their own curves,
    axes and options (9 Dec 2026); the evolution chart without step controls; the text box above
    the map by default."""
    app = _start()
    app.button(key='run_static').click().run()
    app.button(key='Profiles.add_profile').click().run()
    app.button(key='Profiles.add_profile').click().run()
    first, second = app.session_state['profiles']
    table = [d.value for d in app.data_editor if 'Line' in d.value.columns][0]
    assert list(table['Line']) == ['A – A′', 'B – B′']
    # Two plots: the first one with uy along both lines, the second one with uy and σxx along A
    app.button(key='Profiles.add_plot').click().run()
    app.button(key='Profiles.add_plot').click().run()
    one, two = app.session_state['profile_plots:Profiles']
    keys = ['%d|uy (m)' % first['id'], '%d|uy (m)' % second['id']]
    app.multiselect(key='Profiles.plot%d.curves' % one['id']).set_value(keys).run()
    app.multiselect(key='Profiles.plot%d.curves' % two['id']).set_value(
        ['%d|uy (m)' % first['id'], '%d|σxx (MPa)' % first['id']]).run()
    app.selectbox(key='Profiles.plot%d.axes' % two['id']).set_value('two').run()
    one, two = app.session_state['profile_plots:Profiles']
    assert one['curves'] == keys and two['axes'] == 'two' and not app.exception
    # Each plot has its own options
    app.checkbox(key='Profiles.plot_options.plot%d.minor_grid' % one['id']).check().run()
    one, two = app.session_state['profile_plots:Profiles']
    assert one['minor_grid'] and not two['minor_grid']
    assert app.selectbox(key='Stresses.info_box').value == 'outside'
    # Dynamic model: the evolution chart has no step controls
    app.button(key='run_dynamic').click().run()
    keys = lambda: {b.key for b in app.button}
    assert 'Dynamic.play' in keys()
    app.selectbox(key='Dynamic.output').set_value('evolution').run()
    assert not app.exception and 'Dynamic.play' not in keys() and 'Dynamic.first' not in keys()
