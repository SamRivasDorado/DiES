# The DiES app

_Phase 4 (Nov 2026), in progress. Code: `dies/app/`. Tests: `tests/test_app_state.py` and
`tests/test_app_ui.py`._

The app is a Streamlit interface on top of the `dies` package. It does not touch the core: the
forms build a scenario (`dies.Scenario.from_dict`, the same format as the YAML files of
`docs/scenario.md`), the problems of `ScenarioError.problems` are shown next to their fields, and
the results come from `Scenario.run()`, as with `dies run`.

## Starting it

Streamlit is an optional dependency:

```
pip install -e .[app]        # once, from the repository folder
dies-app                     # opens the app in the browser
```

Without installing, from the repository folder: `streamlit run dies/app/streamlit_app.py`.
Step by step on Windows (without Anaconda or git, Python off the PATH): `docs/installation.md`.
Extra arguments go to Streamlit, e.g. `dies-app --server.port 8502`.

## Layout

- **Sidebar: the definitions common to a project.**
  - Scenario: open a `.yaml`, `.yml` or `.json` file, save the current one as YAML (with the
    analysis chosen, static or dynamic), or go back to the example. The app opens with the dike of
    `examples/dike_example.yaml`. The problems of a file opened are listed under it, and the values
    that cannot be read are left empty, so that a file with problems can be fixed in the app.
  - Grid (m): x limits, y base and top (the top below the surface, y < 0), cell size.
  - Gravity (m/s²): any value (9.81 Earth, 3.71 Mars, 1.62 Moon, 0...).
  - Loading: remote stresses (MPa, tension positive) and the lithostatic stresses.
- **Model setup** (above the tabs): the layers (from the top down, the first one from the surface;
  rows can be added and removed) and the crack (aperture **or** σI, plus σII and σIII), as editable
  tables. In the crack table, 0 (or an empty cell) in the aperture or in σI means "not given": give
  one of them and leave 0 in the other; with both at 0 the crack has no opening (e.g. a fault with
  shear only). The cohesion is implicit, C = 2|T|, and is shown under the layers.
- **The models**, in a box below the model setup, with two tabs:
- **Single model** tab: one evaluation of the model, with its Run button, and its views:
  - **Model**: sketch of the model and profile of the crack walls, without computing. Only the
    model is drawn: the part of a crack beyond the grid is not (it still counts in the
    computation, which uses the whole crack), and its label says so;
  - **Displacements** (ux, uy or |u|, as arrows or colour maps), **Stresses** (σxx, σyy, σxy, σxz,
    σzz, mean stress, maximum shear), **Principal & trajectories** (σ1, σ3, orientation of σ1,
    trajectories with or without the optimal shear planes) and **Planes & failure** (σn and τ on
    the optimal shear planes, with the angle α of their label; the failure state of each node,
    with the share of each failure mode among the nodes that fail, and r/r_c, how close each node
    is to failure). Each view (Sam, 9 Dec 2026):
    - on the left, the figure, with its PNG, PDF and SVG downloads; on the right, at the same
      height, the selector of its figures and its **drawing options**, always visible, in groups
      whose rows each hold widgets of one kind, so that they line up (Sam, 9 Dec 2026): *Colours*
      (colour map; min and max, empty for the automatic range; colours centred on 0), *Contours*
      (contours, labels; the step, empty for automatic), *Arrows* (density, one arrow every n
      nodes, and length) and *On the map* (the text box, above the map by default, so that it
      hides nothing, inside it, as the scripts draw it, or none; the profile lines, off by
      default); those a figure does not take are disabled;
    - under them, across the page, the **probes** (their explanation in the (?) next to the
      title, and *Add probe* next to it, as for the lines and plots of the Profiles tab): one table with a row per probe (none at
      first): x, y and *On the map* are edited in the table, and the node used and its
      displacements, stresses, principal stresses and orientation of σ1, σn and τ, r/r_c and
      failure state follow; rows are added with *Add probe* (or the + of the table) and removed
      by selecting them and deleting them in the table.
    The probes and the lines of the profiles are shared by the views, each with its colour and
    label on the map (P1, P2…; A and A′, B and B′…), kept inside the map. Figures are shown at
    200 dpi (the PNG download, 300 dpi).
  - **Profiles** (Sam, 9 Dec 2026: the profiles in a tab of their own):
    - at the top, a small **map of reference** (any figure of the views, with its default
      options) with the lines, and the table of the **lines**, A–A′, B–B′… (none at first; *Add
      line* puts the first one along the top row of nodes, the surface profile, the second one
      through the centre of the crack, the next ones vertically beside it): the ends of each line
      and *On the map* are edited in the table, rows are added with *Add line* or the + of the
      table and removed by deleting them in the table;
    - below, the **plots**, two per row, added with *Add plot*. Each one has its own **curves**,
      each a line and a parameter (any field of the views: displacements, stresses, principal
      stresses and the orientation of σ1, σn and τ on the optimal planes, r/r_c), e.g.
      "A–A′ · uy" and "B–B′ · uy" in one plot and "A–A′ · σn" in another; its own **axes**:
      automatic (one magnitude, one axis; two, two axes; more, one panel per curve), one axis,
      two axes (the curves on the right one chosen in the plot; also for one magnitude whose
      curves have very different values), one panel per curve, or normalized curves (each
      divided by its largest |value|, given in the legend); its own **plot options** (grids,
      axis labels, sampled points, line width); its CSV; and a Remove button.
    - The |u| curves are |u| = hypot(ux, uy). Field labels have their subscripts
      (σ<sub>xx</sub>, u<sub>x</sub>…). A point of a curve between nodes takes the mean of its
      nodes with a value, so the fields defined only at some nodes (the failure fields) have no
      false gaps; where no node has a value, the plot says so. Values below 10⁻⁹ (numerical
      noise, e.g. τ on the planes of nodes that fail in mode I) are drawn as 0, and the axes
      have no offset or multiplier.
  - **Export**: a ZIP with what `dies run` writes: `scenario.yaml`, the results files (npz, csv)
    and the figures chosen, drawn with their default options.
- **Dynamic model** tab: the driving stresses grow step by step (the stress added at each step, or
  the number of steps), with its Run button and a summary of the last step: the nodes of each
  failure state and their share of the nodes that fail (those below failure are counted apart).
  Under it, three tabs:
  - **Steps**, the player of the steps (step 3): the step controls in one row (first, previous,
    Play/Pause, next and last, the slider, the speed, 0.5–6 steps per second, and Loop); under
    them, the figure of the step on the left and, on the right at the same height, the
    **output** and its **drawing options**; under them, the probes. The outputs: σn on the
    failure planes with their traces (the figure of `dies run` and of the original scripts), τ
    on the failure planes, the failure state of each node (the colour of its mode), the first
    failure of each node up to the step shown (its driving stress, its share of the final load
    or its step), and the evolution of the failure states (nodes of each mode against the
    driving stress; one chart of the whole run, without step controls or probes). The drawing
    options, in groups as in the Single model: *Colours* (colour map, min and max, the same colours
    in every step, the range of the final step, on by default, centred on 0),
    *Contours*, *Failure planes* (which planes: both conjugates, green and red, by default, or
    only those dipping towards or away from the crack, coloured by failure mode; traces, the red
    mesh over the nodes above failure, the density of the traces, by default that of the
    scenario file, `output.figures.dynamic.downscaling`, and their length), *Values* (the first failure as driving stress, % of the final load or
    step; the evolution as % of all the nodes) and *On the map* (text box, profile lines). Under the figure: the PNG of the step, and the
    **movie** of all the steps of the output as an animated GIF, drawn as on screen, at the
    speed of the player. The probes give, at the step shown, the failure state, σn, τ and θ at
    the node, and the step and driving stress of its first failure (up to that step). Before
    the movie plays, the figures of all its steps are drawn once, with a progress bar, and
    cached; then it plays at its speed (the player is a Streamlit fragment, and only it runs
    again). The figures are embedded in the page and the player does not fade while it runs
    again, so the frames follow each other without flashing.
  - **Profiles**, as in the Single model, for one step, chosen with a slider kept in step with
    the player; the parameters are σn, τ and θ on the failure planes and the driving stress and
    step of the first failure; the map of reference, an output of the player at that step.
  - **Export**: a ZIP with what `dies run` writes for the dynamic scenario: the scenario, the
    static and dynamic results (`dynamic_results.npz`, `dynamic_final_step.csv`), the figures of
    the final load chosen and the figure of one step in n (`dynamic_step_<step>`), with the
    failure planes chosen (both by default).

Units in the forms: m, MPa, GPa (E), kg/m³, m/s². The saved YAML writes every value with its unit.

## How it works

- At every interaction Streamlit runs `dies/app/streamlit_app.py` again from the top. The widgets
  are read into a form (`dies/app/session.py`); the form gives two scenarios, static and dynamic
  (`dies/app/state.py`), which are checked at once. Each problem is shown next to its field, in the
  words of the forms (e.g. `Layer 2, E (GPa): must be larger than 0`); a Run button is disabled
  while its scenario has problems.
- Nothing is computed until Run is pressed. Each computation is cached with the scenario as its
  key (`dies/app/compute.py`): the checked scenario in the units of the core, without its name,
  description, output section and plane angle (only a label), so that `5 km` and `5000 m` give
  the same key. The cache keeps
  the last 4 scenarios and gives back the same results object (`st.cache_resource`), without
  copying it at every interaction. When the inputs change after a run, the tab says that the
  results shown are those of the previous inputs.
- Figures are drawn only for the view that is open, cached as images, and can be downloaded as
  PNG, PDF or SVG. pyplot is not safe when several sessions draw at the same time, so the app draws
  one figure at a time (`dies/app/figures.py`, `DRAW_LOCK`).
- Warnings of the core (e.g. a crack crossing a layer boundary) are shown in the tab.

## Modules

| Module | Content | Streamlit |
|---|---|---|
| `dies/app/defaults.py` | The scenario the app opens with (the dike example; `examples/` is not installed with the package). | no |
| `dies/app/state.py` | Forms ⇄ scenario dict, display units, problems → sections and readable messages, cache key, reading and writing YAML/JSON. | no |
| `dies/app/figures.py` | Figures of the app (`plot_model`, `plot_crack`, `plot_curves` for the plots of the Profiles tab, `plot_profile`), the marks of the probes and profiles (`add_overlays`, labels kept inside the map) and `render()` to image bytes. | no |
| `dies/app/profiles.py` | The Profiles tab: the fields that can be profiled, the curves of a plot and their data, how they share the axes (`layout`), CSV. | no |
| `dies/app/views.py` | The figures of each view of the single model: how they are drawn (with `plotting.py`), their drawing options and the fields of their profile; the arrow density (`subsample`), the probe table, the default profile and the optimal plane angle. | no |
| `dies/app/dynamic_views.py` | The outputs of the player of the dynamic model: how each is drawn, its drawing options, and the probe table and profiles at a step. | no |
| `dies/app/export.py` | The ZIPs of the exports, written by `ScenarioResults.write()` from the results of the run; the GIF movie of the steps (`movie_gif`). | no |
| `dies/app/session.py` | Widget keys (with a version number) and session state. | yes |
| `dies/app/compute.py` | Cached runs and figures. | yes |
| `dies/app/ui/` | Sidebar, model setup, Single model and Dynamic model tabs; `result_view.py`: one view of the results (figure, selector and drawing options, probes) and the table of the profile lines; `profiles_tab.py`: the Profiles tab; `style.py`: a few CSS rules (faint −, + and × buttons in the number fields, larger main tabs, different backgrounds for the model setup and the box of the models). | yes |
| `dies/app/streamlit_app.py` | Entry point. | yes |
| `dies/app/launcher.py` | The `dies-app` command. | yes |

The modules without Streamlit hold the logic of the app and are tested with pytest; another
interface (e.g. Shiny) could reuse them.

## Status

| Step | Content | Status |
|---|---|---|
| 1 | Skeleton: sidebar, model setup, the two tabs with Run and cache, Model view, `dies-app`. | done |
| 2 | Views of the single model (displacements, stresses, principal stresses and trajectories, planes and failure) with drawing options, probe and profile; failure state of the single model; export. | done |
| 3 | Player of the dynamic model (step by step and Play) for every output: σn with the plane traces, τ, failure state, first failure, evolution of the failure states; probes and profiles at the step; GIF movie; export of the dynamic model. | done |
| 4 | Deployment, and what comes up when using the app. | next |
