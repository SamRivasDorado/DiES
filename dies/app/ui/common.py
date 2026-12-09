"""Helpers shared by the parts of the interface: problems and figures with their downloads."""

import base64
import re

import streamlit as st

from dies.app import compute, state

# Formats offered for download, and their MIME types
FIGURE_FORMATS = {'png': 'image/png', 'pdf': 'application/pdf', 'svg': 'image/svg+xml'}

# Resolution of the figures on screen and in the PNG download (on screen 110 dpi until
# 30 Nov 2026: the figures, stretched to the width of their column, looked blurred)
SCREEN_DPI = 200
DOWNLOAD_DPI = 300


def show_problems(container, problems):
    """Writes each problem, in the words of the forms, in container (nothing if there are none)."""
    if problems:
        container.error('\n'.join('- ' + state.describe_problem(p) for p in problems))


def problems_by_section(problems):
    """{section: [problems]} (sections of dies.app.state.SECTIONS, or 'general')."""
    grouped = {}
    for problem in problems:
        grouped.setdefault(state.problem_section(problem), []).append(problem)
    return grouped


def _file_name(text):
    # A text as a file name: letters, digits, '-' and '_'
    return re.sub(r'[^A-Za-z0-9_-]+', '_', text).strip('_') or 'figure'


def show_png(png, container=None):
    """
    Shows a PNG (bytes) at the width of its column, embedded in the page. Unlike st.image,
    whose picture the browser fetches after the page changes, an embedded picture is
    replaced at once, so a figure that changes (the frames of the player) never flashes
    empty in between.
    """
    html = ('<img src="data:image/png;base64,%s" style="width:100%%; height:auto; display:block; '
            'border-radius:0.5rem">' % base64.b64encode(png).decode('ascii'))
    (container or st).markdown(html, unsafe_allow_html=True)


def show_figure(name, key, label, draw, file_stem=None):
    """
    Shows a figure (drawn by draw(), cached by name, scenario key and label) and the
    buttons to download it as PNG, PDF or SVG. Each format is drawn once and cached.
    """
    show_png(compute.figure_bytes(name, key, label, 'png', SCREEN_DPI, draw))
    stem = _file_name(file_stem or name)
    gap()
    columns = st.columns(len(FIGURE_FORMATS) + 3)
    for column, (fmt, mime) in zip(columns, FIGURE_FORMATS.items()):
        dpi = DOWNLOAD_DPI if fmt == 'png' else SCREEN_DPI
        column.download_button(fmt.upper(), compute.figure_bytes(name, key, label, fmt, dpi, draw),
                               file_name=stem + '.' + fmt, mime=mime, key='download_' + name + '_' + fmt,
                               on_click='ignore')


def gap(rem=0.6):
    """A little vertical space (e.g. between a figure and its download buttons; Sam, 9 Dec 2026)."""
    st.markdown('<div style="height:%grem"></div>' % rem, unsafe_allow_html=True)


def section_header(title, help, button, key, on_click, args=(), disabled=False, button_help=None,
                   widths=(0.85, 1.25, 6)):
    """
    The head of a section of a view (probes, lines, plots), the same everywhere (Sam, 9 Dec
    2026): its title, with a (?) that explains it (instead of explanatory text on the page),
    and its Add button next to it, on the left. widths: of the title, the button and the rest
    (relative; wider for a narrow column).
    """
    left, right, _ = st.columns(list(widths), vertical_alignment='center', gap='small')
    left.markdown('**%s**' % title, help=help)
    right.button(button, key=key, on_click=on_click, args=args, disabled=disabled, help=button_help,
                 width='stretch')


def group(title):
    """
    The title of a group of options in the panel beside a figure (Sam, 9 Dec 2026: a
    consistent panel): small capitals over a thin line (CSS class dies-group, ui/style.py).
    """
    st.markdown('<div class="dies-group">%s</div>' % title, unsafe_allow_html=True)


def limits_inputs(key, unit, takes):
    """
    The colour limits of a map: min and max side by side, empty for the automatic range
    (no separate 'manual' checkbox). Returns (vmin, vmax) or None. key(name): widget key.
    """
    low, high = st.columns(2)
    vmin = low.number_input('min' + unit, key=key('vmin'), value=None, format='%g', placeholder='auto',
                            disabled=not takes)
    vmax = high.number_input('max' + unit, key=key('vmax'), value=None, format='%g', placeholder='auto',
                             disabled=not takes, help='Both empty: the automatic colour range')
    if not takes or (vmin is None and vmax is None):
        return None
    if vmin is None or vmax is None or not vmin < vmax:
        st.caption('Give both, min < max, or neither.')
        return None
    return (vmin, vmax)
