"""
shared look of the presentation animations (same colors as the notebook figures)

fonts: Poppins for annotation text (ANNOT), Arial for everything that belongs to a plot (ticks, axis labels, numbers)
the background color is set when rendering with (see the render commands in each animation)
"""
from contextlib import ExitStack, contextmanager
from pathlib import Path

import matplotlib as mpl
from manim import *

# palette names and colors, change these to restyle every animation
RED_BLUE, CAT, CAT_LIGHT = 'seismic', 'Dark2', 'Set2'
TEXT_COLOR = '#503a1f'
LIGHT_TEXT_COLOR = '#75582F'
BG_COLOR = '#FAF9EB' # slide background
GREY = '#A9A9A9' # the 'other' color of fig_aic (manim does not know the name darkgrey)
LIGHT_GREY = '#D3D3D3'
ANNOT, PLOT = 'Poppins', 'Arial' # fonts
FONT_FILES = [Path(__file__).parent / 'fonts' / f for f in ['Poppins-Regular.ttf', 'Poppins-Medium.ttf']]

def hexcolor(cmap, x):
    """hex color at position x (0 to 1) of a continuous colormap"""
    return mpl.colors.to_hex(mpl.colormaps[cmap](x))

def pal(name, i):
    """hex color number i (from 0) of a qualitative palette"""
    return mpl.colors.to_hex(mpl.colormaps[name].colors[i])

ESSENTIAL_COLOR = pal(CAT_LIGHT, 0) # first Set2 color, as in the binning figure
NONESSENTIAL_COLOR = LIGHT_GREY
BEST_COLOR = pal(CAT, 3) # 'best by AIC' in fig_aic
PAPER_COLOR = TEXT_COLOR # the paper's subset in fig_aic
DEG_COLOR = pal(CAT_LIGHT, 0) # degree only in fig_aic
CASCADE_COLOR = pal(CAT, 1) # nodes in a cascade set

def annot(text, size=22, color=TEXT_COLOR):
    """annotation text (Poppins)"""
    return Text(text, font=ANNOT, font_size=size, color=color)

def plot_text(text, size=18, color=TEXT_COLOR):
    """text that belongs to a plot: ticks, axis labels, numbers (Arial)"""
    return Text(text, font=PLOT, font_size=size, color=color)

@contextmanager
def fonts():
    """register the Poppins files for the length of a scene"""
    with ExitStack() as stack:
        for f in FONT_FILES:
            stack.enter_context(register_font(f))
        yield

class Slide(Scene):
    """scene whose build() runs with the fonts registered"""
    def construct(self):
        self.camera.background_color = BG_COLOR
        with fonts():
            self.build()
