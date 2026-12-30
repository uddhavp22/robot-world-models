"""Shared style and rigs for the lecture animations.

Colours, type and the frame match the SIGReg explainer in uddhavs-manim, so the
clips read as one family: Computer Modern for words and mathematics, colour
used by role. The ground is the lecture page's white, so a clip sits in the
page like a figure.

Rules the scenes follow:
  - no titles and no sentences on screen: labels on objects, numbers, formulas
  - a vector is drawn as its numbers between brackets (`NumberColumn`)
  - one object is carried across beats; when a phase ends, everything it built
    is faded out before the next phase builds anything
  - never fade one thing out and another in over the same patch in one play
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from manim import (
    DOWN, LEFT, ORIGIN, RIGHT, UP, Axes, Circle, DecimalNumber, Line, MathTex,
    RoundedRectangle, VGroup, VMobject, config,
)
from manim import Text as _ManimText

# ---------------------------------------------------------------- colour roles
BG = "#FFFFFF"         # the lecture page's paper
INK = "#191919"        # primary text and the "look here" highlight
MUTED = "#666666"      # labels, context
AXIS = "#8C8C8C"       # axis lines and ticks
GRID = "#E4E1DA"       # panel furniture

TRUE = "#1F6FD0"       # what really happens: the real system, data, the expert
MODEL = "#C27C00"      # what is imagined or predicted: a model's output, a plan
GOAL = "#12893A"       # the target, the goal, a direction
ERROR = "#D4372F"      # a gap, an error, a failure
AVERAGE = "#7B4BD6"    # an average of other things
RIVAL = "#0E9C8F"      # a second thing of the same kind, to compare

# the simulated table, as the notebooks draw it
TABLE = "#F4F2EE"
GRIPPER = "#292B33"
BLOCK = {"red": "#EC4647", "green": "#009933", "blue": "#257DE0"}

# ANIM_BG=<colour> renders on another ground, which shows anything left in Manim's default white
config.background_color = os.environ.get("ANIM_BG", BG)

# ---------------------------------------------------------------- type
FONT = "Computer Modern"
_CE_TEXT_CALIBRATION = 1.3623          # see uddhavs-manim common/type.py
STATEMENT, BODY, CAPTION, LABEL, TICK, READOUT = 36, 31, 28, 26, 24, 32
EQ, EQ_DISPLAY, EQ_HERO = 31, 48, 64
MIN_SIZE = 24


def _checked(size):
    if size < MIN_SIZE:
        raise ValueError(f"font_size={size} is below the {MIN_SIZE} floor; fix the layout instead")
    return size


class Text(_ManimText):
    """English. Computer Modern, sized so the tiers above match MathTex."""

    def __init__(self, text, *, font_size=LABEL, color=MUTED, font=FONT, **kw):
        super().__init__(text, font=font, font_size=_checked(font_size) / _CE_TEXT_CALIBRATION, color=color, **kw)


def label(text, color=MUTED, size=LABEL):
    return Text(text, font_size=size, color=color)


def maths(tex, size=EQ, color=INK, **kw):
    return MathTex(tex, font_size=_checked(size), color=color, **kw)


def number(value=0.0, places=2, sign=False, size=READOUT, color=INK, unit=None):
    """A DecimalNumber in the house size. Pin it again after every set_value."""
    kw = dict(num_decimal_places=places, include_sign=sign, font_size=_checked(size), color=color)
    if unit:
        kw["unit"] = unit
    return DecimalNumber(value, **kw)


class NumberColumn(VGroup):
    """A vector shown as its numbers: signed decimals between square brackets.

    `set_values` rewrites the entries and pins each one to a slot that is read
    off the brackets, never off the entries themselves, so hundreds of updates
    cannot make the digits drift.
    """

    def __init__(self, values, places=2, size=READOUT, color=INK, bracket_color=MUTED, row=0.52, width=1.25, names=None):
        super().__init__()
        # not self.width: that is a Mobject property (the measured width of the group)
        self.row, self.col_width, n = row * size / READOUT, width * size / READOUT, len(values)
        h = self.row * n + 0.16
        self.left = self._bracket(h, +1, bracket_color).move_to(LEFT * (self.col_width / 2 + 0.16))
        self.right = self._bracket(h, -1, bracket_color).move_to(RIGHT * (self.col_width / 2 + 0.16))
        self.entries = VGroup(*[number(v, places, True, size, color) for v in values])
        self.add(self.left, self.right, self.entries)
        self.names = VGroup()
        if names:
            self.names = VGroup(*[maths(t, size=max(MIN_SIZE, size - 4), color=MUTED) for t in names])
            self.add(self.names)
        self.pin()

    @staticmethod
    def _bracket(h, direction, color):
        b = VMobject(color=color, stroke_width=3)
        t = 0.13 * direction
        b.set_points_as_corners([np.array([t, h / 2, 0]), np.array([0, h / 2, 0]),
                                 np.array([0, -h / 2, 0]), np.array([t, -h / 2, 0])])
        return b

    def slot(self, i):
        """Right edge of row i, measured from the brackets."""
        top = self.left.get_top()[1] - 0.08 - self.row / 2
        return np.array([self.right.get_center()[0] - 0.2, top - i * self.row, 0])

    def pin(self):
        for i, e in enumerate(self.entries):
            e.move_to(self.slot(i), aligned_edge=RIGHT)
        for i, t in enumerate(self.names):
            t.move_to(np.array([self.left.get_center()[0] - 0.22, self.slot(i)[1], 0]), aligned_edge=RIGHT)
        return self

    def set_values(self, values):
        for e, v in zip(self.entries, values):
            e.set_value(float(v))
        return self.pin()


def plot_axes(x_range, y_range, width, height, x_ticks=None, y_ticks=None, x_label=None, y_label=None, places=(0, 0)):
    """Axes in the house style, with tick numbers at the type floor. Returns (axes, furniture).

    The axis lines cross at (0, 0) and the ticks sit on the lower edges of the ranges,
    so use it for ranges that start at 0.
    """
    ax = Axes(x_range=[x_range[0], x_range[1], x_range[1] - x_range[0]],
              y_range=[y_range[0], y_range[1], y_range[1] - y_range[0]],
              x_length=width, y_length=height, tips=False,
              axis_config=dict(color=AXIS, stroke_width=2.5, include_ticks=False))
    extra = VGroup()
    for v in (x_ticks if x_ticks is not None else []):
        p = ax.c2p(v, y_range[0])
        extra.add(Line(p, p + 0.1 * DOWN, color=AXIS, stroke_width=2.5))
        extra.add(number(v, places[0], size=TICK, color=MUTED).next_to(p, DOWN, buff=0.2))
    for v in (y_ticks if y_ticks is not None else []):
        p = ax.c2p(x_range[0], v)
        extra.add(Line(p, p + 0.1 * LEFT, color=AXIS, stroke_width=2.5))
        extra.add(number(v, places[1], size=TICK, color=MUTED).next_to(p, LEFT, buff=0.2))
    if x_label:
        extra.add(label(x_label).next_to(ax.c2p(sum(x_range[:2]) / 2, y_range[0]), DOWN, buff=0.75))
    if y_label:
        extra.add(label(y_label).rotate(np.pi / 2).next_to(ax.c2p(x_range[0], sum(y_range[:2]) / 2), LEFT, buff=1.0))
    return ax, extra


def polyline(points, color=INK, width=3, opacity=1.0):
    """A path through world points (an array of shape (n, 3) or (n, 2))."""
    pts = np.asarray(points, dtype=float)
    if pts.shape[1] == 2:
        pts = np.concatenate([pts, np.zeros((len(pts), 1))], 1)
    m = VMobject(color=color, stroke_width=width, stroke_opacity=opacity)
    m.set_points_as_corners(pts)
    return m


class Table(VGroup):
    """The simulated table from the notebooks: a square, a gripper and up to three blocks.

    A state is (gripper x, gripper y, block x, block y, ...) in table widths,
    with (0, 0) the bottom left corner, as in wm/world.py.
    """

    R_AGENT, R_BLOCK = 0.060, 0.085

    def __init__(self, state, side=4.6, colors=("red", "green", "blue")):
        super().__init__()
        self.side = side
        self.top = RoundedRectangle(width=side, height=side, corner_radius=0.08, stroke_width=0,
                                    fill_color=TABLE, fill_opacity=1)
        k = (len(state) - 2) // 2
        self.blocks = VGroup(*[Circle(radius=self.R_BLOCK * side, stroke_width=0, fill_color=BLOCK[c], fill_opacity=1)
                               for c in colors[:k]])
        self.gripper = Circle(radius=self.R_AGENT * side, stroke_width=0, fill_color=GRIPPER, fill_opacity=1)
        self.add(self.top, self.blocks, self.gripper)
        self.set_state(state)

    def p(self, xy):
        """Table coordinates -> a point in the frame."""
        c, s = self.top.get_center(), self.side
        return c + np.array([(xy[0] - 0.5) * s, (xy[1] - 0.5) * s, 0.0])

    def set_state(self, state):
        self.state = np.asarray(state, dtype=float)
        self.gripper.move_to(self.p(self.state[0:2]))
        for i, b in enumerate(self.blocks):
            b.move_to(self.p(self.state[2 + 2 * i: 4 + 2 * i]))
        return self

    def path(self, xy, color=MODEL, width=3, opacity=1.0):
        """A path over the table through points given in table coordinates, shape (n, 2)."""
        return polyline(np.stack([self.p(q) for q in np.asarray(xy)]), color, width, opacity)


# ---------------------------------------------------------------- data and frame
DATA = Path(__file__).resolve().parent / "data"


def load(name):
    """The arrays make_data.py wrote for one scene."""
    return dict(np.load(DATA / f"{name}.npz"))


FRAME_W, FRAME_H = config.frame_width, config.frame_height      # 14.22 x 8
SAFE = 0.45                                                      # keep this far from the edges


def assert_in_frame(*mobjects):
    """Fail loudly if anything pokes out of the safe area. Manim never warns."""
    for m in mobjects:
        if (m.get_right()[0] > FRAME_W / 2 - SAFE + 1e-6 or m.get_left()[0] < -FRAME_W / 2 + SAFE - 1e-6
                or m.get_top()[1] > FRAME_H / 2 - SAFE + 1e-6 or m.get_bottom()[1] < -FRAME_H / 2 + SAFE - 1e-6):
            raise ValueError(f"{m} leaves the safe area: x [{m.get_left()[0]:.2f}, {m.get_right()[0]:.2f}], "
                             f"y [{m.get_bottom()[1]:.2f}, {m.get_top()[1]:.2f}]")
