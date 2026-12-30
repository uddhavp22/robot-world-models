"""Lecture 05: put each number on the circle at angle t times the number, average, compare with a Gaussian.

Thesis: to test whether a batch of numbers is Gaussian, turn each number into an arrow on the unit circle at
angle t times the number, average the arrows, and compare the average with what a Gaussian gives, e^(-t^2/2);
the squared gap, weighted and added over frequencies t, is the loss.

Everything drawn is from notebook 05 (make_data.py s05, same seed): its three batches of 256 numbers (Gaussian,
two clumps, collapsed), its frequency t = 1.5 for the circle, its 17 frequencies between 0 and 3 for the score.
The dots on the circle are the same dots as on the line: the line is rolled up, so the number h lands at angle
t h. The readouts reproduce the lecture's average arrows (+0.38, +0.03), (+0.10, -0.01), (+1.00, +0.00) and its
scores 0.99, 19.31 and 101.84. Blue is the batch (its numbers, its arrow tips, its curve), violet is the average
arrow, amber is the Gaussian's curve, red is the gap.

The staging follows the three-panel rig of the SIGReg explainer in uddhavs-manim (numbers on a line, arrows on
the circle, the average against t), reimplemented here.

Beats
  1. 256 numbers on a line (the Gaussian batch)
  2. the line rolls onto the circle; arrows from the centre to a few dots; the average arrow and its two
     numbers, across and up
  3. the across number against the frequency t: one point at t = 1.5, and the Gaussian's e^(-t^2/2), which it
     almost touches
  4. sweep t from 0 to 3: the batch's curve is traced against the Gaussian's, the gap between them is shaded,
     and the score T adds up to 0.99
  5. the same dots slide into two clumps: now there is a gap to point at; the sweep is repeated, faster, and
     the score adds up to 19.31; then the collapsed batch, 101.84
"""
import numpy as np
from manim import (
    DOWN, LEFT, RIGHT, UP, Arrow, Circle, Create, Dot, FadeIn, FadeOut, Line, Scene, UpdateFromAlphaFunc,
    ValueTracker, VGroup, VMobject, linear, smooth,
)

from common import (
    AVERAGE, AXIS, CAPTION, ERROR, GRID, INK, MODEL, MUTED, TICK, TRUE, NumberColumn, assert_in_frame, label,
    load, maths, number, polyline,
)


class Vector(NumberColumn):
    """A NumberColumn whose brackets are placed here, `inner` apart, so the width is under control."""

    def __init__(self, values, inner=1.15, **kw):
        super().__init__(values, **kw)
        self.left.set_x(-inner / 2 - 0.16)
        self.right.set_x(inner / 2 + 0.16)
        self.pin()


def arrow_shape(color, width):
    return VGroup(VMobject(color=color, stroke_width=width),
                  VMobject(stroke_width=0, fill_color=color, fill_opacity=1))


def set_arrow(m, a, b, tip=0.26):
    """Put an arrow from a to b. Its head shrinks with it, so it can go down to nothing."""
    v = b - a
    length = float(np.linalg.norm(v))
    u = v / length if length > 1e-6 else np.array([1.0, 0.0, 0.0])
    n, t = np.array([-u[1], u[0], 0.0]), min(tip, 0.45 * length)
    m[0].set_points_as_corners([a, b - 0.8 * t * u])
    m[1].set_points_as_corners([b, b - t * u + 0.42 * t * n, b - t * u - 0.42 * t * n, b])
    return m


class SIGReg(Scene):
    def construct(self):
        d = load("s05")
        B = np.sort(d["batches"].astype(float), axis=1)       # sorted, so dot k is the k-th smallest of every batch
        names = ["Gaussian", "two clumps", "collapsed"]
        N = B.shape[1]
        knots, weight, phi = d["t_grid"].astype(float), d["weight"].astype(float), d["phi"].astype(float)
        t = ValueTracker(float(d["t"]))                       # the frequency, 1.5 in the lecture's circle figure
        batch = ValueTracker(0.0)                             # 0 Gaussian, 1 two clumps, 2 collapsed; in between, on the way
        roll = ValueTracker(0.0)                              # 0 the straight number line, 1 wrapped on the circle
        swept = ValueTracker(0.0)                             # how far the sweep over t has got
        grow = ValueTracker(0.0)                              # the average arrow growing out of the centre

        def h_now():
            f = batch.get_value()
            k = min(int(np.floor(f)), len(B) - 2)
            return B[k] + (f - k) * (B[k + 1] - B[k])

        def average(s=None):
            """(across, up) of the average arrow of the current batch at frequency s."""
            a = (t.get_value() if s is None else s) * h_now()
            return float(np.cos(a).mean()), float(np.sin(a).mean())

        def across(s):
            return np.cos(np.outer(np.atleast_1d(s), h_now())).mean(1)

        def score_so_far(k, s):
            """The notebook's sum over 17 frequencies, up to frequency s, for batch k. It ends on the notebook's number."""
            ang = np.outer(knots, B[k])
            term = N * weight * phi * ((np.cos(ang).mean(1) - phi) ** 2 + np.sin(ang).mean(1) ** 2)
            assert abs(term.sum() - float(d["score"][k])) < 0.01, (term.sum(), d["score"][k])
            term = term * float(d["score"][k]) / term.sum()
            j = min(s / (knots[1] - knots[0]), len(knots) - 1)
            i = int(np.floor(j))
            return float(term[: i + 1].sum() + (j - i) * (term[i + 1] if i + 1 < len(term) else 0.0))

        # ------------------------------------------------ top left: the numbers on a line
        Z, L = np.array([-4.0, 2.6, 0.0]), 0.75                # where 0 sits, and the length of 1
        axis = Line(Z + 3.5 * L * LEFT, Z + 3.5 * L * RIGHT, color=AXIS, stroke_width=2.5)
        ticks = VGroup()
        for v in range(-3, 4):
            p = Z + v * L * RIGHT
            ticks.add(Line(p + 0.07 * UP, p + 0.07 * DOWN, color=AXIS, stroke_width=2.5))
            ticks.add(number(v, 0, size=TICK, color=MUTED).move_to(p + 0.36 * DOWN))
        count_lbl = label("256 numbers").move_to(np.array([axis.get_left()[0], 3.28, 0]), aligned_edge=LEFT)
        descender = label("p").height - label("x").height     # both of the other names hang below the baseline
        name_lbl = [label(n, INK).next_to(count_lbl, RIGHT, buff=0.3).align_to(count_lbl, DOWN).shift(dy * DOWN)
                    for n, dy in zip(names, (0.0, descender, descender))]
        line_dots = VGroup(*[Dot(radius=0.055, color=TRUE, fill_opacity=0.35) for _ in range(N)])
        line_dots.add_updater(lambda g: [m.move_to(Z + L * h * RIGHT) for m, h in zip(g, h_now())])

        # ------------------------------------------------ bottom left: the circle
        C, R = np.array([-4.0, -0.9, 0.0]), 1.75

        def rolled(h, off=0.0):
            """Where the number h is while the line rolls up: arc length t h on a circle that ends at radius R.

            At roll = 0 this is the number line; at roll = 1 it is the point at angle t h on the circle. The line
            first curls onto a small circle (of radius L / t, so that nothing is stretched), which then grows,
            and it moves down early so that its ends stay inside the frame.
            """
            al, a = roll.get_value(), t.get_value() * np.atleast_1d(np.asarray(h, dtype=float))
            rho = R
            if al < 1:
                rho0 = L / t.get_value()
                rho = rho0 * (R / rho0) ** smooth(float(np.clip((al - 0.45) / 0.55, 0, 1)))
            if al < 1e-5:
                x, y, nx, ny = a, 0 * a, 0 * a, -1 + 0 * a
            else:
                th = a * al
                x, y, nx, ny = np.sin(th) / al, (1 - np.cos(th)) / al, np.sin(th), -np.cos(th)
            y = y - al                                         # slide the centre of the circle to the origin ...
            c, s = np.cos(al * np.pi / 2), np.sin(al * np.pi / 2)     # ... and turn the number 0 to the right
            pts = np.stack([c * x - s * y, s * x + c * y, 0 * a], 1) * rho
            nrm = np.stack([c * nx - s * ny, s * nx + c * ny, 0 * a], 1)
            return Z + (1 - (1 - al) ** 2) * (C - Z) + pts + off * nrm

        circle = Circle(radius=R, color=MUTED, stroke_width=2.5).move_to(C)
        cross = VGroup(Line(C + 1.12 * R * LEFT, C + 1.12 * R * RIGHT, color=GRID, stroke_width=2),
                       Line(C + 1.12 * R * DOWN, C + 1.12 * R * UP, color=GRID, stroke_width=2))
        rolling = VMobject(color=MUTED, stroke_width=2.5)
        rolling.add_updater(lambda m: m.set_points_as_corners(rolled(np.linspace(-3.5, 3.5, 281)))
                            .set_stroke(opacity=float(np.clip(roll.get_value() / 0.1, 0, 1))))
        tips = VGroup(*[Dot(radius=0.055, color=TRUE, fill_opacity=0.35) for _ in range(N)])

        def place_tips(g):
            for m, p in zip(g, rolled(h_now())):
                m.move_to(p)
            g.set_opacity(0.35 * float(np.clip(roll.get_value() / 0.1, 0, 1)))
        tips.add_updater(place_tips)
        marks = VGroup(*[number(v, 0, size=TICK, color=INK) for v in (-1, 0, 1)])        # the ticks -1, 0, 1 travel too
        marks.add_updater(lambda g: [m.move_to(rolled(v, 0.36)[0]) for m, v in zip(g, (-1, 0, 1))])

        mean_arrow = arrow_shape(AVERAGE, 7)
        mean_arrow.add_updater(lambda m: set_arrow(m, C, C + grow.get_value() * R * np.array([*average(), 0.0])))

        # ------------------------------------------------ middle: the frequency, and the average arrow's two numbers
        rule = maths(r"\text{angle}=t\times\text{number}", size=CAPTION).move_to(np.array([-1.5, 1.75, 0]), aligned_edge=LEFT)
        t_lbl = maths(r"\text{frequency }t=", size=CAPTION, color=MUTED).move_to(np.array([-1.5, 1.15, 0]), aligned_edge=LEFT)
        t_num = number(1.5, 2, size=CAPTION)
        t_num.add_updater(lambda m: m.set_value(t.get_value()).next_to(t_lbl, RIGHT, buff=0.16).align_to(t_lbl, DOWN))
        col = Vector([0.0, 0.0], names=[r"\text{Re}", r"\text{Im}"])
        col.shift(np.array([-2.05 - col.get_left()[0], C[1] - col.get_center()[1], 0]))
        col.add_updater(lambda m: m.set_values([round(v, 2) + 0.0 for v in average()]))
        col_lbl = label("mean arrow", AVERAGE).next_to(VGroup(col.left, col.right), UP, buff=0.25)

        # ------------------------------------------------ right: the across number against the frequency
        O, ux = np.array([2.0, C[1], 0.0]), 4.55 / 3           # the point (t = 0, across = 0); one unit up is R long

        def P(s, y):
            return O + np.array([s * ux, y * R, 0.0])

        x_axis = Line(P(0, -1), P(3, -1), color=AXIS, stroke_width=2.5)
        y_axis = Line(P(0, -1), P(0, 1), color=AXIS, stroke_width=2.5)
        zero = Line(P(0, 0), P(3, 0), color=GRID, stroke_width=2)
        furniture = VGroup(zero)
        for v in range(4):
            furniture.add(Line(P(v, -1), P(v, -1) + 0.1 * DOWN, color=AXIS, stroke_width=2.5),
                          number(v, 0, size=TICK, color=MUTED).next_to(P(v, -1), DOWN, buff=0.2))
        for v in (-1, 0, 1):
            furniture.add(Line(P(0, v), P(0, v) + 0.1 * LEFT, color=AXIS, stroke_width=2.5),
                          number(v, 0, size=TICK, color=MUTED).next_to(P(0, v), LEFT, buff=0.2))
        x_name = maths(r"\text{frequency }t", size=CAPTION, color=MUTED).next_to(P(1.5, -1), DOWN, buff=0.56)
        y_name = label("mean arrow, real part").rotate(np.pi / 2).next_to(P(0, 0), LEFT, buff=0.75)

        grid = np.linspace(0, 3, 181)
        bell = polyline(np.stack([P(s, np.exp(-s * s / 2)) for s in grid]), MODEL, 4)
        bell_lbl = VGroup(label("Gaussian", MODEL), maths(r"e^{-t^2/2}", size=CAPTION, color=MODEL)).arrange(RIGHT, buff=0.25)
        bell_lbl.move_to(np.array([P(3, 0)[0], 1.25, 0]), aligned_edge=RIGHT)

        def traced():
            s = swept.get_value()
            g = np.append(grid[grid < s], s)
            return g, across(g)

        def draw_trace(m):
            g, y = traced()
            m.set_points_as_corners([P(a, b) for a, b in zip(g, y)] if len(g) > 1 else [P(0, 1), P(0, 1)])
        trace = VMobject(color=TRUE, stroke_width=4)
        trace.add_updater(draw_trace)

        def draw_shade(m):
            g, y = traced()
            if len(g) < 2:
                return m.set_points_as_corners([P(0, 1), P(0, 1)])
            m.set_points_as_corners([P(a, b) for a, b in zip(g, y)] + [P(a, np.exp(-a * a / 2)) for a in g[::-1]] + [P(g[0], y[0])])
        shade = VMobject(stroke_width=0, fill_color=ERROR, fill_opacity=0.28)
        shade.add_updater(draw_shade)

        point = Dot(radius=0.085, color=AVERAGE)
        point.add_updater(lambda m: m.move_to(P(t.get_value(), average()[0])))
        gap = VMobject(color=ERROR, stroke_width=6)
        gap.add_updater(lambda m: m.set_points_as_corners(
            [P(t.get_value(), average()[0]), P(t.get_value(), np.exp(-t.get_value() ** 2 / 2))]))

        # the score: its formula, and one row per batch
        formula = maths(r"T=N\!\int e^{-t^2/2}\,\text{gap}^2\,dt", size=CAPTION, substrings_to_isolate=[r"\text{gap}^2"])
        formula.set_color_by_tex(r"\text{gap}^2", ERROR)
        formula.move_to(np.array([P(0, 0)[0], 3.12, 0]), aligned_edge=LEFT)
        row_y = [2.58, 2.14, 1.70]
        row_name = [label(n).move_to(np.array([P(0, 0)[0] + 0.45, y, 0]), aligned_edge=LEFT) for n, y in zip(names, row_y)]
        row_num = [number(0, 2, size=CAPTION) for _ in names]

        def pin_row(k):
            row_num[k].move_to(np.array([P(0, 0)[0] + 3.3, row_y[k], 0]), aligned_edge=RIGHT)
        for k in range(3):
            row_num[k].set_value(float(d["score"][k]))
            pin_row(k)
            assert_in_frame(row_num[k])
            row_num[k].set_value(0.0)
            pin_row(k)

        assert_in_frame(count_lbl, *name_lbl, axis, circle, rule, t_lbl, col, col_lbl, x_name, y_name, bell_lbl, formula)

        # ------------------------------------------------ beat 1: the numbers
        self.play(Create(axis), FadeIn(ticks), FadeIn(count_lbl), run_time=0.8)
        self.play(FadeIn(line_dots), FadeIn(name_lbl[0]), run_time=0.9)
        self.wait(0.5)

        # ------------------------------------------------ beat 2: wrap them around a circle, average the arrows
        self.play(FadeIn(rule), FadeIn(t_lbl), FadeIn(t_num), run_time=0.7)
        self.add(rolling, tips, marks)
        self.play(roll.animate.set_value(1.0), run_time=3.2)
        rolling.clear_updaters()
        self.add(circle)
        self.remove(rolling)
        self.bring_to_front(tips, marks)
        self.play(FadeIn(cross), run_time=0.4)
        self.bring_to_front(tips, marks)
        some = [int(i) for i in np.linspace(6, N - 7, 16)]
        spokes = VGroup(*[Arrow(C, p, buff=0, color=TRUE, stroke_width=2.5, tip_length=0.15, stroke_opacity=0.7,
                                max_tip_length_to_length_ratio=0.2) for p in rolled(B[0][some])])
        self.play(FadeIn(spokes), run_time=0.8)
        self.wait(0.8)
        self.play(FadeOut(spokes), FadeOut(marks), run_time=0.5)
        marks.clear_updaters()
        self.add(mean_arrow)
        self.play(grow.animate.set_value(1.0), FadeIn(col_lbl), run_time=0.8)
        self.play(FadeIn(col), run_time=0.6)
        self.wait(1.0)

        # ------------------------------------------------ beat 3: one point of the curve, the Gaussian's curve, the gap
        self.play(Create(x_axis), Create(y_axis), FadeIn(furniture), FadeIn(x_name), FadeIn(y_name), run_time=0.9)
        stem = Line(P(t.get_value(), 0), P(t.get_value(), average()[0]), color=AVERAGE, stroke_width=7)
        self.play(Create(stem), run_time=0.5)
        self.play(FadeIn(point), run_time=0.3)
        self.wait(0.6)
        self.play(FadeOut(stem), run_time=0.3)
        self.play(Create(bell), FadeIn(bell_lbl), run_time=1.0)
        self.wait(0.9)
        self.add(gap)                                          # for the Gaussian batch it is almost nothing
        self.bring_to_front(point)

        # ------------------------------------------------ beats 4 and 5: sweep the frequency, for each batch
        def sweep(k, back, forward, hold):
            self.play(FadeIn(row_name[k]), FadeIn(row_num[k]), *([FadeIn(formula)] if k == 0 else []), run_time=0.6)
            self.play(t.animate.set_value(0.0), run_time=back)
            self.add(shade, trace)
            self.bring_to_front(bell, gap, point)
            row_num[k].add_updater(lambda m: (m.set_value(score_so_far(k, swept.get_value())), pin_row(k)))
            self.play(t.animate.set_value(3.0), swept.animate.set_value(3.0), run_time=forward, rate_func=linear)
            row_num[k].clear_updaters()
            row_num[k].set_value(float(d["score"][k]))
            pin_row(k)
            self.wait(hold)

        sweep(0, 0.9, 3.2, 1.0)
        for k in (1, 2):
            self.play(t.animate.set_value(float(d["t"])), swept.animate.set_value(0.0), FadeOut(name_lbl[k - 1]),
                      row_name[k - 1].animate.set_opacity(0.6), row_num[k - 1].animate.set_opacity(0.6), run_time=0.8)
            self.remove(shade, trace)
            self.play(batch.animate.set_value(float(k)), FadeIn(name_lbl[k]), run_time=1.3)
            if k == 1:                                         # the first time the gap is big enough to point at
                s0 = t.get_value()
                gap_lbl = label("gap", ERROR).next_to(P(s0, (average()[0] + np.exp(-s0 * s0 / 2)) / 2), LEFT, buff=0.2)
                self.play(FadeIn(gap_lbl), run_time=0.4)
                self.wait(1.2)
                self.play(FadeOut(gap_lbl), run_time=0.3)
            else:
                self.wait(0.7)
            sweep(k, 0.6, 2.4, 0.9 if k == 1 else 2.4)
