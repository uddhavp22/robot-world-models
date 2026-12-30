"""Lecture 10: squared error on the answer gives the average, squared error on a velocity gives one answer or the other.

Thesis: when the data says -1 half of the time and +1 the other half, the
output with the lowest squared error is 0, which is never in the data; a
velocity trained with squared error averages only the training lines that pass
through one place at one time, most of those go to the same answer, and so
every noise point that floats along it lands on -1 or on +1.

Everything drawn is the one-number example from the notebook (make_data.py
s10): its 60 training lines, the lines through x = 0.5 at time 0.5 that the
text works through (88% go up at velocity +1, 12% go down at velocity -3,
average +0.52), its formula for the average velocity, and its 60 floating
points (55% land on +1, 45% on -1). The notebook does not train a network in
this small case, it uses the formula, and so does the clip.

Colours: blue is data (the two answers and the training lines), gray is noise,
violet is an average (the squared-error output, and the average velocity),
amber is what the flow produces (the floating points).

Beats
  1. the plane of time against x, the two answers at time 1; an output slides
     from +1 to 0 while its squared error falls from 2.00 to 1.00
  2. noise at time 0; one training line slowly, with its velocity, then all 60
  3. one place, x = 0.5 at time 0.5: the lines through it, 88% up and 12% down,
     and their average velocity as one violet arrow
  4. the same average at every place: the current
  5. 60 noise points float along it and land on the two answers
"""
import numpy as np
from manim import (
    DOWN, LEFT, RIGHT, UP, Circle, Create, Dot, FadeIn, FadeOut, LaggedStart, Line, Polygon, Scene, Transform,
    UpdateFromAlphaFunc, ValueTracker, VGroup, linear, smooth,
)

from common import (
    AVERAGE, AXIS, CAPTION, EQ, GRID, INK, LABEL, MODEL, MUTED, TICK, TRUE, assert_in_frame, label, load, maths,
    number, polyline,
)


def dart(start, end, color, width=3.0, tip=0.14, opacity=1.0):
    """A small arrow: a line and a filled triangle. Manim's Arrow rescales its tip on short arrows."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    along = (end - start) / np.linalg.norm(end - start)
    across = np.array([-along[1], along[0], 0.0])
    neck = end - tip * along
    shaft = Line(start, neck, color=color, stroke_width=width, stroke_opacity=opacity)
    head = Polygon(end, neck + 0.42 * tip * across, neck - 0.42 * tip * across, stroke_width=0,
                   fill_color=color, fill_opacity=opacity)
    return VGroup(shaft, head)


class Flow(Scene):
    def construct(self):
        d = load("s10")
        X0, W, Y0, LO, HI = -5.9, 9.3, 0.42, -2.9, 2.9         # the plot: time 0..1 across, x from -2.9 to 2.9 up

        def P(t, x):
            return np.array([X0 + t * W, Y0 + x, 0.0])

        # ------------------------------------------------ the plane
        x_axis = Line(P(0, LO), P(1, LO), color=AXIS, stroke_width=2.5)
        y_axis = Line(P(0, LO), P(0, HI), color=AXIS, stroke_width=2.5)
        end_line = Line(P(1, LO), P(1, HI), color=GRID, stroke_width=2.5)
        furniture = VGroup()
        for v, word, colour in ((0.0, "noise", MUTED), (0.5, "time", MUTED), (1.0, "data", TRUE)):
            p = P(v, LO)
            furniture.add(Line(p, p + 0.1 * DOWN, color=AXIS, stroke_width=2.5))
            num = number(v, 1, size=TICK, color=MUTED).next_to(p, DOWN, buff=0.2)
            furniture.add(num, label(word, colour).next_to(num, DOWN, buff=0.14))
        for v in (-2, -1, 0, 1, 2):
            p = P(0, v)
            furniture.add(Line(p, p + 0.1 * LEFT, color=AXIS, stroke_width=2.5))
            furniture.add(number(v, 0, size=TICK, color=MUTED).next_to(p, LEFT, buff=0.2))
        furniture.add(maths("x", size=CAPTION, color=MUTED).move_to(P(0, HI) + 0.38 * LEFT + 0.12 * DOWN))

        answers = VGroup(*[Dot(P(1, a), radius=0.11, color=TRUE) for a in (+1, -1)])
        answer_names = VGroup(*[maths(s, size=CAPTION, color=TRUE).next_to(P(1, a), RIGHT, buff=0.3)
                                for a, s in ((+1, "+1"), (-1, "-1"))])
        MARGIN = P(1, 0)[0] + 1.0                              # where the notes beside the answers start

        def note(text, x, colour, line=0, lines=1):
            """A short label in the right margin, on the row of the value x."""
            m = label(text, colour)
            y = P(1, x)[1] + (0.19 if lines == 2 else 0.0) - 0.38 * line
            return m.move_to(np.array([MARGIN, y, 0.0]), aligned_edge=LEFT)

        # ------------------------------------------------ beat 1: squared error on the answer
        out = ValueTracker(1.0)                                 # the output being scored
        ring = Circle(radius=0.2, color=AVERAGE, stroke_width=5).move_to(P(1, 1))
        ring.add_updater(lambda m: m.move_to(P(1, out.get_value())))
        sq_name = label("squared error", AVERAGE)
        sq_value = number(2.0, 2, color=INK, size=LABEL)

        def place_readout(m=None):
            y = P(1, out.get_value())[1]
            sq_name.move_to(np.array([MARGIN, y, 0.0]), aligned_edge=LEFT)
            sq_value.set_value(out.get_value() ** 2 + 1)        # half (y - 1)^2 plus half (y + 1)^2
            sq_value.next_to(sq_name, RIGHT, buff=0.2)
        place_readout()
        sq_name.add_updater(place_readout)
        assert_in_frame(furniture, sq_value, answer_names)

        self.play(Create(x_axis), Create(y_axis), FadeIn(furniture), FadeIn(end_line), run_time=1.0)
        self.play(FadeIn(answers, scale=0.6), FadeIn(answer_names), run_time=0.7)
        self.wait(0.6)
        self.play(Create(ring), FadeIn(sq_name), FadeIn(sq_value), run_time=0.7)
        self.wait(0.9)
        self.play(out.animate.set_value(0.0), run_time=2.2, rate_func=smooth)
        self.wait(1.1)
        sq_name.clear_updaters()
        ring.clear_updaters()
        self.play(FadeOut(sq_value), run_time=0.4)

        # ------------------------------------------------ beat 2: the training lines
        eps, a = d["eps"], d["a"]
        noise = VGroup(*[Dot(P(0, e), radius=0.05, color=MUTED) for e in eps])
        lines = VGroup(*[Line(P(0, e), P(1, b), color=TRUE, stroke_width=2, stroke_opacity=0.5) for e, b in zip(eps, a)])
        self.play(LaggedStart(*[FadeIn(m, scale=0.5) for m in noise], lag_ratio=0.02), run_time=0.9)

        first = Line(P(0, eps[0]), P(1, a[0]), color=TRUE, stroke_width=4)
        rider = Dot(P(0, eps[0]), radius=0.08, color=TRUE)
        vel = VGroup(label("velocity", TRUE), number(float(a[0] - eps[0]), 2, True, LABEL, INK)).arrange(RIGHT, buff=0.2)
        vel.move_to(P(0.34, float(eps[0]) + 0.34 * float(a[0] - eps[0]) + 0.45))
        self.add(rider)
        self.play(Create(first), UpdateFromAlphaFunc(rider, lambda m, s: m.move_to(P(s, eps[0] + s * (a[0] - eps[0])))),
                  FadeIn(vel), run_time=1.8, rate_func=linear)
        self.wait(1.0)
        self.play(FadeOut(vel), FadeOut(rider), run_time=0.4)
        lines_name = label("training lines", TRUE).move_to(P(0.8, 2.35))
        self.play(LaggedStart(*[Create(m) for m in lines[1:]], lag_ratio=0.03), FadeIn(lines_name), run_time=1.8)
        self.remove(first)
        lines[0].set_stroke(width=2, opacity=0.5)
        self.add(lines[0])
        self.wait(1.0)

        # ------------------------------------------------ beat 3: one place, the lines through it
        pt, px = float(d["place"][0]), float(d["place"][1])
        self.play(lines.animate.set_stroke(opacity=0.14), FadeOut(lines_name), run_time=0.5)
        here = Circle(radius=0.15, color=INK, stroke_width=4).move_to(P(pt, px))
        self.play(Create(here), run_time=0.5)
        t_eps, t_a = d["through_eps"], d["through_a"]
        up = VGroup(*[Line(P(0, e), P(1, b), color=TRUE, stroke_width=2, stroke_opacity=0.55)
                      for e, b in zip(t_eps, t_a) if b > 0])
        down = VGroup(*[Line(P(0, e), P(1, b), color=TRUE, stroke_width=2, stroke_opacity=0.55)
                        for e, b in zip(t_eps, t_a) if b < 0])
        share = float(d["share_up"])
        up_notes = VGroup(note(f"{round(100 * share)}% of the lines", +1, TRUE, 0, 2), note("velocity +1", +1, INK, 1, 2))
        down_notes = VGroup(note(f"{round(100 * (1 - share))}% of the lines", -1, TRUE, 0, 2),
                            note("velocity \u22123", -1, INK, 1, 2))
        assert_in_frame(up_notes, down_notes)
        self.bring_to_front(here)
        self.play(LaggedStart(*[Create(m) for m in up], lag_ratio=0.03), FadeIn(up_notes), run_time=1.3)
        self.wait(0.7)
        self.play(LaggedStart(*[Create(m) for m in down], lag_ratio=0.1), FadeIn(down_notes), run_time=1.0)
        self.wait(0.9)
        self.play(FadeOut(lines), FadeOut(noise), up.animate.set_stroke(opacity=0.2), down.animate.set_stroke(opacity=0.3),
                  run_time=0.6)

        v_here = float(d["v_here"])
        mean_name = label("average velocity", AVERAGE).move_to(P(0.745, 2.84))
        mean = VGroup(maths(rf"{share:.2f}\times(+1)", size=EQ), maths("+", size=EQ),
                      maths(rf"{1 - share:.2f}\times(-3)", size=EQ), maths("=", size=EQ),
                      maths(rf"{v_here:+.2f}", size=EQ, color=AVERAGE)).arrange(RIGHT, buff=0.16)
        mean.move_to(P(0.745, 2.2))
        big = dart(P(pt, px), P(pt + 0.14, px + 0.14 * v_here), AVERAGE, 6, 0.24)
        self.play(FadeIn(mean_name), FadeIn(mean), run_time=0.8)
        self.play(Create(big[0]), FadeIn(big[1]), run_time=0.7)
        self.wait(1.7)

        # ------------------------------------------------ beat 4: the same average at every place
        self.play(FadeOut(up), FadeOut(down), FadeOut(up_notes), FadeOut(down_notes), FadeOut(mean), FadeOut(here),
                  run_time=0.6)
        gt, gx, gv = d["grid_t"], d["grid_x"], d["grid_v"]
        STEP = 0.048                                            # each arrow shows where a point is 0.048 of a time unit later

        def field_arrow(t, x, v):
            return dart(P(t, x), P(t + STEP, x + STEP * v), AVERAGE, 2.5, 0.11, 0.8)

        self.play(Transform(big, field_arrow(pt, px, v_here)), run_time=0.6)
        field = VGroup(*[field_arrow(gt[i, j], gx[i, j], gv[i, j]) for i in range(gt.shape[0]) for j in range(gt.shape[1])
                         if not (abs(gt[i, j] - pt) < 1e-6 and abs(gx[i, j] - px) < 1e-6)])
        self.play(LaggedStart(*[FadeIn(m, scale=0.4) for m in field], lag_ratio=0.012), run_time=1.9)
        self.wait(0.6)

        # ------------------------------------------------ beat 5: noise points float along it
        path = d["float"]                                       # (101, 60): where each point is at time 0, 0.01, ..., 1
        taus = np.linspace(0, 1, len(path))
        points = VGroup(*[Dot(P(0, x), radius=0.065, color=MODEL) for x in path[0]])
        trails = VGroup(*[polyline(np.stack([P(s, x) for s, x in zip(taus, path[:, k])]), MODEL, 2, 0.6)
                          for k in range(path.shape[1])])
        points_name = label("floating points", MODEL).move_to(P(0.02, 2.84), aligned_edge=LEFT)
        self.play(LaggedStart(*[FadeIn(m, scale=0.5) for m in points], lag_ratio=0.02), FadeIn(points_name), run_time=0.9)
        self.wait(0.5)

        def ride(group, s):
            for k, m in enumerate(group):
                m.move_to(P(s, float(np.interp(s, taus, path[:, k]))))

        self.add(trails, points)
        self.play(*[Create(m) for m in trails], UpdateFromAlphaFunc(points, ride), run_time=5.6, rate_func=linear)
        landed_up = float(np.mean(path[-1] > 0))
        landed = VGroup(note(f"{round(100 * landed_up)}% of the points", +1, MODEL),
                        note(f"{round(100 * (1 - landed_up))}% of the points", -1, MODEL))
        assert_in_frame(landed, points_name, mean_name)
        self.play(FadeIn(landed), run_time=0.6)
        self.wait(2.4)
