"""Lecture 08, experiment 2: surprise is the gap between what LeWM expected and what it then saw.

Thesis: surprise is the gap between the description LeWM expected next and the
description the encoder gives the picture that came; it stays low while the
table obeys its physics and jumps on the frame where something impossible
happens.

Everything drawn is film number 7 of the notebook's 300 (make_data.py s08), the
one in its filmstrip: the real table states, the block teleported at table
step 20 exactly as the notebook does it, the real checkpoint's expected and
seen descriptions, and the surprise it computes, 1/64 of the squared gap.
Blue is what was seen (the encoder on the real picture), amber is what LeWM
expected, red is the gap between them and the surprise made from it, white
marks the teleport.

Beats
  1. the film's first picture, an empty plot, and the picture's description
     (the first 4 of its 64 numbers)
  2. step 5, slowly: LeWM turns what it saw into what it expects next; the
     table plays five steps; the encoder describes the new picture; the gap
     between the two, entry by entry; the surprise, 0.004; the first point of
     the trace
  3. steps 10 and 15, faster: expected and seen keep agreeing, the trace stays flat
  4. step 20: the block teleports; seen no longer matches expected, the gaps
     are large, the surprise jumps to 1.499
  5. steps 25 to 40: the block stays put, LeWM expects that, the trace drops back
"""
import numpy as np
from manim import (
    DOWN, LEFT, RIGHT, UP, Arrow, Circle, Create, DashedLine, DashedVMobject, Dot, FadeIn, FadeOut, GrowArrow, Line,
    ManimColor, Scene, UpdateFromAlphaFunc, VGroup, interpolate_color, linear, smooth,
)

from common import (
    AXIS, BLOCK, ERROR, INK, LABEL, MODEL, MUTED, READOUT, TICK, TRUE, NumberColumn, Table, assert_in_frame, label, load,
    maths, number, polyline,
)

SHOWN = 4                                                             # entries of each description on screen


def column(values, color, size=28, width=1.25):
    """A common.NumberColumn with its brackets at the intended width.

    NumberColumn stores its width in `self.width`, which on a Mobject is a property that
    measures the (still empty) group, so its brackets end up 0.3 apart and cut through the
    digits. Until that is fixed in common.py the brackets are put back here.
    """
    c = NumberColumn(values, size=size, color=color)
    half = width * size / READOUT / 2 + 0.16
    c.left.move_to(half * LEFT)
    c.right.move_to(half * RIGHT)
    return c.pin()


def put(col, point):
    """Move a column so the middle of its brackets is at `point`."""
    col.shift(np.asarray(point, dtype=float) - (col.left.get_center() + col.right.get_center()) / 2)
    return col.pin()


class Surprise(Scene):
    def construct(self):
        d = load("s08")
        states, seen, expected, surprise = d["states"], d["seen"], d["expected"], d["surprise"]
        film = states.copy()
        film[20:, 2:4] = d["block_after"]                             # the doctored film: the block is elsewhere from step 20
        ticks_t = np.arange(len(states))

        # ------------------------------------------------ the film, on the left
        table = Table(states[0], side=3.1).move_to(np.array([-5.05, 1.5, 0.0]))
        table.gripper.set_z_index(2)
        counter = VGroup(label("table step"), number(0, 0, size=LABEL, color=INK)).arrange(RIGHT, buff=0.16)
        counter.next_to(table.top, UP, buff=0.16, aligned_edge=LEFT)
        count_at = counter[0].get_right()

        def show_table(arr, s):
            table.set_state([np.interp(s, ticks_t, arr[:, j]) for j in range(arr.shape[1])])

        def show_step(s):
            counter[1].set_value(s)
            counter[1].next_to(count_at, RIGHT, buff=0.16)

        def play_film(arr, t0, t1):
            return (UpdateFromAlphaFunc(table, lambda m, a: show_table(arr, t0 + (t1 - t0) * a)),
                    UpdateFromAlphaFunc(counter, lambda m, a: show_step(t0 + (t1 - t0) * a)))

        # ------------------------------------------------ seen, expected, gap: three descriptions as numbers
        row_y = 2.05
        at_seen, at_exp, at_gap = (np.array([x, row_y, 0.0]) for x in (-1.3, 1.8, 4.9))
        col_seen = put(column(seen[0][:SHOWN], TRUE), at_seen)
        col_exp = put(column(seen[0][:SHOWN], TRUE), at_seen)         # starts as a copy of what was seen
        col_gap = put(column((expected[0] - seen[1])[:SHOWN], ERROR), at_gap)

        def header(text, color, at):
            return label(text, color).move_to(at + (col_seen.left.height / 2 + 0.3) * UP)

        def more(at):
            return maths(r"\vdots", color=MUTED).move_to(at + (col_seen.left.height / 2 + 0.3) * DOWN)

        hdr_seen, hdr_exp, hdr_gap = header("seen", TRUE, at_seen), header("expected", MODEL, at_exp), header("gap", ERROR, at_gap)
        more_seen, more_exp, more_gap = more(at_seen), more(at_exp), more(at_gap)

        enc = Arrow(np.array([table.top.get_right()[0] + 0.12, row_y, 0]), np.array([col_seen.left.get_left()[0] - 0.12, row_y, 0]),
                    buff=0, color=MUTED, stroke_width=4, tip_length=0.2)
        enc_lbl = label("enc").next_to(enc, UP, buff=0.12)
        pred = Arrow(np.array([col_seen.right.get_right()[0] + 0.14, row_y, 0]), np.array([at_exp[0] - 0.77 - 0.14, row_y, 0]),
                     buff=0, color=MODEL, stroke_width=4, tip_length=0.2)
        pred_lbl = label("LeWM", MODEL).next_to(pred, UP, buff=0.12)

        def roll(col, v0, v1):
            v0, v1 = np.asarray(v0)[:SHOWN], np.asarray(v1)[:SHOWN]
            return UpdateFromAlphaFunc(col, lambda m, a: m.set_values(v0 + (v1 - v0) * a))

        # ------------------------------------------------ the formula and its number
        formula = maths(r"\text{surprise}_t=\tfrac{1}{64}\,\lVert\,\hat z_t-\mathrm{enc}(o_t)\,\rVert^2=",
                        substrings_to_isolate=[r"\hat z_t", r"\mathrm{enc}(o_t)"])
        formula.set_color_by_tex(r"\hat z_t", MODEL)
        formula.set_color_by_tex(r"\mathrm{enc}(o_t)", TRUE)
        readout = number(surprise[0], 3, color=ERROR)
        formula.move_to(np.array([1.8 - (readout.width + 0.2) / 2, 0.22, 0.0]))
        read_at = formula.get_right() + 0.2 * RIGHT

        def show(value):
            readout.set_value(float(value))
            readout.move_to(read_at, aligned_edge=LEFT)

        show(surprise[0])

        # ------------------------------------------------ the plot: surprise at each table step
        px0, px1, py0, py1, top = -5.3, 6.2, -2.7, -0.45, 1.6

        def P(step, value):
            return np.array([px0 + (px1 - px0) * step / 40, py0 + (py1 - py0) * value / top, 0.0])

        x_axis = Line(P(0, 0), P(40, 0), color=AXIS, stroke_width=2.5)
        y_axis = Line(P(0, 0), P(0, top), color=AXIS, stroke_width=2.5)
        furniture = VGroup()
        for s in range(0, 41, 5):
            furniture.add(Line(P(s, 0), P(s, 0) + 0.1 * DOWN, color=AXIS, stroke_width=2.5),
                          number(s, 0, size=TICK, color=MUTED).next_to(P(s, 0), DOWN, buff=0.2))
        for v in (0, 0.5, 1.0, 1.5):
            furniture.add(Line(P(0, v), P(0, v) + 0.1 * LEFT, color=AXIS, stroke_width=2.5),
                          number(v, 1, size=TICK, color=MUTED).next_to(P(0, v), LEFT, buff=0.2))
        x_name = label("table step").move_to(np.array([px1, -3.38, 0.0]), aligned_edge=RIGHT)
        y_name = label("surprise", ERROR).rotate(np.pi / 2).move_to(np.array([px0 - 1.05, (py0 + py1) / 2, 0.0]))

        pts = [P(5 * (i + 1), v) for i, v in enumerate(surprise)]      # the eight points of the trace
        trace = polyline(np.stack([pts[0], pts[0]]), ERROR, 5)
        head = Dot(pts[0], radius=0.075, color=ERROR)
        low_note = number(surprise[0], 3, size=TICK, color=ERROR).next_to(pts[0], UP, buff=0.16)
        peak_note = number(surprise[3], 3, size=TICK, color=ERROR).next_to(pts[3], RIGHT, buff=0.2).shift(0.05 * DOWN)
        jump_line = DashedLine(P(20, 0), P(20, top), color=INK, stroke_width=2.5, dash_length=0.1)
        jump_lbl = label("teleport", INK).move_to(np.array([P(20, 0)[0], -3.38, 0.0]))
        was = DashedVMobject(Circle(radius=Table.R_BLOCK * table.side, color=BLOCK["red"], stroke_width=3.5), num_dashes=14)
        was.set_z_index(1)                                            # where the block was: under the gripper, over the table

        def extend(k, **kw):
            """Draw the trace on from point k - 1 to point k, with the readout following."""
            a0, a1, v0, v1 = pts[k - 1], pts[k], surprise[k - 1], surprise[k]

            def grow(m, a):
                m.set_points_as_corners(np.stack(pts[:k] + [a0 + (a1 - a0) * a]))
            return (UpdateFromAlphaFunc(trace, grow, **kw),
                    UpdateFromAlphaFunc(head, lambda m, a: m.move_to(a0 + (a1 - a0) * a), **kw),
                    UpdateFromAlphaFunc(readout, lambda m, a: show(v0 + (v1 - v0) * a), **kw))

        assert_in_frame(table, counter, hdr_seen, hdr_exp, hdr_gap, col_gap, x_name, y_name, furniture, formula, readout)

        # ------------------------------------------------ beat 1: the first picture and its description
        self.play(FadeIn(table), FadeIn(counter), run_time=0.8)
        self.play(Create(x_axis), Create(y_axis), FadeIn(furniture), FadeIn(x_name), FadeIn(y_name), run_time=0.8)
        self.play(GrowArrow(enc), FadeIn(enc_lbl), run_time=0.5)
        self.play(FadeIn(col_seen), FadeIn(hdr_seen), FadeIn(more_seen), run_time=0.7)
        self.wait(0.7)

        # ------------------------------------------------ beat 2: step 5, slowly
        z0, z1 = seen[0][:SHOWN], expected[0][:SHOWN]

        def predict(m, a):
            put(m, at_seen + (at_exp - at_seen) * a)
            m.set_values(z0 + (z1 - z0) * a)
            m.entries.set_color(interpolate_color(ManimColor(TRUE), ManimColor(MODEL), a))

        self.add(col_exp)
        self.play(GrowArrow(pred), FadeIn(pred_lbl), UpdateFromAlphaFunc(col_exp, predict), run_time=1.3)
        self.play(FadeIn(hdr_exp), FadeIn(more_exp), run_time=0.4)
        self.wait(0.6)
        self.play(*play_film(film, 0, 5), run_time=1.0, rate_func=linear)
        self.play(roll(col_seen, seen[0], seen[1]), run_time=0.6)
        self.wait(0.5)
        self.play(FadeIn(col_gap), FadeIn(hdr_gap), FadeIn(more_gap), run_time=0.7)
        self.wait(0.6)
        self.play(FadeIn(formula), FadeIn(readout), run_time=0.7)
        self.wait(0.7)
        self.add(trace)
        self.play(FadeIn(head), FadeIn(low_note), run_time=0.5)
        self.wait(0.7)

        # ------------------------------------------------ beats 3 to 5: the rest of the film
        def step(k, t_predict, t_film, t_look, t_gap, teleport=False):
            """Frame k (table step 5k): expect, play, look, compare."""
            self.play(roll(col_exp, expected[k - 2], expected[k - 1]), col_gap.entries.animate.set_opacity(0.25),
                      run_time=t_predict)
            self.play(*play_film(states if teleport else film, 5 * (k - 1), 5 * k), run_time=t_film, rate_func=linear)
            if teleport:                                             # the block vanishes here and appears there
                was.move_to(table.blocks[0])
                self.play(Create(was), run_time=0.4)
                self.play(table.blocks[0].animate.set_opacity(0), run_time=0.3)
                show_table(film, 5 * k)
                self.play(table.blocks[0].animate.set_opacity(1), Create(jump_line), FadeIn(jump_lbl), run_time=0.5)
                self.wait(0.5)
            self.play(roll(col_seen, seen[k - 1], seen[k]), run_time=t_look)
            if teleport:
                self.wait(0.3)
            col_gap.set_values((expected[k - 1] - seen[k])[:SHOWN])
            self.play(col_gap.entries.animate.set_opacity(1), *extend(k - 1), run_time=t_gap,
                      rate_func=smooth)
            self.add(Dot(pts[k - 1], radius=0.05, color=ERROR))
            self.bring_to_front(head)

        self.add(Dot(pts[0], radius=0.05, color=ERROR))
        self.bring_to_front(head)
        step(2, 0.6, 0.7, 0.4, 0.5)
        step(3, 0.6, 0.7, 0.4, 0.5)
        self.wait(0.3)
        step(4, 0.6, 0.9, 0.7, 1.2, teleport=True)
        self.play(FadeIn(peak_note), run_time=0.4)
        self.wait(0.9)
        for k in (5, 6, 7, 8):
            step(k, 0.4, 0.5, 0.3, 0.45)
        self.wait(2.4)
