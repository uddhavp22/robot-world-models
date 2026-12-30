"""Lecture 00: a script is a list of actions that never looks at the state.

Thesis: the table is a state of four numbers and a nudge is an action of two;
a script of 25 actions that carries the block to the wall from the recorded
start leaves it 0.30 short when the gripper starts 0.03 higher, because the
actions are the same whatever the state is.

Everything drawn is the notebook's own run (make_data.py s00): world.rollout
of the action (1, 0) 25 times from [0.15, 0.50, 0.45, 0.50] and from the
start with the gripper 0.03 higher. The blocks end at x = 0.92 and x = 0.62.

Beats
  1. one table; its state is read off it one number at a time, as lengths
     measured from the bottom left corner
  2. the script, 25 identical actions, and the action being played: an arrow
     on the gripper and its two numbers. The script plays, the state column
     changes on every step, the action never does. The block reaches the wall.
  3. rewind. The same table again, and a copy whose gripper starts 0.03 higher
  4. the same script plays on both. Left: 0.92. Right: the block squirts out
     and stops at 0.62, which is 0.30 short of where the script put it before.

Helpers defined here and not in common: Bench (a Table with a goal wall and an
action arrow, layered with z_index so lines can pass under the discs), column
(a NumberColumn whose brackets are set the right distance apart) and
ERROR_ON_TABLE (the error red, darkened so it reads on the pale table).
"""
import numpy as np
from manim import (
    DOWN, LEFT, RIGHT, UP, Arrow, Circle, Create, FadeIn, FadeOut, GrowArrow, LaggedStart, Line, RoundedRectangle,
    Scene, UpdateFromAlphaFunc, VGroup, linear, smooth,
)

from common import (
    BLOCK, CAPTION, GOAL, GRIPPER, INK, LABEL, MODEL, MUTED, READOUT, TICK, TRUE, NumberColumn, Table,
    assert_in_frame, label, load, number,
)

T = 25                                                           # actions in the script
ERROR_ON_TABLE = "#C4322B"                                       # ERROR, darkened for the pale table


def column(values, centre, names=None, size=38):
    """A NumberColumn with its brackets `width` apart, centred on the brackets.

    NumberColumn stores its width in `self.width`, which Mobject already uses as a
    property, so the brackets come out collapsed; they are placed again here.
    """
    c, width = NumberColumn(values, names=names, size=size), 1.25 * size / READOUT
    c.left.move_to(LEFT * (width / 2 + 0.16))
    c.right.move_to(RIGHT * (width / 2 + 0.16))
    c.shift(np.asarray(centre, dtype=float) - (c.left.get_center() + c.right.get_center()) / 2)
    return c.pin()


def stub(length, color, width, tip=0.2):
    """A short arrow pointing right, with a tip that does not shrink with it."""
    return Arrow(np.zeros(3), length * RIGHT, buff=0, color=color, stroke_width=width, tip_length=tip,
                 max_tip_length_to_length_ratio=1.0, max_stroke_width_to_length_ratio=100)


class Bench(VGroup):
    """The table, the wall the block should reach, and the action drawn on the gripper."""

    def __init__(self, state, side):
        super().__init__()
        self.table = Table(state, side=side)
        self.table.top.set_z_index(0)
        self.table.blocks.set_z_index(2)
        self.table.gripper.set_z_index(3)
        self.wall = Line(self.table.p((1, 0.03)), self.table.p((1, 0.97)), color=GOAL, stroke_width=8).set_z_index(1)
        self.add(self.table, self.wall)
        # the action: amber, with a dark edge so it reads on the pale table. Added to the group once it is drawn.
        self.arrow = VGroup(stub(0.17 * side, GRIPPER, 12), stub(0.17 * side, MODEL, 6)).set_z_index(4)
        self.arrow[0].tip.set_stroke(GRIPPER, width=6)
        self.set_state(state)

    def p(self, xy):
        self.table.side = self.table.top.width                   # the bench may have been scaled
        return self.table.p(xy)

    def set_state(self, state):
        self.table.side = self.table.top.width
        self.table.set_state(state)
        self.arrow.shift(self.table.gripper.get_center() - self.arrow[1].get_start())
        return self


class Loop(Scene):
    def construct(self):
        paths = load("s00")["paths"].astype(float)               # (3, 26, 4): start 0.00, 0.03, 0.06 too high

        def state_at(k, s):
            i = min(int(np.floor(s)), T - 1)
            f = s - i
            return (1 - f) * paths[k, i] + f * paths[k, i + 1]

        # ------------------------------------------------ the table, on the left
        A_CENTRE, A_SIDE = np.array([-3.3, 0.55, 0.0]), 5.2
        bench = Bench(paths[0, 0], A_SIDE).move_to(A_CENTRE)
        bench.set_state(paths[0, 0])
        tb = bench.table
        goal_lbl = label("goal", GOAL).rotate(np.pi / 2).next_to(bench.wall, RIGHT, buff=0.16)
        grip_lbl = label("gripper", GRIPPER).next_to(tb.gripper, UP, buff=0.14).set_z_index(5)
        block_lbl = label("block", GRIPPER).next_to(tb.blocks[0], UP, buff=0.14).set_z_index(5)

        # the scale of the table: 0 to 1 along each wall
        c00, c10, c01 = bench.p((0, 0)), bench.p((1, 0)), bench.p((0, 1))
        scale = VGroup(number(0, 0, size=TICK, color=MUTED).next_to(c00, DOWN + LEFT, buff=0.1),
                       number(1, 0, size=TICK, color=MUTED).next_to(c10, DOWN, buff=0.16),
                       number(1, 0, size=TICK, color=MUTED).next_to(c01, LEFT, buff=0.16))

        def measure(xy):
            """Two lines that read a position off the table: along from the left wall, up from the bottom wall."""
            x, y = xy
            kw = dict(color=GRIPPER, stroke_width=4)
            return (Line(bench.p((0, y)), bench.p((x, y)), **kw).set_z_index(1),
                    Line(bench.p((x, 0)), bench.p((x, y)), **kw).set_z_index(1))

        # ------------------------------------------------ the numbers, on the right
        COL_X = 4.45
        col = column(paths[0, 0], [COL_X, 1.6, 0],
                     names=[r"\text{gripper }x", r"\text{gripper }y", r"\text{block }x", r"\text{block }y"])
        state_lbl = label("state", TRUE, CAPTION).move_to(np.array([COL_X, 3.28, 0]))

        act = column([1.0, 0.0], [COL_X, -1.2, 0], names=[r"\text{right}", r"\text{up}"])
        act_lbl = label("action", MODEL, CAPTION).move_to(np.array([COL_X, -0.18, 0]))
        action = VGroup(act, act_lbl)

        # ------------------------------------------------ the script, along the bottom
        SY, X0, PITCH = -3.05, -5.15, 0.425
        script_lbl = label("script", MODEL).move_to(np.array([-6.62, SY, 0]), aligned_edge=LEFT)
        strip = VGroup(*[stub(0.3, MODEL, 4, tip=0.13).move_to(np.array([X0 + i * PITCH, SY, 0])) for i in range(T)])
        cursor = RoundedRectangle(width=0.42, height=0.46, corner_radius=0.07, color=INK, stroke_width=3)
        step_lbl = label("step").move_to(np.array([5.6, SY, 0]), aligned_edge=LEFT)
        step_no = number(0, 0, size=LABEL, color=INK)
        step_anchor = step_lbl.get_right() + 0.16 * RIGHT

        def pin_step(n):
            step_no.set_value(n)
            step_no.move_to(step_anchor, aligned_edge=LEFT)

        pin_step(T)
        assert_in_frame(bench, goal_lbl, scale, col, state_lbl, action, script_lbl, strip, step_lbl, step_no)
        pin_step(0)

        # everything that follows the script time s is set here, and only here
        live = {"benches": [(bench, 0)], "column": True, "readouts": []}

        def at(s):
            for b, k in live["benches"]:
                b.set_state(state_at(k, s))
            if live["column"]:
                col.set_values(state_at(0, s))
            for k, gy, bx in live["readouts"]:
                st = state_at(k, s)
                gy.set(st[1])
                bx.set(st[2])
            n = int(np.floor(s + 1e-6))
            for i, a in enumerate(strip):
                a.set_opacity(0.3 if i < n else 1.0)
            cursor.move_to(strip[min(n, T - 1)])
            pin_step(n)

        def play_script(s0, s1, run_time, rate_func=linear):
            # the animation is given the bench, the first mobject in the scene, so Manim redraws everything on every frame
            self.play(UpdateFromAlphaFunc(bench, lambda m, a: at(s0 + (s1 - s0) * a)), run_time=run_time, rate_func=rate_func)

        # ------------------------------------------------ beat 1: the table and its state
        self.play(FadeIn(bench), run_time=0.8)
        self.play(FadeIn(grip_lbl), FadeIn(block_lbl), run_time=0.5)
        self.play(FadeIn(col.left), FadeIn(col.right), FadeIn(col.names), FadeIn(state_lbl), FadeIn(scale), run_time=0.7)
        gx, gy = measure(paths[0, 0, 0:2])
        self.play(Create(gx), run_time=0.6)
        self.play(FadeIn(col.entries[0]), run_time=0.4)
        self.play(Create(gy), run_time=0.8)
        self.play(FadeIn(col.entries[1]), run_time=0.4)
        self.wait(0.3)
        self.play(FadeOut(gx), FadeOut(gy), run_time=0.3)
        bx, by = measure(paths[0, 0, 2:4])
        self.play(Create(bx), Create(by), run_time=0.8)
        self.play(FadeIn(col.entries[2]), FadeIn(col.entries[3]), run_time=0.4)
        self.wait(0.5)
        self.play(FadeOut(bx), FadeOut(by), FadeOut(scale), FadeOut(grip_lbl), FadeOut(block_lbl), run_time=0.4)
        self.play(FadeIn(goal_lbl), run_time=0.5)

        # ------------------------------------------------ beat 2: the script plays
        at(0)
        self.play(LaggedStart(*[FadeIn(a, shift=0.15 * RIGHT) for a in strip], lag_ratio=0.05), FadeIn(script_lbl), run_time=1.3)
        self.play(FadeIn(cursor), FadeIn(step_lbl), FadeIn(step_no), run_time=0.4)
        self.play(GrowArrow(bench.arrow[0]), GrowArrow(bench.arrow[1]), FadeIn(action), run_time=0.7)
        bench.add(bench.arrow)
        self.wait(0.6)
        play_script(0, 1, 0.9, smooth)                           # the first action, slowly
        self.wait(0.4)
        play_script(1, T, 4.6)
        self.wait(1.0)

        # ------------------------------------------------ beat 3: rewind, and a second start
        self.play(FadeOut(VGroup(col, state_lbl)), run_time=0.5)
        live["column"] = False
        play_script(T, 0, 1.2, smooth)
        B_SIDE, L_CENTRE, R_CENTRE = 4.2, np.array([-4.0, 1.25, 0.0]), np.array([4.0, 1.25, 0.0])
        target = bench.copy().scale(B_SIDE / A_SIDE).move_to(L_CENTRE)
        self.play(bench.animate.scale(B_SIDE / A_SIDE).move_to(L_CENTRE),
                  goal_lbl.animate.next_to(target.wall, RIGHT, buff=0.14), run_time=0.9)
        bench.set_state(paths[0, 0])
        ACT_X = 0.6
        self.play(action.animate.shift(np.array([ACT_X - COL_X, 1.0 + 1.2, 0])), run_time=0.8)

        other = bench.copy().move_to(R_CENTRE)
        other.set_state(paths[0, 0])
        self.play(FadeIn(other), run_time=0.7)

        class Readout(VGroup):
            """A name and a live number under a table; the number is pinned to the name."""

            def __init__(self, name, value, centre):
                super().__init__(label(name), number(value, 2, size=READOUT))
                self.arrange(RIGHT, buff=0.25).move_to(centre)
                self.anchor = self[0].get_right() + 0.25 * RIGHT

            def set(self, v):
                self[1].set_value(float(v))
                self[1].move_to(self.anchor, aligned_edge=LEFT)

        rows = []
        for b in (bench, other):
            x = b.table.top.get_center()[0]
            rows.append((Readout("gripper y", paths[0, 0, 1], np.array([x, -1.33, 0])),
                         Readout("block x", paths[0, 0, 2], np.array([x, -1.9, 0]))))
        self.play(*[FadeIn(r) for pair in rows for r in pair], run_time=0.5)

        # the copy starts 0.03 higher; a ring stays where the recorded start was
        was = Circle(radius=other.table.gripper.width / 2, color=GRIPPER, stroke_width=3).move_to(other.table.gripper).set_z_index(1)
        higher = label("0.03 higher", ERROR_ON_TABLE, CAPTION).set_z_index(5)
        higher.next_to(other.p((0.05, 0.66)), RIGHT, buff=0)
        self.add(was)

        def nudge(m, a):
            st = paths[0, 0] + a * (paths[1, 0] - paths[0, 0])
            other.set_state(st)
            rows[1][0].set(st[1])
        self.play(UpdateFromAlphaFunc(bench, nudge), run_time=0.9)
        assert_in_frame(other, target, *[r for pair in rows for r in pair])
        self.play(FadeIn(higher), run_time=0.5)
        self.wait(0.9)

        # ------------------------------------------------ beat 4: the same script on both
        live["benches"] = [(bench, 0), (other, 1)]
        live["readouts"] = [(0, *rows[0]), (1, *rows[1])]
        play_script(0, T, 6.0)
        self.wait(0.3)
        end0, end1 = paths[0, T, 2:4], paths[1, T, 2:4]
        ring = Circle(radius=other.table.blocks[0].width / 2, color=BLOCK["red"], stroke_width=4).move_to(other.p(end0)).set_z_index(1)
        self.play(Create(ring), run_time=0.7)
        y = 0.22
        a, b = other.p((end1[0], y)), other.p((end0[0], y))
        span = VGroup(Line(a, b), Line(a + 0.13 * UP, a + 0.13 * DOWN), Line(b + 0.13 * UP, b + 0.13 * DOWN))
        span.set_stroke(ERROR_ON_TABLE, width=5).set_z_index(4)
        drop = VGroup(Line(other.p(end1), a), Line(other.p(end0), b)).set_stroke(ERROR_ON_TABLE, width=2.5).set_z_index(1)
        short = number(0.30, 2, size=READOUT, color=ERROR_ON_TABLE).next_to(span, DOWN, buff=0.14).set_z_index(5)
        self.play(Create(drop[0]), Create(drop[1]), run_time=0.5)
        self.play(Create(span[0]), FadeIn(span[1]), FadeIn(span[2]), run_time=0.7)
        self.play(FadeIn(short), run_time=0.4)
        self.wait(2.4)
