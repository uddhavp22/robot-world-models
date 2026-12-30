"""Lecture 01: a push in proportion to the error is a spring; a brake against the velocity makes it settle.

Thesis: with u = kp e the force is zero at the target but the cart arrives at
full speed, so it swings between 0 and 2 for ever; taking away kd v brakes the
cart before it gets there and it stops on the target.

Everything drawn is the notebook's own simulate() (make_data.py s01): the
1 kg cart from 0 to the target at 1, first with the "second try" controller
u = 20 e, then with the "third try" controller u = 20 e - 9 v. The first turns
around at 2.00 and comes back to 0.00; the second never passes 1.000.

The trace is a strip chart: position runs across, exactly under the rail, and
time runs down, so the pen is always straight below the cart.

Beats
  1. the rail, the cart at 0, the target at 1; the error is the red span
  2. u = kp e: the force is 20 times the span, drawn as the amber arrow
  3. the run, slowed at the first crossing: error 0, force 0, velocity 4.47,
     and the cart sails through. It swings between 0 and 2.
  4. the cart goes back to 0 and the first trace stays, dimmed. The rule gains
     the term - kd v, drawn as the teal arrow against the motion
  5. the run again: the brake grows with the speed, the force turns round
     before the target, and the trace runs down the target line
  6. both traces, named

Helpers defined here and not in common: Push (an arrow whose length is a
force, so it can shrink to nothing and change side), Row (a named live number
in the ledger) and pace (video time -> simulated time with slow passages).
"""
import numpy as np
from manim import (
    DOWN, LEFT, RIGHT, UP, Circle, Create, Dot, FadeIn, FadeOut, Line, RoundedRectangle, Scene, UpdateFromAlphaFunc,
    VGroup, VMobject, Write, linear, smooth,
)

from common import (
    AXIS, BG, CAPTION, EQ, EQ_DISPLAY, ERROR, GOAL, GRID, INK, MODEL, MUTED, READOUT, RIVAL, TICK, TRUE,
    assert_in_frame, label, load, maths, number,
)


def P3(x, y):
    return np.array([x, y, 0.0])


class Push(VGroup):
    """An arrow along the rail whose length is a force. It can shrink to nothing and point either way."""

    def __init__(self, color, width=7, tip=0.26):
        super().__init__()
        self.tip = tip
        self.shaft = VMobject(stroke_color=color, stroke_width=width)
        self.head = VMobject(fill_color=color, fill_opacity=1, stroke_width=0)
        self.add(self.shaft, self.head)
        self.put(P3(0, 0), 0.0)

    def put(self, start, dx):
        side, t = (1.0 if dx >= 0 else -1.0), min(self.tip, abs(dx))       # a very short arrow has a short head
        end, neck = start + dx * RIGHT, start + (dx - side * t) * RIGHT
        self.shaft.set_points_as_corners([start, neck])
        self.head.set_points_as_corners([end, neck + 0.55 * t * UP, neck + 0.55 * t * DOWN, end])
        return self


def pace(start_speed, legs, end):
    """Video time -> simulated time. `legs` is a list of (seconds of video, speed at the end of them);
    the speed changes linearly inside a leg, and the last speed is kept until the simulated time reaches `end`.
    Returns (total video seconds, function from a fraction of the video to simulated time)."""
    tau, speed = [0.0], [start_speed]
    for seconds, v in legs:
        tau.append(tau[-1] + seconds)
        speed.append(v)
    grid = np.linspace(0, tau[-1], 2001)
    v = np.interp(grid, tau, speed)
    s = np.concatenate([[0], np.cumsum((v[1:] + v[:-1]) / 2 * np.diff(grid))])
    total = tau[-1] + (end - s[-1]) / speed[-1]
    grid, s = np.append(grid, total), np.append(s, end)
    return total, lambda a: float(np.interp(a * total, grid, s))


class Feedback(Scene):
    def construct(self):
        d = load("s01")
        runs = {"p": d["p"], "pd": d["pd"]}                     # rows: t, x, v, u
        kp, kd, dt = float(d["kp"]), float(d["kd"]), float(d["dt"])
        END = float(d["p"][0, -1])

        # ------------------------------------------------ geometry: position across, time down
        X0, S, RAIL = -5.05, 2.7, 1.75                          # where position 0 is, units per unit of position
        TOP, SEC = 1.0, 0.93                                    # where t = 0 is, units per second
        NEWTON = 0.1                                            # arrow length per newton
        BODY_W, BODY_H = 0.9, 0.55
        BODY_Y, BRAKE_Y, SPAN_Y = RAIL + 0.2 + BODY_H / 2, RAIL + 1.13, RAIL - 0.37

        def X(x):
            return X0 + S * x

        def Y(t):
            return TOP - SEC * t

        left, right, bottom = X(-0.3), X(2.3), Y(4)

        # ------------------------------------------------ the rail and the chart under it
        rail = Line(P3(left, RAIL), P3(right, RAIL), color=AXIS, stroke_width=4)
        rail_ticks = VGroup(*[Line(P3(X(k), RAIL), P3(X(k), RAIL - 0.13), color=AXIS, stroke_width=3) for k in (0, 1, 2)])
        guides = VGroup(*[Line(P3(X(k), RAIL - 0.13), P3(X(k), bottom), color=GRID, stroke_width=2.5) for k in (0, 2)])
        target = Line(P3(X(1), RAIL + 1.45), P3(X(1), bottom), color=GOAL, stroke_width=3)
        target_lbl = label("target", GOAL).next_to(target, UP, buff=0.1)
        places = VGroup(*[number(k, 0, size=TICK, color=MUTED).move_to(P3(X(k), bottom - 0.28)) for k in (0, 1, 2)])
        places_lbl = label("cart position").move_to(P3(X(1), bottom - 0.68))

        seconds = VGroup(Line(P3(left, TOP), P3(left, bottom), color=AXIS, stroke_width=2.5))
        for k in range(5):
            seconds.add(Line(P3(left, Y(k)), P3(right, Y(k)), color=GRID, stroke_width=2))
            seconds.add(maths(rf"{k}\,\mathrm{{s}}", size=TICK, color=MUTED).next_to(P3(left, Y(k)), LEFT, buff=0.15))

        cart = VGroup(RoundedRectangle(width=BODY_W, height=BODY_H, corner_radius=0.1, stroke_width=0, fill_color=TRUE,
                                       fill_opacity=1).move_to(P3(0, BODY_Y)),
                      *[Circle(radius=0.1, stroke_color=BG, stroke_width=2, fill_color=INK, fill_opacity=1)
                        .move_to(P3(dx, RAIL + 0.1)) for dx in (-0.27, 0.27)])
        cart_x = [0.0]                                          # where the cart is drawn, in frame units

        def move_cart(x):
            cart.shift((X(x) - cart_x[0]) * RIGHT)
            cart_x[0] = X(x)

        cart_x[0] = 0.0
        move_cart(0.0)

        ghost = VMobject(stroke_color=TRUE, stroke_width=4, stroke_opacity=0.45)       # the first run, kept to compare
        trace = VMobject(stroke_color=TRUE, stroke_width=5)
        drop = VMobject(stroke_color=TRUE, stroke_width=2, stroke_opacity=0.6)        # from the cart down to the pen
        pen = Dot(radius=0.09, color=TRUE)
        span = VGroup(*[VMobject(stroke_color=ERROR, stroke_width=5) for _ in range(3)])
        force, brake = Push(MODEL), Push(RIVAL, width=5, tip=0.22)

        # ------------------------------------------------ the rule and its terms, on the right
        LX, RX = 2.78, 6.08                                     # names start here, numbers end here

        class Row(VGroup):
            def __init__(self, tex, y, color, places=2, glyph=None, unit=None):
                self.name = maths(tex, size=EQ + 3, color=MUTED).move_to(P3(LX, y), aligned_edge=LEFT)
                self.value = number(0, places, sign=True, size=READOUT + 4, color=color)
                self.anchor = P3(RX, y)
                self.fixed = VGroup(self.name)
                if glyph is not None:
                    self.fixed.add(glyph.move_to(P3(LX - 0.5, y)))
                self.live = VGroup(self.value)                      # what is hidden while the controller is off
                if unit:
                    self.live.add(maths(unit, size=EQ + 3, color=MUTED).next_to(self.anchor, RIGHT, buff=0.14))
                super().__init__(self.fixed, self.live)
                self.put(0.0)

            def put(self, v):
                self.value.set_value(float(v))
                self.value.move_to(self.anchor, aligned_edge=RIGHT)

        span_glyph = VGroup(Line(0.22 * LEFT, 0.22 * RIGHT), Line(0.22 * LEFT + 0.09 * UP, 0.22 * LEFT + 0.09 * DOWN),
                            Line(0.22 * RIGHT + 0.09 * UP, 0.22 * RIGHT + 0.09 * DOWN)).set_stroke(ERROR, width=4)
        row_e = Row(r"\text{error }\,e", 1.5, ERROR, glyph=span_glyph)
        row_pull = Row(r"20 \times e", 0.84, INK)
        row_v = Row(r"\text{velocity }\,v", 0.18, INK)
        row_brake = Row(r"9 \times v", -0.48, RIVAL, glyph=Push(RIVAL, width=5, tip=0.18).put(P3(0, 0), 0.44))
        row_u = Row(r"\text{force }\,u", -1.2, MODEL, places=1, glyph=Push(MODEL, width=6, tip=0.2).put(P3(0, 0), 0.44),
                    unit=r"\mathrm{N}")

        formula = maths(r"u = k_p\,e - k_d\,v", size=EQ_DISPLAY).move_to(P3(LX - 0.72, 3.02), aligned_edge=LEFT)
        rule = [formula[0][0], formula[0][1:5], formula[0][5:9]]          # u, the pull = kp e, the brake - kd v
        rule[0].set_color(MODEL)
        rule[2].set_color(RIVAL)
        gain_p = maths(r"k_p = 20", size=CAPTION, color=MUTED).move_to(P3(LX - 0.72, 2.32), aligned_edge=LEFT)
        gain_d = maths(r"k_d = 9", size=CAPTION, color=MUTED).next_to(gain_p, RIGHT, buff=0.6, aligned_edge=DOWN)

        def key(y, tex, opacity, width):
            return VGroup(Line(P3(LX - 0.72, y), P3(LX - 0.1, y), color=TRUE, stroke_width=width, stroke_opacity=opacity),
                          maths(tex, size=CAPTION, color=MUTED).move_to(P3(LX + 0.1, y), aligned_edge=LEFT))
        keys = VGroup(key(-2.25, r"u = k_p\,e", 0.45, 4), key(-2.85, r"u = k_p\,e - k_d\,v", 1.0, 5))

        assert_in_frame(rail, target_lbl, places_lbl, seconds, formula, gain_d, row_e, row_u, keys)

        # ------------------------------------------------ everything that follows the simulated time is set here
        show = {"brake": False}

        def at(name, s):
            run = runs[name]
            x, v, u = (float(np.interp(s, run[0], run[k])) for k in (1, 2, 3))
            e = 1 - x
            move_cart(x)
            n = int(np.floor(s / dt + 1e-9))
            pts = [P3(X(run[1, i]), Y(run[0, i])) for i in range(n + 1)] + [P3(X(x), Y(s))]
            trace.set_points_as_corners(pts)
            drop.set_points_as_corners([P3(X(x), RAIL), P3(X(x), Y(s))])
            pen.move_to(P3(X(x), Y(s)))
            a, b = P3(X(x), SPAN_Y), P3(X(1), SPAN_Y)
            span[0].set_points_as_corners([a, b])
            span[1].set_points_as_corners([a + 0.12 * UP, a + 0.12 * DOWN])
            span[2].set_points_as_corners([b + 0.12 * UP, b + 0.12 * DOWN])
            side = 1.0 if u >= 0 else -1.0
            force.put(P3(X(x) + side * (BODY_W / 2 + 0.06), BODY_Y), u * NEWTON)
            brake.put(P3(X(x), BRAKE_Y), -kd * v * NEWTON if show["brake"] else 0.0)
            row_e.put(e)
            row_pull.put(kp * e)
            row_v.put(v)
            row_brake.put(kd * v)
            row_u.put(u)

        def run_sim(name, total, clock):
            # the rail is the first mobject in the scene, so Manim redraws everything on every frame
            self.play(UpdateFromAlphaFunc(rail, lambda m, a: at(name, clock(a))), run_time=total, rate_func=linear)

        # ------------------------------------------------ beat 1: the cart, the target, the error
        at("p", 0.0)
        self.play(FadeIn(rail), FadeIn(rail_ticks), FadeIn(cart), run_time=0.7)
        self.play(Create(guides), FadeIn(places), FadeIn(places_lbl), run_time=0.7)
        self.play(Create(target), FadeIn(target_lbl), run_time=0.8)
        self.play(Create(span[0]), FadeIn(span[1]), FadeIn(span[2]), run_time=0.7)
        self.play(FadeIn(row_e), run_time=0.5)
        self.wait(0.6)

        # ------------------------------------------------ beat 2: push in proportion to the error
        self.play(Write(rule[0]), Write(rule[1]), run_time=0.9)
        self.play(FadeIn(gain_p), FadeIn(row_pull), run_time=0.5)
        self.add(force)
        start = P3(X(0) + BODY_W / 2 + 0.06, BODY_Y)
        self.play(UpdateFromAlphaFunc(force, lambda m, a: m.put(start, a * kp * NEWTON)), FadeIn(row_u), run_time=0.8)
        self.wait(0.7)
        self.play(Create(seconds[0]), FadeIn(VGroup(*seconds[1:])), FadeIn(row_v), run_time=0.8)
        self.add(ghost, trace, drop, pen)
        self.bring_to_front(span, cart, force)
        self.play(FadeIn(pen), run_time=0.3)

        # ------------------------------------------------ beat 3: it sails through the target, for ever
        total, clock = pace(0.25, [(1.0, 0.25), (0.4, 0.1), (0.8, 0.1), (0.8, 0.75)], END)
        run_sim("p", total, clock)
        self.wait(0.6)

        # ------------------------------------------------ beat 4: back to the start; add a brake
        live = VGroup(row_e.live, row_pull.live, row_v.live, row_u.live)
        self.play(FadeOut(force), FadeOut(span), FadeOut(drop), FadeOut(pen), FadeOut(live), run_time=0.4)
        ghost.set_points(trace.points)
        ghost.set_stroke(TRUE, width=5, opacity=1.0)
        trace.set_points_as_corners([P3(X(0), Y(0)), P3(X(0), Y(0))])
        x_end = float(runs["p"][1, -1])
        self.play(UpdateFromAlphaFunc(rail, lambda m, a: move_cart(x_end * (1 - a))),
                  ghost.animate.set_stroke(width=4, opacity=0.45), run_time=1.1, rate_func=smooth)
        at("pd", 0.0)
        self.play(FadeIn(span), FadeIn(force), FadeIn(live), FadeIn(drop), FadeIn(pen), run_time=0.5)
        self.play(Write(rule[2]), run_time=0.9)
        self.play(FadeIn(gain_d), FadeIn(row_brake), run_time=0.5)
        show["brake"] = True
        self.add(brake)
        self.wait(0.7)

        # ------------------------------------------------ beat 5: the brake grows with the speed
        total, clock = pace(0.22, [(2.6, 0.22), (0.8, 0.8), (0.9, 0.8), (0.5, 1.3)], END)
        run_sim("pd", total, clock)

        # ------------------------------------------------ beat 6: the two traces
        self.play(FadeOut(drop), FadeOut(pen), run_time=0.4)
        self.play(FadeIn(keys), run_time=0.6)
        self.wait(2.4)
