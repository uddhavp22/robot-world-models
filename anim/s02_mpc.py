"""Lecture 02: plan two seconds ahead, execute 0.2 seconds, plan again.

Everything drawn is the run from the notebook (make_data.py s02): the blue
trace is the real pendulum, the amber curves are the futures the planner
imagined at each replan, and the thick amber curve is the plan it chose.

Beats
  1. the pendulum hangs; the plot is empty
  2. first replan, slowly: 40 guesses from CEM round 1, they narrow to round 4,
     one plan is chosen (an amber ghost arm plays it on the pendulum), and the
     real arm executes only its first 0.2 s
  3. two more replans, faster
  4. the whole run: a new fan every 0.2 s, the real trace dips to 157, 133,
     105 and 71 degrees and then reaches the top
"""
import numpy as np
from manim import (
    DOWN, LEFT, ORIGIN, RIGHT, UP, Circle, Create, Dot, FadeIn, FadeOut, LaggedStart, Line, Scene, Transform,
    UpdateFromAlphaFunc, ValueTracker, VGroup, VMobject, always_redraw, linear,
)

from common import (
    AXIS, CAPTION, GOAL, GRID, INK, MODEL, MUTED, TICK, TRUE, assert_in_frame, label, load, maths, number,
    polyline,
)


def fold(theta):
    """An angle (0 is up) -> degrees from upright, 0 to 180."""
    return np.degrees(np.arccos(np.cos(theta)))


class MPC(Scene):
    def construct(self):
        d = load("s02")
        dt, hold = float(d["dt"]), int(d["hold"])
        angle = d["angle"]                                    # (181,) the real arm, one value per tick
        times = np.arange(len(angle)) * dt
        step = hold * dt                                      # 0.2 s between replans
        t = ValueTracker(0.0)

        def angle_at(s):
            return float(np.interp(s, times, angle))

        # ------------------------------------------------ the pendulum, on the left
        pivot, L = np.array([-4.35, -0.1, 0.0]), 2.0

        def tip(theta):
            return pivot + L * np.array([np.sin(theta), np.cos(theta), 0.0])

        reach = Circle(radius=L, color=GRID, stroke_width=2).move_to(pivot)
        goal_ring = Circle(radius=0.27, color=GOAL, stroke_width=4).move_to(tip(0.0))
        goal_lbl = label("goal", GOAL).next_to(goal_ring, UP, buff=0.18)
        arm = always_redraw(lambda: Line(pivot, tip(angle_at(t.get_value())), color=INK, stroke_width=9))
        bob = always_redraw(lambda: Dot(tip(angle_at(t.get_value())), radius=0.2, color=TRUE))
        hinge = Dot(pivot, radius=0.07, color=MUTED)
        ghost_arm = Line(pivot, tip(angle[0]), color=MODEL, stroke_width=6)
        ghost_bob = Dot(tip(angle[0]), radius=0.15, color=MODEL)
        ghost = VGroup(ghost_arm, ghost_bob)

        # ------------------------------------------------ the plot, on the right
        # The window is animated: a close-up of the first three seconds while the
        # planner is shown slowly, then it widens to the whole nine-second run.
        origin, W, Hh = np.array([0.2, -2.2, 0.0]), 6.3, 4.2
        zoom, shown = ValueTracker(0.0), ValueTracker(0.0)    # zoom: 0 close-up, 1 whole run. shown: axis opacity

        def window():
            z = zoom.get_value()
            return 3 + 6 * z, 120 * (1 - z)                   # latest second shown, lowest angle shown

        def P(s, y):
            xmax, ymin = window()
            return origin + np.array([s / xmax * W, (max(y, ymin) - ymin) / (180 - ymin) * Hh, 0.0])

        x_axis = Line(origin, origin + W * RIGHT, color=AXIS, stroke_width=2.5)
        y_axis = Line(origin, origin + Hh * UP, color=AXIS, stroke_width=2.5)
        x_name = label("seconds").next_to(origin + W / 2 * RIGHT, DOWN, buff=0.75)
        y_name = label("degrees from upright").rotate(np.pi / 2).next_to(origin + Hh / 2 * UP, LEFT, buff=1.0)

        def tick(value, along_x, close, wide):
            """A tick and its number. It shows in the close-up, the wide view, or both, and slides as the window moves."""
            side = DOWN if along_x else LEFT
            m = VGroup(Line(ORIGIN, 0.1 * side, color=AXIS, stroke_width=2.5), number(value, 0, size=TICK, color=MUTED))

            def place(m):
                xmax, ymin = window()
                z = zoom.get_value()
                inside = value <= xmax + 1e-6 if along_x else value >= ymin - 1e-6
                at = P(value, ymin) if along_x else P(0, value)
                m[0].put_start_and_end_on(at, at + 0.1 * side)
                m[1].next_to(at, side, buff=0.2)
                m.set_opacity(shown.get_value() * inside * (close * (1 - z) + wide * z))
            m.add_updater(place)
            return m

        ticks = [tick(v, True, v <= 3, v % 3 == 0) for v in range(10)]
        ticks += [tick(v, False, v >= 120, v in (0, 90, 180)) for v in (0, 90, 120, 150, 180)]
        upright = Line(origin, origin + W * RIGHT, color=GOAL, stroke_width=3)
        upright_lbl = label("upright", GOAL).next_to(origin + W * RIGHT, UP, buff=0.14, aligned_edge=RIGHT)
        for m in (upright, upright_lbl):                      # only once the window reaches 0 degrees
            m.add_updater(lambda mob: mob.set_opacity(float(np.clip((zoom.get_value() - 0.8) / 0.2, 0, 1))))

        def point(s):
            return P(s, fold(angle_at(s)))

        def curve(s0, future, color, width, opacity):
            """One imagined future: it starts at time s0 on the real trace and runs 2 s ahead."""
            ts = s0 + dt * np.arange(len(future) + 1)
            ys = np.concatenate([[fold(angle_at(s0))], fold(future)])
            keep = ts <= window()[0] + 1e-9
            pts = np.stack([P(a, b) for a, b in zip(ts[keep], ys[keep])])
            return polyline(pts, color, width, opacity)

        def fan(k, which, opacity=0.4):
            return VGroup(*[curve(k * step, f, MODEL, 2, opacity) for f in d[which][k]])

        def chosen(k, width=6):
            return curve(k * step, d["chosen"][k], MODEL, width, 1.0)

        def trace():
            s = t.get_value()
            n = int(np.floor(s / dt + 1e-9))
            if s < 1e-6:
                return VMobject()
            ts = np.append(times[: n + 1], s)
            return polyline(np.stack([P(a, fold(angle_at(a))) for a in ts]), TRUE, 5)

        real = always_redraw(trace)
        now = always_redraw(lambda: Dot(point(t.get_value()), radius=0.09, color=TRUE))

        def sweep(k):
            """The ghost arm plays plan k on the pendulum."""
            plan = np.concatenate([[angle_at(k * step)], d["chosen"][k]])

            def update(m, a):
                th = float(np.interp(a * (len(plan) - 1), np.arange(len(plan)), plan))
                ghost_arm.put_start_and_end_on(pivot, tip(th))
                ghost_bob.move_to(tip(th))
            return UpdateFromAlphaFunc(ghost, update)

        # labels live above the plot, where no curve goes
        x0 = origin[0]
        imagined_lbl = label("imagined, 2 s ahead", MODEL, CAPTION).move_to(np.array([x0 + 0.1, 3.05, 0]), aligned_edge=LEFT)
        round1 = label("CEM round 1", size=CAPTION).next_to(imagined_lbl, RIGHT, buff=0.5)
        round4 = label("CEM round 4", size=CAPTION).move_to(round1, aligned_edge=LEFT)
        execute_lbl = label("execute 0.2 s", TRUE, CAPTION).move_to(np.array([x0 + 0.1, 2.5, 0]), aligned_edge=LEFT)
        clock = VGroup(maths("t =", size=CAPTION, color=MUTED), number(0, 1, size=CAPTION, color=INK),
                       maths(r"\mathrm{s}", size=CAPTION, color=MUTED)).arrange(RIGHT, buff=0.14)
        clock.move_to(np.array([origin[0] + W, 3.05, 0]), aligned_edge=RIGHT)
        clock_anchor = clock[0].get_right()

        def run_clock(m):
            m[1].set_value(t.get_value())
            m[1].next_to(clock_anchor, RIGHT, buff=0.14)
            m[2].next_to(m[1], RIGHT, buff=0.1, aligned_edge=DOWN)
        clock.add_updater(run_clock)

        assert_in_frame(reach, goal_lbl, x_name, y_name, imagined_lbl, round1, clock, execute_lbl)

        # ------------------------------------------------ beat 1: the set-up
        self.play(FadeIn(VGroup(reach, hinge)), FadeIn(arm), FadeIn(bob), run_time=0.8)
        self.play(Create(goal_ring), FadeIn(goal_lbl), run_time=0.7)
        self.add(*ticks, upright, upright_lbl)
        self.play(Create(x_axis), Create(y_axis), FadeIn(x_name), FadeIn(y_name), shown.animate.set_value(1), run_time=1.0)
        self.play(FadeIn(now), FadeIn(clock), run_time=0.6)
        self.add(real)
        self.wait(0.6)

        # ------------------------------------------------ beat 2: the first replan, slowly
        guesses = fan(0, "first")
        self.play(LaggedStart(*[Create(c) for c in guesses], lag_ratio=0.03), FadeIn(imagined_lbl), run_time=1.8)
        self.play(FadeIn(round1), run_time=0.4)
        self.wait(0.9)
        self.play(FadeOut(round1), run_time=0.3)
        self.play(Transform(guesses, fan(0, "last")), FadeIn(round4), run_time=1.4)
        self.wait(0.7)
        plan = chosen(0)
        self.add(ghost)
        self.play(Create(plan), sweep(0), guesses.animate.set_stroke(opacity=0.13), run_time=2.0, rate_func=linear)
        self.wait(0.5)
        self.play(FadeOut(ghost), FadeOut(round4), run_time=0.4)
        self.play(t.animate.set_value(step), FadeIn(execute_lbl), run_time=1.0)
        self.wait(0.7)
        self.play(FadeOut(guesses), FadeOut(plan), run_time=0.5)

        # ------------------------------------------------ beat 3: two more, faster
        for k in (1, 2):
            guesses, plan = fan(k, "last"), chosen(k)
            ghost_arm.put_start_and_end_on(pivot, tip(angle_at(k * step)))
            ghost_bob.move_to(tip(angle_at(k * step)))
            self.play(LaggedStart(*[Create(c) for c in guesses], lag_ratio=0.02), run_time=0.9)
            self.add(ghost)
            self.play(Create(plan), sweep(k), guesses.animate.set_stroke(opacity=0.13), run_time=1.3, rate_func=linear)
            self.play(FadeOut(ghost), run_time=0.3)
            self.play(t.animate.set_value((k + 1) * step), run_time=0.7)
            self.play(FadeOut(guesses), FadeOut(plan), run_time=0.4)
        self.play(FadeOut(imagined_lbl), FadeOut(execute_lbl), run_time=0.4)

        # ------------------------------------------------ beat 4: the whole run
        self.play(zoom.animate.set_value(1.0), run_time=1.8)   # widen the window to the whole run
        self.wait(0.3)

        def live():
            k = min(int(np.floor(t.get_value() / step + 1e-6)), len(d["chosen"]) - 1)
            return VGroup(fan(k, "last", 0.22), chosen(k, 4))

        thinking = always_redraw(live)
        self.add(thinking)
        self.bring_to_front(real, now)

        deg = fold(angle)
        dips = [i for i in range(1, len(deg) - 1) if deg[i] < deg[i - 1] and deg[i] <= deg[i + 1] and deg[i] > 20]
        speed, start = 0.72, t.get_value()                        # 0.72 simulated seconds per second of video
        for i in dips:                                            # each dip gets its number once the trace has passed it
            m = maths(rf"{round(float(deg[i]))}^\circ", size=TICK, color=INK).next_to(P(times[i], deg[i]), DOWN, buff=0.16)
            m.add_updater(lambda mob, when=times[i]: mob.set_opacity(float(np.clip((t.get_value() - when) / 0.25, 0, 1))))
            self.add(m)
        self.play(t.animate.set_value(9.0), run_time=(9.0 - start) / speed, rate_func=linear)
        thinking.clear_updaters()
        self.play(FadeOut(thinking), run_time=0.6)
        self.wait(2.4)
