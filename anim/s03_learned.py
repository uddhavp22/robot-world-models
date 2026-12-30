"""Lecture 03: the network is wrong at the top, where it has no recordings, and the failed attempt is the recording it lacked.

Thesis: a network fitted on 640 transitions recorded near hanging predicts
the swing well enough for the planner to bring the arm up, but near the top,
where it has no recordings, its predictions are tens of degrees off, so the
arm is not caught (65.1 degrees from upright); adding the 180 transitions of
that failed attempt and refitting puts recordings exactly there, and the next
attempt ends 0.7 degrees away.

Everything drawn is notebook 03 rerun cell by cell (make_data.py s03): the
lazy experimenter's 640 recorded states, the real path of the swing-up planned
inside the lazy model, and the same after the refit on 820 transitions. The
amber pendulum and the amber ring are the model's prediction for this moment,
made 0.6 seconds (12 ticks) earlier from the real state at that time and with
the torques that were then really applied. The number beside them is the angle
between the amber arm and the real one.

The plot is the notebook's: angle across (180 = hanging, 0 and 360 = up),
speed up. It runs 20 degrees past each end, so a state near the top shows at
both edges.

Beats
  1. the pendulum hangs; one recorded run leaves 16 dots, then all 640
  2. the prediction (amber) is added to the arm and to its state
  3. the attempt planned inside that network: for five seconds the amber arm
     stays on the real one; near the top it comes off by up to 74 degrees and
     the arm goes over and round. 65.1 degrees.
  4. the 180 states of that attempt become recordings (820) and the network
     is refitted: for the same moment the amber arm now lies on the real one
  5. the next attempt: the amber arm stays on the real one all the way, and
     the arm stays up. 0.7 degrees.

Helper defined here and not in common: pace (video time -> simulated time).
"""
import numpy as np
from manim import (
    DOWN, LEFT, RIGHT, UP, Circle, Create, Dot, FadeIn, FadeOut, LaggedStart, Line, Scene,
    UpdateFromAlphaFunc, VGroup, VMobject, linear, smooth,
)

from common import (
    AXIS, ERROR, GOAL, GRID, INK, LABEL, MODEL, MUTED, READOUT, TICK, TRUE, assert_in_frame, label, load, maths,
    number,
)


def P3(x, y):
    return np.array([x, y, 0.0])


def pace(start_speed, legs, end):
    """Video time -> simulated time. `legs` is a list of (seconds of video, speed at the end of them); the speed
    changes linearly inside a leg and the last speed is kept until the simulated time reaches `end`.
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


class Learned(Scene):
    def construct(self):
        d = load("s03")
        dt, K = float(d["dt"]), int(d["ahead"])
        lazy, bad, fixed = d["lazy_states"], d["bad"], d["fixed"]          # (640, 2), (181, 2), (181, 2): angle, speed
        n_lazy, n_refit = int(d["n_lazy"]), int(d["n_refit"])
        per_run = len(lazy) // int(d["runs"])                              # 16 states in one recorded run
        END = (len(bad) - 1) * dt

        # ------------------------------------------------ the pendulum, on the left
        pivot, L = P3(-5.0, 1.45), 1.2

        def tip(theta):
            return pivot + L * np.array([np.sin(theta), np.cos(theta), 0.0])

        reach = Circle(radius=L, color=GRID, stroke_width=2).move_to(pivot)
        ring = Circle(radius=0.2, color=GOAL, stroke_width=4).move_to(tip(0.0))
        ring_lbl = label("upright", GOAL).next_to(ring, UP, buff=0.2)
        ghost_arm = Line(pivot, tip(np.pi), color=MODEL, stroke_width=4)
        ghost_bob = Circle(radius=0.27, color=MODEL, stroke_width=4).move_to(tip(np.pi))
        arm = Line(pivot, tip(np.pi), color=INK, stroke_width=8)
        bob = Dot(tip(np.pi), radius=0.16, color=TRUE)
        hinge = Dot(pivot, radius=0.06, color=MUTED)

        def set_arm(theta):
            arm.put_start_and_end_on(pivot, tip(theta))
            bob.move_to(tip(theta))

        def set_ghost(theta):
            ghost_arm.put_start_and_end_on(pivot, tip(theta))
            ghost_bob.move_to(tip(theta))

        # ------------------------------------------------ the plot of states, on the right
        XL, DEG, Y0, SPD, PAST = -2.45, 0.022, -0.05, 0.3375, 20.0          # frame units per degree and per rad/s

        def X(a):
            return XL + (np.asarray(a, dtype=float) + PAST) * DEG

        def Y(w):
            return Y0 + np.asarray(w, dtype=float) * SPD

        def copies(theta):
            """Where one angle is drawn: once, or twice if it is within 20 degrees of the top."""
            a = float(np.degrees(theta) % 360.0)
            return [a] + ([a + 360] if a < PAST else []) + ([a - 360] if a > 360 - PAST else [])

        x_axis = Line(P3(X(-PAST), Y(-8)), P3(X(360 + PAST), Y(-8)), color=AXIS, stroke_width=2.5)
        y_axis = Line(P3(X(-PAST), Y(-8)), P3(X(-PAST), Y(8)), color=AXIS, stroke_width=2.5)
        furniture = VGroup()
        for a in (0, 90, 180, 270, 360):
            furniture.add(Line(P3(X(a), Y(-8)), P3(X(a), Y(-8) - 0.1), color=AXIS, stroke_width=2.5))
            furniture.add(maths(rf"{a}^\circ", size=TICK, color=MUTED).next_to(P3(X(a), Y(-8)), DOWN, buff=0.18))
        for w in (-8, -4, 0, 4, 8):
            furniture.add(Line(P3(X(-PAST), Y(w)), P3(X(-PAST) - 0.1, Y(w)), color=AXIS, stroke_width=2.5))
            furniture.add(number(w, 0, size=TICK, color=MUTED).next_to(P3(X(-PAST), Y(w)), LEFT, buff=0.18))
        speed_lbl = label("speed").rotate(np.pi / 2).move_to(P3(X(-PAST) - 0.78, Y(0)))
        tops = VGroup(*[Line(P3(X(a), Y(-8)), P3(X(a), Y(8)), color=GOAL, stroke_width=2.5, stroke_opacity=0.7) for a in (0, 360)])
        words = VGroup(label("up", GOAL, TICK).move_to(P3(X(0), Y(-8) - 0.62)), label("up", GOAL, TICK).move_to(P3(X(360), Y(-8) - 0.62)),
                       label("hanging", size=TICK).move_to(P3(X(180), Y(-8) - 0.62)))

        def state_dots(states):
            return VGroup(*[Dot(P3(X(a), Y(s[1])), radius=0.036, color=TRUE, fill_opacity=0.75)
                            for s in states for a in copies(s[0])])

        first_run, other_runs = state_dots(lazy[:per_run]), state_dots(lazy[per_run:])
        failed_dots = state_dots(bad[:-1])

        # the state now (blue, as the bob), the state the model predicted for now (amber ring), and the path so far.
        # Each has a second copy for when the state is near the top and shows at both edges of the plot.
        here = [Dot(radius=0.09, color=TRUE, stroke_color=INK, stroke_width=2.5) for _ in range(2)]
        guess = [Circle(radius=0.16, color=MODEL, stroke_width=4) for _ in range(2)]
        trail = VMobject(stroke_color=INK, stroke_width=3.5)
        shown = {"on": False}                                              # are the second copies allowed to show

        def place(pair, theta, w, ring):
            at = copies(theta)
            pair[0].move_to(P3(X(at[0]), Y(w)))
            pair[1].move_to(P3(X(at[-1]), Y(w)))
            second = 1.0 if (shown["on"] and len(at) > 1) else 0.0
            pair[1].set_stroke(opacity=second)
            if not ring:
                pair[1].set_fill(opacity=second)

        def put_state(theta, w):
            set_arm(theta)
            place(here, theta, w, ring=False)

        def put_guess(theta, w):
            set_ghost(theta)
            place(guess, theta, w, ring=True)

        def pieces(path, k=5):
            """The path as runs of points inside the plot, one set for each time it passes through."""
            ticks = np.arange(len(path))
            tt = np.linspace(0, len(path) - 1, (len(path) - 1) * k + 1)
            a, w = np.degrees(np.interp(tt, ticks, path[:, 0])), np.interp(tt, ticks, path[:, 1])
            out = []
            for j in range(int(np.floor(a.min() / 360)) - 1, int(np.floor(a.max() / 360)) + 2):
                x = a - 360 * j
                idx = np.flatnonzero((x >= -PAST) & (x <= 360 + PAST))
                if len(idx):
                    for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
                        out.append((tt[run], np.stack([X(x[run]), Y(w[run]), np.zeros(len(run))], 1)))
            return out

        # ------------------------------------------------ labels: a legend above the plot, readouts under the pendulum
        TOP = 3.24
        rec = VGroup(Dot(radius=0.07, color=TRUE), label("recorded"), number(0, 0, size=LABEL, color=INK))
        rec.arrange(RIGHT, buff=0.16).move_to(P3(X(-PAST), TOP), aligned_edge=LEFT)
        count_at = rec[1].get_right() + 0.16 * RIGHT

        def put_count(n):
            rec[2].set_value(n)
            rec[2].move_to(count_at, aligned_edge=LEFT)

        put_count(n_refit)
        real_key = VGroup(Dot(radius=0.09, color=TRUE, stroke_color=INK, stroke_width=2.5), label("real", INK)).arrange(RIGHT, buff=0.16)
        real_key.move_to(P3(X(-PAST) + 2.9, TOP), aligned_edge=LEFT)
        guess_key = VGroup(Circle(radius=0.13, color=MODEL, stroke_width=4), label("predicted 0.6 s earlier", MODEL)).arrange(RIGHT, buff=0.16)
        guess_key.move_to(P3(real_key.get_right()[0] + 0.55, TOP), aligned_edge=LEFT)
        refit_key = label(", refit", MODEL).next_to(guess_key, RIGHT, buff=0.04, aligned_edge=DOWN)

        PX = -6.6

        def readout(text, color, y):
            row = VGroup(label(text, color), number(180, 0, size=READOUT, color=INK, unit=r"^\circ"))
            row[0].move_to(P3(PX, y), aligned_edge=LEFT)
            anchor = row[0].get_right() + 0.22 * RIGHT

            def put(value):
                row[1].set_value(value)
                row[1].move_to(anchor, aligned_edge=LEFT)
            put(180)
            return row, put

        away, put_away_value = readout("from upright", MUTED, -0.5)
        off, put_off = readout("prediction off by", MODEL, -1.1)

        def put_away(theta):
            put_away_value(float(np.degrees(np.arccos(np.cos(theta)))))

        ends_lbl = label("average, last 2 s").move_to(P3(PX, -1.95), aligned_edge=LEFT)

        def result(n, value, color, y):
            row = VGroup(number(n, 0, size=LABEL, color=INK), label("recorded"), number(value, 1, size=READOUT, color=color, unit=r"^\circ"))
            row[0].move_to(P3(PX, y), aligned_edge=LEFT)
            row[1].next_to(row[0], RIGHT, buff=0.14).match_y(row[0])
            row[2].move_to(P3(-3.6, y), aligned_edge=RIGHT)
            return row

        before, after = result(n_lazy, float(d["end_bad"]), ERROR, -2.5), result(n_refit, float(d["end_fixed"]), GOAL, -3.05)

        assert_in_frame(ring_lbl, furniture, speed_lbl, words, rec, refit_key, away, off, ends_lbl, before, after, y_axis)
        assert off.get_right()[0] < X(-PAST) - 1.05, "the readout runs into the plot"
        put_count(0)
        put_off(0)

        # ------------------------------------------------ beat 1: what was recorded
        self.play(FadeIn(VGroup(reach, hinge)), FadeIn(arm), FadeIn(bob), run_time=0.7)      # reach is first: see run()
        self.play(Create(ring), FadeIn(ring_lbl), FadeIn(away), run_time=0.6)
        self.play(Create(x_axis), Create(y_axis), FadeIn(furniture), FadeIn(speed_lbl), run_time=0.8)
        self.play(FadeIn(tops), FadeIn(words), run_time=0.6)
        put_state(*lazy[0])
        for dot in first_run:
            dot.set_opacity(0)
        self.add(first_run)
        self.play(FadeIn(here[0]), FadeIn(rec), FadeIn(real_key), run_time=0.5)

        def record(m, a):
            i = min(int(a * per_run), per_run - 1)
            put_state(*lazy[i])
            put_away(lazy[i, 0])
            for k, dot in enumerate(first_run):
                dot.set_opacity(0.75 if k <= i else 0)
            put_count(i + 1)
        self.play(UpdateFromAlphaFunc(reach, record), run_time=2.0, rate_func=linear)

        last = lazy[per_run - 1]

        def rest(m, a):
            put_count(per_run + a * (n_lazy - per_run))
            theta = last[0] + smooth(a) * (np.pi - last[0])
            put_state(theta, (1 - smooth(a)) * last[1])
            put_away(theta)
        self.play(LaggedStart(*[FadeIn(dot) for dot in other_runs], lag_ratio=0.004), UpdateFromAlphaFunc(reach, rest), run_time=1.6)
        self.wait(0.4)

        # ------------------------------------------------ beat 2: the model's prediction, on the arm and on its state
        put_guess(np.pi, 0.0)
        self.remove(arm, bob, hinge, here[0])
        self.add(ghost_arm, ghost_bob, arm, bob, hinge, guess[0], here[0])           # the prediction sits under the real arm
        self.play(FadeIn(ghost_arm), FadeIn(ghost_bob), FadeIn(guess[0]), FadeIn(guess_key), FadeIn(off), run_time=0.7)
        self.wait(1.2)
        self.add(trail, guess[1], here[1], guess[0], here[0])
        shown["on"] = True

        # ------------------------------------------------ beats 3 and 5: an attempt, with the prediction beside it
        def run(path, pred, clock_total, clock, tail, *with_tail):
            """Play one attempt. The last `tail` seconds of video are a second play, which also runs `with_tail`."""
            runs_ = pieces(path)
            ticks = np.arange(len(path))

            def at(video):
                s = clock(video / clock_total) / dt                 # ticks
                theta, w = np.interp(s, ticks, path[:, 0]), np.interp(s, ticks, path[:, 1])
                g = np.interp(s, ticks, pred[:, 0])
                put_state(theta, w)
                put_guess(g, np.interp(s, ticks, pred[:, 1]))
                put_away(theta)
                put_off(float(np.degrees(abs(g - theta))))
                trail.clear_points()
                for times, pts in runs_:
                    n = int(np.searchsorted(times, s, side="right"))
                    if n >= 2:
                        trail.start_new_path(pts[0])
                        trail.add_points_as_corners(pts[1:n])
            body = clock_total - tail
            # reach is the first mobject in the scene, so Manim redraws everything on every frame
            self.play(UpdateFromAlphaFunc(reach, lambda m, a: at(a * body)), run_time=body, rate_func=linear)
            self.play(UpdateFromAlphaFunc(reach, lambda m, a: at(body + a * tail), rate_func=linear), *with_tail, run_time=tail)

        # full speed while the prediction holds, slow while it comes apart near the top, and easing to a stop
        run(bad, d["pred_bad"], *pace(1.6, [(3.0, 1.6), (0.6, 0.7), (2.8, 0.7), (0.6, 1.5), (0.5, 1.5), (0.7, 0.35)], END),
            0.9, FadeIn(ends_lbl), FadeIn(before))
        self.wait(0.9)

        # ------------------------------------------------ beat 4: the failed attempt becomes data; refit
        self.play(LaggedStart(*[FadeIn(dot) for dot in failed_dots], lag_ratio=0.01),
                  UpdateFromAlphaFunc(reach, lambda m, a: put_count(n_lazy + a * (n_refit - n_lazy))), run_time=1.4)
        self.wait(0.3)
        was, now, real_end = d["pred_bad"][-1], d["pred_bad_refit"][-1], bad[-1]

        def refit(m, a):
            g = was + smooth(a) * (now - was)
            put_guess(*g)
            put_off(float(np.degrees(abs(g[0] - real_end[0]))))
        self.play(UpdateFromAlphaFunc(reach, refit, rate_func=linear), FadeIn(refit_key), run_time=1.4)
        self.wait(0.9)
        self.play(FadeOut(trail), *[FadeOut(m) for m in (*here, *guess)], run_time=0.4)
        end = bad[-1, 0]
        hang = end + (np.pi - end) % (2 * np.pi)                    # the arm carries on round to hanging

        def reset(m, a):
            theta = end + smooth(a) * (hang - end)
            set_arm(theta)
            set_ghost(theta + (1 - smooth(a)) * (now[0] - end))
            put_away(theta)
        self.play(UpdateFromAlphaFunc(reach, reset, rate_func=linear), run_time=0.9)
        trail.clear_points()
        shown["on"] = False
        put_state(np.pi, 0.0)
        put_guess(np.pi, 0.0)
        self.add(trail, guess[1], here[1], guess[0], here[0])
        self.play(FadeIn(guess[0]), FadeIn(here[0]), run_time=0.4)
        shown["on"] = True

        run(fixed, d["pred_fixed"], *pace(1.6, [(3.0, 1.6), (0.6, 0.8), (1.3, 0.8), (0.5, 2.4)], END), 0.9, FadeIn(after))
        self.wait(2.4)
