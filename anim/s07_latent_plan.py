"""Lecture 07: score a plan by how far its imagined end is from the goal photo, in descriptions.

Thesis: the goal is a photo; the photo and the picture we see now are both turned
into descriptions, LeWM imagines where each guessed plan ends as a description,
the score is the squared distance from that to the goal's description, and CEM
moves towards the guesses with the lowest score.

Everything drawn is the fourth task of notebook 07 (make_data.py s07): the real
checkpoint, the notebook's 10 CEM rounds of 300 guesses, and the real table
playing the plan that came out. Blue is real (the table now and its
description), amber is LeWM's imagination and the plans it scores, green is the
goal photo.

Beats
  1. the table now, and the goal photo
  2. each becomes a description (the first 5 of its 64 numbers); the squared
     distance between the two is 109.0, marked "now" on the score axis
  3. the table dims: nothing real moves while the planner thinks. One guess,
     slowly: its gripper path, LeWM's imagined end, its score, a dot on the
     axis. A second guess, faster
  4. CEM round 1: all 300 guesses, the best 30, and their average
  5. rounds 2 to 10: guesses drawn around the average, scores sliding down
  6. the plan: imagined to end 27.1 from the goal
  7. the table lights up and really plays the plan: "now" slides from 109.0 to
     27.6 and lands beside what LeWM imagined
"""
import numpy as np
from manim import (
    DOWN, LEFT, RIGHT, UP, Arrow, Create, Dot, FadeIn, FadeOut, GrowArrow, LaggedStart, Line, Scene, Transform,
    UpdateFromAlphaFunc, VGroup, interpolate_color, linear, ManimColor,
)

from common import (
    AXIS, BG, GOAL, INK, LABEL, MODEL, MUTED, READOUT, TABLE, TICK, TRUE, NumberColumn, Table, assert_in_frame, label,
    load, maths, number, polyline,
)

DIM = interpolate_color(ManimColor(TABLE), ManimColor(BG), 0.62)      # the table while the planner is only imagining
SHOWN = 5                                                             # entries of each description on screen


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


class LatentPlan(Scene):
    def construct(self):
        d = load("s07")
        cost, paths, zg = d["cost"], d["paths"], d["zg"]
        order = np.argsort(cost, axis=1)                              # per round: guesses from best to worst
        rounds = len(cost)

        # ------------------------------------------------ the table now (left) and the goal photo (right)
        now = Table(d["start"], side=4.5).move_to(np.array([-4.35, 0.85, 0.0]))
        photo = Table(d["goal"], side=2.4).move_to(np.array([5.4, 1.7, 0.0]))
        now.blocks.set_z_index(2)                                     # above the cloud of guesses, below the plan
        now.gripper.set_z_index(4)
        now_lbl = label("now", TRUE).next_to(now.top, UP, buff=0.16, aligned_edge=LEFT)
        photo_lbl = label("goal photo", GOAL).next_to(photo.top, UP, buff=0.16)

        # ------------------------------------------------ the two descriptions, between them
        col = column(d["z0"][:SHOWN], TRUE).move_to(np.array([-0.1, 1.7, 0.0]))
        col_g = column(zg[:SHOWN], GOAL).move_to(np.array([2.5, 1.7, 0.0]))
        col.pin(), col_g.pin()
        hdr_now = maths(r"z_{\mathrm{now}}", color=TRUE).next_to(col, UP, buff=0.2)
        hdr_hat = maths(r"\hat z_H", color=MODEL).next_to(col, UP, buff=0.16)
        hdr_g = maths(r"z_g", color=GOAL).next_to(col_g, UP, buff=0.2).align_to(hdr_now, DOWN)
        dots_l = maths(r"\vdots", color=MUTED).next_to(col, DOWN, buff=0.12)
        dots_g = maths(r"\vdots", color=MUTED).next_to(col_g, DOWN, buff=0.12)
        many = label("64 numbers").move_to(np.array([1.2, dots_l.get_center()[1], 0.0]))
        minus = maths("-", color=MUTED).move_to(np.array([1.2, 1.7, 0.0]))
        end_lbl = label("predicted end", MODEL).next_to(dots_l, DOWN, buff=0.14)

        enc_l = Arrow(now.top.get_right() + 0.1 * RIGHT + 0.85 * UP, col.get_left() + 0.1 * LEFT, buff=0, color=MUTED,
                      stroke_width=4, tip_length=0.2)
        enc_g = Arrow(photo.top.get_left() + 0.1 * LEFT, col_g.get_right() + 0.1 * RIGHT, buff=0, color=MUTED,
                      stroke_width=4, tip_length=0.2)
        enc_l_lbl = label("enc").next_to(enc_l, UP, buff=0.12)
        enc_g_lbl = label("enc").next_to(enc_g, UP, buff=0.12)
        lewm_lbl = label("LeWM", MODEL).next_to(enc_l, UP, buff=0.12)

        # ------------------------------------------------ the score: one formula, one number, one axis
        f_open = maths(r"\lVert")
        f_now = maths(r"z_{\mathrm{now}}", color=TRUE)
        f_hat = maths(r"\hat z_H", color=MODEL)
        f_rest = maths(r"-\,z_g\,\rVert^2 =", substrings_to_isolate=["z_g"])
        f_rest.set_color_by_tex("z_g", GOAL)
        readout = number(0.0, 1, color=TRUE)
        slot = f_now.width
        row_y, x = -0.84, 1.2 - (f_open.width + slot + f_rest.width + 0.8 + 0.3) / 2
        f_open.move_to(np.array([x, row_y, 0]), aligned_edge=LEFT)
        f_now.next_to(f_open, RIGHT, buff=0.08)
        f_hat.move_to(f_now)
        f_rest.next_to(f_now, RIGHT, buff=0.12)
        read_at = f_rest.get_right() + 0.18 * RIGHT

        def show(value):
            readout.set_value(float(value))
            readout.move_to(read_at, aligned_edge=LEFT)

        show(((d["z0"] - zg) ** 2).sum())

        ax_y, x0, x1, top = -2.6, -6.0, 6.2, 200.0

        def X(c):
            return x0 + (x1 - x0) * float(c) / top

        axis = Line(np.array([x0, ax_y, 0]), np.array([x1, ax_y, 0]), color=AXIS, stroke_width=2.5)
        ticks = VGroup()
        for v in (0, 50, 100, 150, 200):
            at = np.array([X(v), ax_y, 0.0])
            ticks.add(Line(at, at + 0.1 * DOWN, color=AXIS, stroke_width=2.5),
                      number(v, 0, size=TICK, color=MUTED).next_to(at, DOWN, buff=0.2))
        ax_name = label("cost: distance to the goal latent").move_to(np.array([(x0 + x1) / 2, -3.36, 0.0]))

        def marker(value, word, color, side):
            """A stem on the score axis with a word and the number beside it."""
            stem = Line(np.array([0, ax_y, 0]), np.array([0, -1.56, 0]), color=color, stroke_width=3.5)
            m = VGroup(stem, label(word, color), number(value, 1, size=LABEL, color=color))

            def place(value):
                stem.move_to(np.array([X(value), stem.get_center()[1], 0.0]))
                m[2].set_value(float(value))
                at = np.array([X(value) + 0.14 * side, -1.72, 0.0])
                if side > 0:
                    m[1].move_to(at, aligned_edge=LEFT)
                    m[2].next_to(m[1], RIGHT, buff=0.14)
                else:
                    m[2].move_to(at, aligned_edge=RIGHT)
                    m[1].next_to(m[2], LEFT, buff=0.14)
                return m
            m.place = place
            return place(value)

        c_now = float(((d["z0"] - zg) ** 2).sum())
        mark_now = marker(c_now, "now", TRUE, +1)
        mark_plan = marker(float(d["c_plan"]), "predicted", MODEL, -1)

        # ------------------------------------------------ the guesses: paths on the table, dots on the axis
        jitter = np.random.default_rng(0).uniform(-2.48, -2.0, size=cost.shape[1])

        def fan(r):
            """The 300 guesses of round r as gripper paths, best first; the best 30 are drawn in white."""
            g = VGroup(*[now.path(paths[r, i], MODEL, 1.4, 0.16) for i in order[r]])
            g[:30].set_stroke(INK, width=2.0, opacity=0.7)
            return g.set_z_index(1)

        def cloud_dots(r):
            g = VGroup(*[Dot(np.array([X(cost[r, i]), jitter[k], 0.0]), radius=0.042, color=MODEL, fill_opacity=0.75)
                         for k, i in enumerate(order[r])])
            g[:30].set_color(INK)
            return g

        def average(r):
            """The plan after round r: the average of that round's best 30 (path, imagined end, score)."""
            if r == 0:
                return np.repeat(d["start"][None, :2], 26, 0), d["z0"], c_now
            if r == rounds:
                return d["real"][:, :2], d["z_plan"][-1], float(d["c_plan"])
            return paths[r, 0], d["z_end"][r, 0], cost[r, 0]          # every round re-tests its own starting average

        def plan_path(r, opacity=1.0):
            return now.path(average(r)[0], MODEL, 6, opacity).set_z_index(3)

        state = {"z": d["z0"][:SHOWN].copy(), "c": c_now}             # what the column and the readout show

        def roll(zs, cs, **kw):
            """Run the column and the readout along a list of descriptions and their scores."""
            zs, cs = np.asarray(zs)[:, :SHOWN], np.asarray(cs, dtype=float)
            grid = np.linspace(0, 1, len(cs))

            def z_at(a):
                return np.array([np.interp(a, grid, zs[:, j]) for j in range(SHOWN)])
            state["z"], state["c"] = zs[-1].copy(), cs[-1]
            return (UpdateFromAlphaFunc(col, lambda m, a: m.set_values(z_at(a)), **kw),
                    UpdateFromAlphaFunc(readout, lambda m, a: show(np.interp(a, grid, cs)), **kw))

        def roll_to(z, c, **kw):
            return roll([state["z"], np.asarray(z)[:SHOWN]], [state["c"], c], **kw)

        # the legend sits on the empty corner of the table, one line per kind of path
        def legend_row(k, text, color, width, opacity=1.0):
            y = 0.27 - 0.1 * k
            sample = Line(now.p([0.05, y]), now.p([0.15, y]), color=color, stroke_width=width, stroke_opacity=opacity)
            return VGroup(sample, label(text, color).next_to(sample, RIGHT, buff=0.16))

        leg_guess = legend_row(0, "300 samples", MODEL, 2.5, 0.8)
        leg_best = legend_row(1, "30 elites", INK, 2.5)
        leg_avg = legend_row(2, "their average", MODEL, 6)
        round_lbl = VGroup(label("CEM round"), number(1, 0, size=LABEL, color=MUTED)).arrange(RIGHT, buff=0.14)
        round_lbl.next_to(now.top, UP, buff=0.16, aligned_edge=RIGHT)
        round_at = round_lbl[0].get_right()

        def set_round(r):
            round_lbl[1].set_value(r)
            round_lbl[1].next_to(round_at, RIGHT, buff=0.14)

        assert_in_frame(now, now_lbl, photo, photo_lbl, hdr_now, hdr_hat, hdr_g, ax_name, axis, mark_plan, round_lbl,
                        leg_avg)

        # ------------------------------------------------ beat 1: now, and the photo of what we want
        self.play(FadeIn(now), FadeIn(now_lbl), run_time=0.7)
        self.play(FadeIn(photo), FadeIn(photo_lbl), run_time=0.7)
        self.wait(0.6)

        # ------------------------------------------------ beat 2: both become descriptions; how far apart are they?
        self.play(GrowArrow(enc_l), FadeIn(enc_l_lbl), run_time=0.5)
        self.play(FadeIn(col), FadeIn(hdr_now), FadeIn(dots_l), run_time=0.6)
        self.play(GrowArrow(enc_g), FadeIn(enc_g_lbl), run_time=0.5)
        self.play(FadeIn(col_g), FadeIn(hdr_g), FadeIn(dots_g), FadeIn(many), run_time=0.6)
        self.wait(0.9)
        self.play(FadeIn(minus), FadeIn(VGroup(f_open, f_now, f_rest)), FadeIn(readout), run_time=0.7)
        self.wait(0.4)
        self.play(Create(axis), FadeIn(ticks), FadeIn(ax_name), run_time=0.7)
        self.play(Create(mark_now[0]), FadeIn(mark_now[1:]), run_time=0.6)
        self.wait(0.7)

        # ------------------------------------------------ beat 3: one guess, slowly; then another
        self.play(now.top.animate.set_fill(DIM), FadeOut(many), FadeOut(enc_l_lbl), FadeOut(hdr_now), FadeOut(f_now),
                  run_time=0.6)
        self.play(FadeIn(lewm_lbl), enc_l.animate.set_color(MODEL), FadeIn(hdr_hat), FadeIn(f_hat), FadeIn(end_lbl),
                  col.entries.animate.set_color(MODEL), readout.animate.set_color(MODEL), run_time=0.7)
        self.wait(0.3)

        dots = cloud_dots(0).set_color(MODEL)
        seen = []
        for idx, T in ((6, 2.3), (286, 1.5)):                        # the worst guess of round 1, then one of the best
            k = int(np.where(order[0] == idx)[0][0])
            zs = d["z_round1"][idx]
            guess = now.path(paths[0, idx], MODEL, 5).set_z_index(3)
            if seen:
                self.play(*roll_to(d["z0"], c_now), run_time=0.4)
            self.play(Create(guess), *roll(zs, ((zs - zg) ** 2).sum(-1)), run_time=T, rate_func=linear)
            self.wait(0.3)
            drop = dots[k]
            home = drop.get_center().copy()
            drop.move_to(readout.get_center())
            self.play(FadeIn(drop), run_time=0.25)
            self.play(drop.animate.move_to(home), guess.animate.set_stroke(width=2, opacity=0.45), run_time=0.7)
            self.wait(0.5 if not seen else 0.3)
            seen.append((k, guess))

        # ------------------------------------------------ beat 4: round 1, all 300; the best 30; their average
        cloud = fan(0)
        cloud.set_stroke(MODEL, width=1.4, opacity=0.16)
        rest = VGroup(*[m for k, m in enumerate(dots) if k not in [s[0] for s in seen]])
        self.play(FadeOut(VGroup(*[s[1] for s in seen])), run_time=0.3)
        self.play(LaggedStart(*[Create(p) for p in cloud], lag_ratio=0.01),
                  LaggedStart(*[FadeIn(m) for m in rest], lag_ratio=0.01),
                  FadeIn(leg_guess), FadeIn(round_lbl), run_time=1.5)
        self.wait(0.5)
        self.play(cloud[:30].animate.set_stroke(INK, width=2.0, opacity=0.7), dots[:30].animate.set_color(INK),
                  FadeIn(leg_best), run_time=0.8)
        self.wait(0.8)
        plan = plan_path(0, 0.0)
        self.add(plan)
        self.play(Transform(plan, plan_path(1)), *roll_to(*average(1)[1:]), FadeIn(leg_avg), run_time=1.0)
        self.wait(0.8)

        # ------------------------------------------------ beat 5: rounds 2 to 10, drawn around the average
        for r in range(1, rounds):
            slow = r == 1
            set_round(r + 1)
            self.play(Transform(cloud, fan(r)), Transform(dots, cloud_dots(r)), run_time=1.1 if slow else 0.4)
            if slow:
                self.wait(0.5)
            self.play(Transform(plan, plan_path(r + 1)), *roll_to(*average(r + 1)[1:]), run_time=0.8 if slow else 0.3)
            if slow:
                self.wait(0.5)
        self.wait(0.3)

        # ------------------------------------------------ beat 6: the plan, and where LeWM imagines it ends
        self.play(FadeOut(cloud), FadeOut(dots), FadeOut(VGroup(leg_guess, leg_best, leg_avg)), FadeOut(round_lbl),
                  run_time=0.6)
        self.play(Create(mark_plan[0]), FadeIn(mark_plan[1:]), run_time=0.7)
        self.wait(0.7)

        # ------------------------------------------------ beat 7: the real table plays it
        real, c_real = d["real"], d["c_real"]
        steps = np.arange(len(real))
        trace = polyline(np.stack([now.p(real[0, :2])] * 2), TRUE, 6).set_z_index(3)
        trail = Line(np.array([X(c_now), ax_y, 0]), np.array([X(c_now) + 1e-3, ax_y, 0]), color=TRUE, stroke_width=6)

        def play_table(m, a):
            s = a * (len(real) - 1)
            m.set_state([np.interp(s, steps, real[:, j]) for j in range(real.shape[1])])

        def play_trace(m, a):
            s = a * (len(real) - 1)
            n = int(np.floor(s + 1e-9))
            pts = [now.p(q) for q in real[: n + 1, :2]] + [now.p(now.state[:2])]
            m.set_points_as_corners(np.stack(pts))

        def play_marker(m, a):
            c = float(np.interp(a * (len(real) - 1), steps, c_real))
            m.place(c)
            trail.put_start_and_end_on(np.array([X(c_now), ax_y, 0]), np.array([X(c) - 1e-3, ax_y, 0]))

        self.play(now.top.animate.set_fill(TABLE), plan.animate.set_stroke(opacity=0.55), run_time=0.6)
        self.add(trace, trail)
        self.play(UpdateFromAlphaFunc(now, play_table), UpdateFromAlphaFunc(trace, play_trace),
                  UpdateFromAlphaFunc(mark_now, play_marker), UpdateFromAlphaFunc(trail, lambda m, a: None),
                  run_time=3.2, rate_func=linear)
        self.wait(2.4)
