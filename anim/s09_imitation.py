"""Lecture 09: a copied policy drifts away from the recordings, and DAgger records the expert's action where it drifts.

Thesis: the copy's action is a little off, the wrong action carries it to a
state unlike anything the expert recorded, there its action is further off,
so it ends far from every recording; DAgger lets the copy drive, writes down
the expert's action in each state the copy reaches, and trains on those too.

Everything drawn is notebook 09's own (make_data.py s09 trains it again with
the notebook's seeds): its 10 expert recordings, the policy cloned from them
(86% of 400 pushes succeed), test run 157, one of its failures, with the
notebook's distance to the nearest recorded state, then the notebook's DAgger
try that starts from that policy: three of the 10 runs the copy drove, each
with the expert's action at six of its states (the notebook records it at all
60), and the policy trained on all 20 driving from the same start.
Blue is the expert: its recorded paths, its action at a state, the nearest
recorded state (dashed rings). Amber is the copy: its path and its action. Red
is the distance between where the copy is and the nearest recorded state.
Green is the goal, the strip by the right wall where a push counts as done.

Beats
  1. the expert drives one recording, its action as a blue arrow, while the
     empty distance plot is drawn; then all 10 recorded paths
  2. the copy drives from a new start: its action (amber) beside the expert's
     (blue), the nearest recorded state as dashed rings, the distance to it as
     a live number and a trace; the arrows part, the distance climbs to 0.36,
     the gripper ends in a corner
  3. the recordings fade back; the copy drives one more run, the one of its
     ten that drifts into the corner, and the expert's action is stamped in
     blue at six states as the gripper passes them; two more runs the same
     way, faster; the count goes to 10
  4. the policy trained on all 20 drives from the same start: its arrow sits
     on the expert's, the distance falls to 0.06 under the first run's 0.36,
     the block reaches the goal
"""
import numpy as np
from manim import (
    DOWN, LEFT, ORIGIN, RIGHT, UP, Circle, Create, DashedVMobject, Dot, FadeIn, FadeOut, LaggedStart, ManimColor,
    Rectangle, Scene, UpdateFromAlphaFunc, VGroup, VMobject, interpolate_color, linear, smooth,
)

from common import (
    BG, ERROR, GOAL, LABEL, MODEL, TABLE, TICK, TRUE, Table, assert_in_frame, label, load, number, plot_axes,
    polyline,
)

DIM = interpolate_color(ManimColor(TABLE), ManimColor(BG), 0.62)     # the table top, darkened so blue and amber read on it
SIDE = 5.7                                                           # the table's side in the frame
ARROW = 0.75                                                         # frame length of an action of size 1
EDGE = 0.22                                                          # wm/world.py: a push is done this close to the wall


class Vec(VGroup):
    """An action drawn as an arrow: a shaft and a head that are put in place again every frame."""

    def __init__(self, color, width=6, tip=0.24):
        super().__init__()
        self.tip = tip
        self.shaft = VMobject(stroke_color=color, stroke_width=width)
        self.head = VMobject(fill_color=color, fill_opacity=1, stroke_width=0)
        self.add(self.shaft, self.head)
        self.put(ORIGIN, np.zeros(2))

    def put(self, start, vec):
        start, vec = np.asarray(start, dtype=float), np.array([vec[0], vec[1], 0.0])
        length = max(float(np.linalg.norm(vec)), 1e-4)
        u = vec / length if length > 1e-4 else RIGHT
        n = np.array([-u[1], u[0], 0.0])
        h = min(self.tip, 0.6 * length)
        end = start + length * u
        base = end - h * u
        self.shaft.set_points_as_corners([start, base])
        self.head.set_points_as_corners([end, base + 0.5 * h * n, base - 0.5 * h * n, end])
        return self


def plated(text, color):
    """A label that sits on the table among the paths: the words on a patch of table colour."""
    words = label(text, color) if isinstance(text, str) else VGroup(*[label(t, color) for t in text]).arrange(
        DOWN, buff=0.1, aligned_edge=LEFT)
    patch = Rectangle(width=words.width + 0.2, height=words.height + 0.18, stroke_width=0, fill_color=DIM, fill_opacity=0.88)
    return VGroup(patch.move_to(words).set_z_index(8.5), words.set_z_index(9))


def at(arr, s):
    """Row s of an array, for a step s that need not be whole."""
    i = int(min(max(np.floor(s), 0), len(arr) - 2))
    f = min(max(s - i, 0.0), 1.0)
    return (1 - f) * arr[i] + f * arr[i + 1]


class Imitation(Scene):
    def construct(self):
        d = load("s09")
        demos, drive, drive_act = d["demos"], d["drive"], d["drive_act"]

        # ------------------------------------------------ the table, the goal strip, the recordings
        table = Table(demos[0, 0], side=SIDE).move_to(np.array([-3.75, 0.1, 0.0]))
        table.top.set_fill(DIM)
        table.blocks.set_z_index(4)
        table.gripper.set_z_index(6)
        strip = Rectangle(width=EDGE * SIDE, height=SIDE - 0.1, stroke_width=0, fill_color=GOAL, fill_opacity=0.22)
        strip.move_to(table.p((1 - EDGE / 2, 0.5))).shift(0.03 * LEFT).set_z_index(0.5)
        goal_lbl = label("goal", GOAL).next_to(strip, DOWN, buff=0.25)
        recs = VGroup(*[table.path(r[:, :2], TRUE, 3, 0.85) for r in demos]).set_z_index(1)
        rec_lbl = label("10 expert demonstrations", TRUE).next_to(table.top, UP, buff=0.2, aligned_edge=LEFT)

        gp = lambda state: table.p(state[0:2])                        # where the gripper is in the frame
        bp = lambda state: table.p(state[2:4])                        # where the block is

        def inside(start, vec):
            """An arrow from `start`, shortened if it has to be so that its tip stays on the table."""
            c, half, t = table.top.get_center(), SIDE / 2 - 0.06, 1.0
            for j in (0, 1):
                if vec[j] > 1e-9:
                    t = min(t, (c[j] + half - start[j]) / vec[j])
                elif vec[j] < -1e-9:
                    t = min(t, (c[j] - half - start[j]) / vec[j])
            return max(t, 0.0) * np.asarray(vec, dtype=float)

        x_arrow = Vec(TRUE).set_z_index(7)                            # the expert's action at the gripper
        c_arrow = Vec(MODEL).set_z_index(8)                           # the copy's action at the gripper

        # ------------------------------------------------ the nearest recorded state, and the distance to it
        ghost_g = DashedVMobject(Circle(radius=Table.R_AGENT * SIDE, color=TRUE, stroke_width=4), num_dashes=10).set_z_index(5)
        ghost_b = DashedVMobject(Circle(radius=Table.R_BLOCK * SIDE, color=TRUE, stroke_width=4), num_dashes=14).set_z_index(5)
        link_g = VMobject(stroke_color=ERROR, stroke_width=5).set_z_index(3)
        link_b = VMobject(stroke_color=ERROR, stroke_width=5).set_z_index(3)

        dist_lbl = label("distance to the nearest demonstrated state", ERROR)
        dist_num = number(d["near"][0], 2, color=ERROR)
        dist_lbl.move_to(np.array([0.4, 3.1, 0.0]), aligned_edge=LEFT)
        dist_at = dist_lbl.get_right() + 0.22 * RIGHT

        def show_dist(v):
            dist_num.set_value(float(v))
            dist_num.move_to(dist_at, aligned_edge=LEFT)

        show_dist(d["near"][0])

        ax, furniture = plot_axes((0, 80), (0, 0.4), 5.4, 4.1, x_ticks=[0, 20, 40, 60, 80], y_ticks=[0, 0.1, 0.2, 0.3, 0.4],
                                  x_label="time step", places=(0, 1))
        VGroup(ax, furniture).shift(np.array([0.95, -1.75, 0.0]) - ax.c2p(0, 0))

        def run(path, act, act_x, near, near_state, opacity=1.0):
            """One drive of a policy: everything on screen that follows it, and a function that sets it all at step s."""
            act = np.clip(act, -1, 1)                                 # what the table executes
            trail = polyline(np.stack([gp(path[0]), gp(path[0])]), MODEL, 5).set_z_index(2)
            trace = polyline(np.stack([ax.c2p(0, near[0]), ax.c2p(0, near[0])]), ERROR, 5, opacity)
            head = Dot(ax.c2p(0, near[0]), radius=0.075, color=ERROR)

            def show(s):
                i = int(min(np.floor(s), len(path) - 1))
                state, ns = at(path, s), near_state[i]
                table.set_state(state)
                trail.set_points_as_corners(np.stack([gp(q) for q in path[:i + 1]] + [gp(state)]))
                c_arrow.put(gp(state), inside(gp(state), ARROW * at(act, s)))
                x_arrow.put(gp(state), inside(gp(state), ARROW * at(act_x, s)))
                ghost_g.move_to(gp(ns))
                ghost_b.move_to(bp(ns))
                link_g.set_points_as_corners([gp(state), gp(ns)])
                link_b.set_points_as_corners([bp(state), bp(ns)])
                v = at(near, s)
                show_dist(v)
                trace.set_points_as_corners(np.stack([ax.c2p(j, near[j]) for j in range(i + 1)] + [ax.c2p(s, v)]))
                head.move_to(ax.c2p(s, v))

            following = [table, trail, c_arrow, x_arrow, ghost_g, ghost_b, link_g, link_b, dist_num, trace, head]

            def drive_it(step_of):
                """Animations that play the run, with alpha mapped to a step by `step_of`."""
                first = UpdateFromAlphaFunc(following[0], lambda m, a: show(step_of(a)))
                return [first] + [UpdateFromAlphaFunc(m, lambda m, a: None) for m in following[1:]]

            return dict(show=show, drive=drive_it, trail=trail, trace=trace, head=head)

        one = run(d["path"], d["act"], d["act_expert"], d["near"], d["near_state"])
        two = run(d["path2"], d["act2"], d["act_expert2"], d["near2"], d["near_state2"])

        end1, end2 = ax.c2p(80, d["near"][-1]), ax.c2p(80, d["near2"][-1])
        note1 = label("trained on 10", ERROR, TICK).next_to(end1, UP, buff=0.18, aligned_edge=RIGHT)
        note2 = label("trained on 10 + 10", ERROR, TICK).next_to(end2, UP, buff=0.18, aligned_edge=RIGHT)

        # ------------------------------------------------ under the table: how many runs the copy has driven
        count = number(1, 0, size=LABEL, color=MODEL)
        count_lbl = label("driven by the student", MODEL).next_to(table.top, DOWN, buff=0.2, aligned_edge=LEFT)
        count_lbl.shift((number(10, 0, size=LABEL).width + 0.14) * RIGHT)          # room for two digits before the words
        count_at = count_lbl.get_left() + 0.14 * LEFT

        def show_count(n):
            count.set_value(int(round(n)))
            count.move_to(count_at, aligned_edge=RIGHT)

        show_count(1)
        assert_in_frame(table, rec_lbl, goal_lbl, dist_lbl, dist_num, furniture, count_lbl, count)

        # ------------------------------------------------ beat 1: the expert drives, ten times
        demo, demo_act = demos[0], d["demo_act"]
        who = label("expert", TRUE).set_z_index(9)
        x_arrow.put(gp(demo[0]), ARROW * demo_act[0])
        who.next_to(table.gripper, DOWN, buff=0.2)
        recs[0].set_points_as_corners(np.stack([gp(demo[0]), gp(demo[0])]))

        def expert_drives(m, a):
            s = a * (len(demo) - 1)
            i = int(np.floor(s))
            state = at(demo, s)
            table.set_state(state)
            recs[0].set_points_as_corners(np.stack([gp(q) for q in demo[:i + 1]] + [gp(state)]))
            x_arrow.put(gp(state), inside(gp(state), ARROW * at(demo_act, s)))

        self.play(FadeIn(table), FadeIn(strip), FadeIn(goal_lbl), Create(ax), FadeIn(furniture), run_time=0.9)
        self.play(FadeIn(x_arrow), FadeIn(who), run_time=0.6)
        self.wait(0.9)
        self.add(recs[0])
        self.play(FadeOut(who), run_time=0.4)
        self.play(UpdateFromAlphaFunc(table, expert_drives), UpdateFromAlphaFunc(recs[0], lambda m, a: None),
                  UpdateFromAlphaFunc(x_arrow, lambda m, a: None), run_time=2.2, rate_func=smooth)
        self.wait(0.3)
        self.play(FadeOut(table.gripper), FadeOut(table.blocks), FadeOut(x_arrow), run_time=0.5)
        self.play(LaggedStart(*[Create(r) for r in recs[1:]], lag_ratio=0.12), FadeIn(rec_lbl), run_time=1.6)
        self.wait(0.5)

        # ------------------------------------------------ beat 2: the copy drives, and drifts
        one["show"](0)
        copy_lbl = label("student", MODEL).next_to(c_arrow, RIGHT, buff=0.14).set_z_index(9)
        would_lbl = label("expert", TRUE).next_to(x_arrow, LEFT, buff=0.14).set_z_index(9)
        near_lbl = plated("nearest demonstrated state", TRUE).next_to(ghost_g, DOWN, buff=0.12)
        self.play(FadeIn(table.gripper), FadeIn(table.blocks), recs.animate.set_stroke(opacity=0.38), run_time=0.6)
        self.play(FadeIn(c_arrow), FadeIn(copy_lbl), run_time=0.6)
        self.wait(0.5)
        self.play(FadeIn(x_arrow), FadeIn(would_lbl), run_time=0.6)
        self.wait(0.9)
        self.play(FadeIn(ghost_g), FadeIn(ghost_b), FadeIn(near_lbl), run_time=0.7)
        self.play(Create(link_g), Create(link_b), FadeIn(dist_lbl), FadeIn(dist_num), FadeIn(one["head"]), run_time=0.8)
        self.wait(0.9)
        self.add(one["trail"], one["trace"])
        self.bring_to_front(one["head"])
        self.play(FadeOut(copy_lbl), FadeOut(would_lbl), FadeOut(near_lbl), run_time=0.5)
        moving = lambda a: 24 * (a / 0.8) ** 1.3 if a < 0.8 else 24 + 56 * (a - 0.8) / 0.2
        self.play(*one["drive"](moving), run_time=5.8, rate_func=linear)
        self.play(FadeIn(note1), run_time=0.6)
        self.wait(0.9)

        # ------------------------------------------------ beat 3: the copy drives again, the expert labels where it went
        self.play(FadeOut(one["trail"]), FadeOut(c_arrow), FadeOut(x_arrow), FadeOut(ghost_g), FadeOut(ghost_b),
                  FadeOut(link_g), FadeOut(link_b), FadeOut(table.gripper), FadeOut(table.blocks), FadeOut(one["head"]),
                  one["trace"].animate.set_stroke(opacity=0.4), note1.animate.set_opacity(0.5),
                  recs.animate.set_stroke(opacity=0.18), run_time=0.7)

        def moves_until(k):
            """The last step of the k-th copy-driven run on which the gripper still moves."""
            hop = np.linalg.norm(np.diff(drive[k][:, :2], axis=0), axis=1)
            return int(np.nonzero(hop > 1e-4)[0].max()) + 1

        def copy_drives(k, shown=6, width=4):
            """The k-th run the copy drove: its path, and the expert's action at `shown` evenly spaced states of it."""
            last = moves_until(k)
            labelled = [t for t in range(last + 1) if np.linalg.norm(drive_act[k, t]) > 0.05]
            times = sorted({labelled[int(round(q))] for q in np.linspace(0, len(labelled) - 1, shown)})
            stamps = VGroup(*[Vec(TRUE, width=5, tip=0.2).put(gp(drive[k, t]), 0.62 * drive_act[k, t]) for t in times])
            stamps.set_z_index(3)
            trail = polyline(np.stack([gp(drive[k, 0]), gp(drive[k, 0])]), MODEL, width).set_z_index(2)
            lead = 1.5                                                # steps over which a stamp comes up as the gripper arrives

            def show(m, a):
                s = -lead + a * (last + lead)                         # starts a moment early, so the first stamp fades in too
                i = int(min(max(np.floor(s), 0), last))
                state = at(drive[k][:last + 1], s)
                table.set_state(state)
                trail.set_points_as_corners(np.stack([gp(q) for q in drive[k][:i + 1]] + [gp(state)]))
                for t, v in zip(times, stamps):
                    o = float(np.clip((s - t) / lead + 1, 0, 1))
                    v.shaft.set_stroke(opacity=o)
                    v.head.set_fill(opacity=o)

            show(None, 0.0)
            anims = [UpdateFromAlphaFunc(table, show), UpdateFromAlphaFunc(trail, lambda m, a: None),
                     UpdateFromAlphaFunc(stamps, lambda m, a: None)]
            return trail, stamps, anims

        def apart(k, chosen):
            """How far the k-th run's path stays from the runs already chosen, on average."""
            mine = drive[k][:moves_until(k) + 1, :2]
            theirs = np.concatenate([drive[j][:moves_until(j) + 1, :2] for j in chosen])
            return np.linalg.norm(mine[:, None] - theirs[None], axis=-1).min(1).mean()

        lost = int(np.argmin(d["drive_ok"]))                          # the one of the ten that never reaches the goal
        order = [lost]
        for _ in range(2):                                            # two more, picked to lie apart from what is drawn
            order.append(max((k for k in range(len(drive)) if k not in order), key=lambda k: apart(k, order)))

        driven = []
        for n, k in enumerate(order):
            trail, stamps, anims = copy_drives(k, width=4 if n == 0 else 3.5)
            driven.append((trail, stamps))
            show_count(n + 1)
            self.add(trail, stamps)
            self.play(FadeIn(table.gripper), FadeIn(table.blocks), *([FadeIn(count), FadeIn(count_lbl)] if n == 0 else []),
                      run_time=0.5 if n == 0 else 0.3)
            self.play(*anims, run_time=3.1 if n == 0 else 1.3, rate_func=linear)
            if n == 0:
                self.wait(0.6)
            self.play(FadeOut(table.gripper), FadeOut(table.blocks), run_time=0.3)
        self.play(UpdateFromAlphaFunc(count, lambda m, a: show_count(len(order) + (len(drive) - len(order)) * a)),
                  run_time=0.7)
        self.wait(0.7)

        # ------------------------------------------------ beat 4: trained on all 20, from the same start
        two["show"](0)
        show_dist(d["near"][-1])                                      # the number still reads the first run's last distance
        again_lbl = plated("trained on all 20", MODEL).next_to(table.gripper, RIGHT, buff=0.3)
        self.play(*[trail.animate.set_stroke(opacity=0.3) for trail, _ in driven],
                  *[stamps.animate.set_opacity(0.3) for _, stamps in driven], run_time=0.6)
        self.play(FadeIn(table.gripper), FadeIn(table.blocks), FadeIn(again_lbl), run_time=0.6)
        v0, v1 = d["near"][-1], d["near2"][0]
        self.play(FadeIn(c_arrow), FadeIn(x_arrow), FadeIn(ghost_g), FadeIn(ghost_b), Create(link_g), Create(link_b),
                  FadeIn(two["head"]), UpdateFromAlphaFunc(dist_num, lambda m, a: show_dist(v0 + (v1 - v0) * a)),
                  run_time=0.8)
        self.wait(0.6)
        self.add(two["trail"], two["trace"])
        self.bring_to_front(two["head"])
        self.play(FadeOut(again_lbl), run_time=0.4)
        moving = lambda a: 44 * a / 0.88 if a < 0.88 else 44 + 36 * (a - 0.88) / 0.12
        self.play(*two["drive"](moving), run_time=4.8, rate_func=linear)
        self.play(FadeIn(note2), run_time=0.7)
        self.wait(2.4)
