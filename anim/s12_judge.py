"""Lecture 12: the VLA proposes, LeWM imagines, the judge scores, the robot plays the best one.

Thesis: the VLA proposes 32 action chunks, LeWM imagines where each one leads,
the judge scores each imagined future in steps left until done, and the robot
plays the chunk with the lowest score.

Everything drawn is one of the four tables the notebook plays in its "tables
that LeWM saved" animation (make_data.py s12): table 0 of its 200, "push the
red block up", with the first VLA. The clip moves in close at the sixth
decision of the run with LeWM choosing, where the block is 0.08 short of the
finish line and most of the 32 proposals would leave it short.

  - a proposal is drawn as the path its 15 actions give the gripper
    (0.035 table widths per step at full speed)
  - an imagined outcome is how far up LeWM puts the red block 15 steps ahead:
    the imagined z is read with the notebook's straight-line reader, and the
    part of the move it reads (after minus now) that lies along the push
    direction is drawn from where the block really is. Over the 32 proposals
    that part follows the real one (correlation 0.82). The sideways part of
    the reading is unreliable here and is left out; the judge never uses a
    read-out position anyway, it scores the imagined z itself
  - a score is the judge's verdict times 10, in steps left
  - the two runs at the end are the notebook's "first VLA + LeWM" and
    "first VLA" runs of this table, 80 steps each

Colours: blue is what really happened (the gripper's path), amber is what a
model produced (the VLA's proposals, LeWM's imagined block, the judge's
scores), a white box marks the lowest score, green is the finish line.

Beats
  1. the table, the sentence, the finish line; the run so far (50 real steps)
  2. close in on the gripper and the block; one proposal, its imagined
     outcome, its score
  3. all 32 proposals, 32 imagined outcomes, 32 scores
  4. the lowest score is chosen and its chunk is played: the block reaches the line
  5. back out; the same table with the VLA alone, which stops 0.05 short
"""
import numpy as np
from manim import (
    DOWN, LEFT, RIGHT, UP, Create, Dot, FadeIn, FadeOut, LaggedStart, Line, Polygon, Scene,
    SurroundingRectangle, UpdateFromAlphaFunc, VGroup, VMobject, linear,
)

from common import (
    BODY, CAPTION, GOAL, INK, LABEL, MODEL, MUTED, READOUT, TABLE, TRUE, NumberColumn, Table, assert_in_frame, label,
    load, number, polyline,
)


def arrow_path(points, color, width=3.5, tip=0.15, opacity=0.8):
    """A path with one arrow head at its end. A path too short to see is drawn as a dot (a proposal to stand still)."""
    pts = np.stack(points)
    if np.linalg.norm(np.diff(pts, axis=0), axis=1).sum() < 0.08:
        return VGroup(Dot(pts[0], radius=0.06, color=color, fill_opacity=opacity))
    end = pts[-1]
    back = next((p for p in pts[::-1] if np.linalg.norm(end - p) > 0.05), pts[0])
    along = (end - back) / np.linalg.norm(end - back)
    across = np.array([-along[1], along[0], 0.0])
    head = Polygon(end + 0.6 * tip * along, end - 0.4 * tip * along + 0.42 * tip * across,
                   end - 0.4 * tip * along - 0.42 * tip * across, stroke_width=0, fill_color=color, fill_opacity=opacity)
    return VGroup(polyline(pts, color, width, opacity), head)


class NumberGrid(VGroup):
    """Rows of decimals between square brackets. Slots are read off the brackets, so the digits cannot drift."""

    def __init__(self, values, places=1, sign=False, size=CAPTION, color=MODEL, col=0.74):
        super().__init__()
        values = np.atleast_2d(values)
        self.pitch, self.col = 0.52 * size / READOUT, col
        n, m = values.shape
        h = self.pitch * n + 0.16
        self.left = NumberColumn._bracket(h, +1, MUTED).move_to(LEFT * (m * self.col / 2 + 0.12))
        self.right = NumberColumn._bracket(h, -1, MUTED).move_to(RIGHT * (m * self.col / 2 + 0.12))
        self.rows = VGroup(*[VGroup(*[number(x, places, sign, size, color) for x in v]) for v in values])
        self.add(self.left, self.right, self.rows)
        self.pin()

    def slot(self, i, j):
        """Centre of the cell in row i, column j, measured from the brackets."""
        top = self.left.get_top()[1] - 0.08 - self.pitch / 2
        x0 = (self.left.get_center()[0] + self.right.get_center()[0]) / 2 - len(self.rows[0]) * self.col / 2
        return np.array([x0 + (j + 0.5) * self.col, top - i * self.pitch, 0])

    def pin(self):
        for i, row in enumerate(self.rows):
            for j, e in enumerate(row):
                e.move_to(self.slot(i, j))
        return self


class Judge(Scene):
    def construct(self):
        d = load("s12")
        chosen, alone = d["chosen"], d["alone"]                           # (81, 8): the two real runs of this table
        col, axis, sign, line = int(d["block"]), int(d["axis"]), float(d["sign"]), float(d["line"])
        speed, r_agent, sentence = float(d["speed"]), float(d["r_agent"]), str(d["sentence"])
        K = 5                                                             # the sixth decision, after 50 steps
        SIDE, XL, XR, TOP, FOOT = 5.9, -3.55, 3.5, 3.3, -3.3
        CLOSE = 2.7 * SIDE                                                # side of the table in the close view
        CLOSE_AT = np.array([0.95 - 0.5 * CLOSE, -0.2 * CLOSE, 0.0])      # its centre: right edge at x = 0.95

        def to_go(state):
            """How far the block's centre still is from the finish line, in table widths."""
            return max(0.0, sign * (line - float(state[2 + 2 * col + axis])))

        class Rig:
            """One table with its finish line, the path of its gripper and the distance still to go."""

            def __init__(rig, path, name):
                rig.path, rig.follow = path, []
                rig.table = Table(path[0], side=SIDE)
                ends = [(0, line), (1, line)] if axis == 1 else [(line, 0), (line, 1)]
                rig.finish = Line(rig.table.p(ends[0]), rig.table.p(ends[1]), color=GOAL, stroke_width=5)
                rig.centre = Dot(rig.table.blocks[col].get_center(), radius=0.065, color=TABLE)
                rig.trail = VMobject(color=TRUE, stroke_width=6)
                rig.trail.set_points_as_corners([rig.table.p(path[0][:2])] * 2)
                rig.body = VGroup(rig.table, rig.finish, rig.trail)       # what grows when the view moves in
                rig.name = label(name)
                rig.value = number(to_go(path[0]), 2, size=LABEL, color=INK)
                rig.unit = label("to the line")
                rig.meter = VGroup(rig.unit, rig.value)
                for m, z in ((rig.trail, 1), (rig.table.blocks, 2), (rig.finish, 3), (rig.table.gripper, 4), (rig.centre, 5)):
                    m.set_z_index(z)

            def place(rig, x):
                """Put the table's centre at (x, 0) and its two labels under it."""
                VGroup(rig.body, rig.centre).shift(np.array([x, 0.0, 0.0]) - rig.table.top.get_center())
                rig.name.move_to(np.array([x - SIDE / 2, FOOT, 0.0]), aligned_edge=LEFT)
                rig.anchor = np.array([x + SIDE / 2, FOOT, 0.0])
                rig.value.move_to(rig.anchor, aligned_edge=RIGHT)
                rig.unit.next_to(rig.value, LEFT, buff=0.2, aligned_edge=DOWN)
                return rig

            def resize(rig, side, centre, dot):
                """Grow or shrink the table to `side` with its centre at `centre`. Call rig.table.side = side after."""
                now, k = rig.table.top.get_center(), side / rig.table.side
                b = rig.table.state[2 + 2 * col: 4 + 2 * col]
                end = centre + np.array([(b[0] - 0.5) * side, (b[1] - 0.5) * side, 0.0])
                return [rig.body.animate.scale(k, about_point=now).shift(centre - now),
                        rig.centre.animate.scale(dot / (rig.centre.width / 2)).move_to(end)]

            def run(rig, a, b):
                """Play steps a to b of the recorded run."""
                def update(m, alpha):
                    t = a + alpha * (b - a)
                    i = min(int(np.floor(t + 1e-9)), len(rig.path) - 2)
                    rig.table.set_state((1 - (t - i)) * rig.path[i] + (t - i) * rig.path[i + 1])
                    rig.centre.move_to(rig.table.blocks[col].get_center())
                    pts = [rig.table.p(s[:2]) for s in rig.path[: i + 1]] + [rig.table.p(rig.table.state[:2])]
                    rig.trail.set_points_as_corners(pts if len(pts) > 1 else pts * 2)
                    rig.value.set_value(to_go(rig.table.state)).move_to(rig.anchor, aligned_edge=RIGHT)
                    for f in rig.follow:
                        f(rig.table.state)
                return UpdateFromAlphaFunc(rig.table, update)

        # ------------------------------------------------ beat 1: the table, the sentence, the run so far
        L = Rig(chosen, "VLA + LeWM").place(0.0)
        table = L.table
        words = label(sentence, INK, BODY).move_to(np.array([0.0, TOP, 0.0]))
        finish_name = label("finish line", GOAL).next_to(L.finish.get_right(), RIGHT, buff=0.3)
        real_name = label("the real path", TRUE).next_to(table.p((0.0, chosen[0][1])), LEFT, buff=0.3)
        assert_in_frame(words, L.name, L.meter, finish_name, real_name)

        self.play(FadeIn(table), FadeIn(L.centre), FadeIn(words), FadeIn(L.name), run_time=0.8)
        self.play(Create(L.finish), FadeIn(finish_name), FadeIn(L.meter), run_time=0.7)
        self.wait(0.4)
        self.add(L.trail)
        self.play(L.run(0, 10 * K), FadeIn(real_name), run_time=3.4, rate_func=linear)
        self.wait(0.5)

        # ------------------------------------------------ move in on the gripper and the block
        PX = 1.5                                                          # left edge of the column beside the table
        self.play(FadeOut(L.name), FadeOut(L.meter), FadeOut(finish_name), FadeOut(real_name),
                  words.animate.move_to(np.array([6.6, TOP, 0.0]), aligned_edge=RIGHT), run_time=0.6)
        assert words.get_left()[0] > table.top.get_right()[0], "the table would sweep over the sentence as it grows"
        self.play(*L.resize(CLOSE, CLOSE_AT, dot=0.09), run_time=1.6)
        table.side = CLOSE

        # what was computed at this decision
        state = d["states"][K]
        here, block = state[:2], state[2 + 2 * col: 4 + 2 * col]

        def chunk_path(x):
            """Where a chunk takes the gripper: each action moves it by `speed` times the action."""
            pts = np.clip(here + np.cumsum(np.vstack([np.zeros(2), x * speed]), axis=0), r_agent, 1 - r_agent)
            return [table.p(q) for q in pts]

        proposals = [arrow_path(chunk_path(x), MODEL, tip=0.22).set_z_index(6) for x in d["proposals"][K]]
        moved = d["imagined"][K][:, 3, 2 + 2 * col: 4 + 2 * col] - d["imagined"][K][:, 0, 2 + 2 * col: 4 + 2 * col]
        along = np.eye(2)[axis]                                           # only the part of the move along the push
        dots = [Dot(table.p(block + m[axis] * along), radius=0.05, color=MODEL, fill_opacity=0.8).set_z_index(7) for m in moved]
        best = int(d["best"][K])
        assert best == int(np.argmin(d["steps_left"][K]))

        def key(mark, text, y):
            mark.move_to(np.array([PX + 0.18, y, 0.0]))
            return VGroup(mark, label(text, MODEL).move_to(np.array([PX + 0.55, y, 0.0]), aligned_edge=LEFT))

        proposal_key = key(arrow_path([0.2 * LEFT, 0.15 * RIGHT], MODEL, tip=0.13, opacity=1.0), "VLA: 32 proposals", 2.6)
        imagined_key = key(Dot(radius=0.08, color=MODEL), "LeWM: predicted block, 15 steps ahead", 2.0)
        scores = NumberGrid(d["steps_left"][K].reshape(8, 4), col=0.8)
        scores.shift(np.array([PX, 0.95, 0.0]) - scores.left.get_corner(UP + LEFT))
        scores.pin()
        cells = [e for row in scores.rows for e in row]
        scores_name = label("value function: steps left", MODEL).move_to(np.array([PX, 1.35, 0.0]), aligned_edge=LEFT)
        box = SurroundingRectangle(cells[best], buff=0.1, color=INK, stroke_width=3)
        lowest = label("lowest", INK).next_to(scores.right, RIGHT, buff=0.3).set_y(cells[best].get_center()[1])
        close_unit = label("to the line").move_to(np.array([PX, FOOT, 0.0]), aligned_edge=LEFT)
        close_anchor = close_unit.get_right() + 0.2 * RIGHT
        close_value = number(to_go(state), 2, size=LABEL, color=INK).move_to(close_anchor, aligned_edge=LEFT)
        L.follow.append(lambda s: close_value.set_value(to_go(s)).move_to(close_anchor, aligned_edge=LEFT))
        assert_in_frame(words, proposal_key, imagined_key, scores, scores_name, lowest, close_unit, close_value)

        # ------------------------------------------------ beat 2: one proposal, its imagined outcome, its score
        self.play(FadeIn(close_unit), FadeIn(close_value), run_time=0.5)
        self.play(Create(proposals[0][0]), FadeIn(proposals[0][1:]), FadeIn(proposal_key), run_time=0.9)
        self.wait(0.5)
        self.play(FadeIn(dots[0], scale=2.5), FadeIn(imagined_key), run_time=0.8)
        self.wait(0.6)
        self.play(FadeIn(scores.left), FadeIn(scores.right), FadeIn(scores_name), FadeIn(cells[0]), run_time=0.8)
        self.wait(1.0)

        # ------------------------------------------------ beat 3: all 32
        self.play(LaggedStart(*[FadeIn(m) for m in proposals[1:]], lag_ratio=0.06), run_time=1.3)
        self.play(LaggedStart(*[FadeIn(m) for m in dots[1:]], lag_ratio=0.06), run_time=1.3)
        self.play(LaggedStart(*[FadeIn(m) for m in cells[1:]], lag_ratio=0.06), run_time=1.5)
        self.wait(1.2)

        # ------------------------------------------------ beat 4: the lowest score is chosen and played
        others = [m for i, m in enumerate(proposals) if i != best] + [m for i, m in enumerate(dots) if i != best]
        self.play(FadeIn(box), FadeIn(lowest), cells[best].animate.set_color(INK),
                  proposals[best][0].animate.set_stroke(width=7, opacity=1.0), proposals[best][1].animate.set_fill(opacity=1.0),
                  dots[best].animate.scale(1.6).set_fill(opacity=1.0),
                  *[m.animate.set_stroke(opacity=0.15).set_fill(opacity=0.15) for m in others],
                  run_time=0.9)
        self.wait(1.3)
        self.play(*[FadeOut(m) for m in others], run_time=0.5)
        self.play(L.run(10 * K, 10 * K + 10), run_time=2.2, rate_func=linear)
        self.wait(1.0)

        # ------------------------------------------------ beat 5: back out; the same table with the VLA alone
        self.play(FadeOut(proposals[best]), FadeOut(dots[best]), FadeOut(scores.left),
                  FadeOut(scores.right), *[FadeOut(m) for m in cells], FadeOut(box), FadeOut(lowest), FadeOut(scores_name),
                  FadeOut(proposal_key), FadeOut(imagined_key), FadeOut(close_unit), FadeOut(close_value), run_time=0.6)
        L.follow.clear()
        self.play(*L.resize(SIDE, np.array([XL, 0.0, 0.0]), dot=0.065), run_time=1.6)
        table.side = SIDE
        L.place(XL)
        L.value.set_value(to_go(table.state)).move_to(L.anchor, aligned_edge=RIGHT)
        R = Rig(alone, "VLA alone").place(XR)
        assert_in_frame(L.table, L.name, L.meter, R.table, R.name, R.meter)
        self.play(words.animate.move_to(np.array([0.0, TOP, 0.0])), FadeIn(L.name), FadeIn(L.meter), FadeIn(R.table),
                  FadeIn(R.centre), FadeIn(R.finish), FadeIn(R.name), FadeIn(R.meter), run_time=0.9)
        self.add(R.trail)
        self.wait(0.3)
        self.play(R.run(0, 44), run_time=3.4, rate_func=linear)
        self.play(R.run(44, 80), run_time=0.4, rate_func=linear)
        self.wait(2.2)
