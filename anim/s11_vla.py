"""Lecture 11: the picture, the words and the gripper's position go in as one row of tokens, a chunk of actions comes out.

Thesis: the camera picture, the sentence and the gripper's position become one
row of 26 tokens (17 + 8 + 1), a transformer reads the row, and what comes out
is a chunk of 16 future actions, of which the robot plays the first 8 before
it looks again.

Everything drawn is one run of the trained VLA (make_data.py s11): the
notebook's `obey` table (seed 5) with its second sentence, "push the red block
left". The patches are the 64 x 64 picture the model is given, cut into its 16
patches of 16 x 16 pixels; the numbers under the words are the word numbers
from `world.tokenize`; the number pairs are the chunks the model drew at each
look, and the gripper and blocks move as they did in that run.

Colours: amber is what the model outputs (the chunk, as numbers and as arrows
on the table), blue is what really happened (the actions that were played, and
the path of the gripper).

Beats
  1. the three inputs: the picture, the sentence, the gripper's position
  2. the picture is cut into 16 patches, which line up in a row with a summary
     token: 17; the words become their numbers in 8 slots: 8; the position: 1
  3. 17 + 8 + 1 = 26 tokens in one row, and the row goes into the transformer
  4. look 1, slowly: 16 actions come out, one row of two numbers and one arrow
     on the table at a time; the gripper plays the first 8, the rest are dropped
  5. looks 2 to 6, faster, until the red block is at the left wall
"""
import numpy as np
from manim import (
    DOWN, LEFT, RESAMPLING_ALGORITHMS, RIGHT, UP, AnimationGroup, Create, FadeIn, FadeOut, Group, ImageMobject,
    LaggedStart, Line, Polygon, Rectangle, Scene, Square, UpdateFromAlphaFunc, VGroup, VMobject, linear,
)

from common import (
    BODY, GRIPPER, INK, LABEL, MODEL, MUTED, READOUT, TICK, TRUE, NumberColumn, Table, assert_in_frame, label, load, maths,
    number,
)

SENTENCE = "push the red block left"


def dart(start, end, color, width=3.0, tip=0.14, opacity=1.0):
    """A small arrow: a line and a filled triangle. Manim's Arrow rescales its tip on short arrows."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    along = (end - start) / np.linalg.norm(end - start)
    across = np.array([-along[1], along[0], 0.0])
    neck = end - tip * along
    shaft = Line(start, neck, color=color, stroke_width=width, stroke_opacity=opacity)
    head = Polygon(end, neck + 0.45 * tip * across, neck - 0.45 * tip * across, stroke_width=0,
                   fill_color=color, fill_opacity=opacity)
    return VGroup(shaft, head)


def under(left, right, y, color=MUTED):
    """A bracket under a group of tokens, from x = left to x = right."""
    m = VMobject(color=color, stroke_width=2.5)
    m.set_points_as_corners([np.array([left, y + 0.1, 0]), np.array([left, y, 0]), np.array([right, y, 0]),
                             np.array([right, y + 0.1, 0])])
    return m


class NumberGrid(VGroup):
    """Rows of signed decimals between square brackets, optionally with a row number beside each row.

    Slots are read off the brackets, so rewriting the values many times cannot make the digits drift.
    """

    def __init__(self, values, first=None, size=TICK, color=MODEL):
        super().__init__()
        values = np.atleast_2d(values)
        self.colour, self.pitch, self.col = color, 0.52 * size / READOUT, 1.22 * size / READOUT
        n, m = values.shape
        h = self.pitch * n + 0.16
        self.left = NumberColumn._bracket(h, +1, MUTED).move_to(LEFT * (m * self.col / 2 + 0.12))
        self.right = NumberColumn._bracket(h, -1, MUTED).move_to(RIGHT * (m * self.col / 2 + 0.12))
        self.rows = VGroup(*[VGroup(*[number(x, 2, True, size, color) for x in v]) for v in values])
        self.index = VGroup(*[number(first + i, 0, size=size, color=MUTED) for i in range(n)] if first is not None else [])
        self.add(self.left, self.right, self.rows, self.index)
        self.pin()

    def slot(self, i, j):
        """Right edge of column j in row i, measured from the brackets."""
        top = self.left.get_top()[1] - 0.08 - self.pitch / 2
        m = len(self.rows[0])
        return np.array([self.right.get_center()[0] - 0.16 - (m - 1 - j) * self.col, top - i * self.pitch, 0])

    def pin(self):
        for i, row in enumerate(self.rows):
            for j, e in enumerate(row):
                e.move_to(self.slot(i, j), aligned_edge=RIGHT)
        for i, e in enumerate(self.index):
            e.move_to(np.array([self.left.get_center()[0] - 0.22, self.slot(i, 0)[1], 0]), aligned_edge=RIGHT)
        return self

    def set_values(self, values, opacity=1.0):
        for row, v in zip(self.rows, values):
            for e, x in zip(row, v):
                e.set_value(float(x)).set_color(self.colour).set_opacity(opacity)
        return self.pin()


class VLA(Scene):
    def construct(self):
        d = load("s11")
        states, chunks, planned = d["states"], d["chunks"], d["planned"]
        n_pic, n_words, n_body = [int(v) for v in d["counts"]]            # 17, 8, 1
        execute, chunk = int(d["execute"]), int(d["chunk"])               # 8 of 16
        ids = [int(v) for v in d["ids"]]

        # =================================================== phase 1: three inputs, one row
        NAMES_Y = -0.27
        table = Table(states[0], side=3.4).move_to(np.array([-4.9, 1.75, 0.0]))
        table.set_state(states[0])
        picture_name = label("image").move_to(np.array([-4.9, NAMES_Y, 0.0]))

        slots_x = [-2.3 + 0.93 * i for i in range(n_words)]
        whole = label(SENTENCE, INK, BODY).move_to(np.array([0.0, 2.1, 0.0]))
        cuts = np.cumsum([0] + [len(w) for w in SENTENCE.split()])
        words = VGroup(*[whole[a:b] for a, b in zip(cuts[:-1], cuts[1:])])
        for w, x in zip(words, slots_x):
            w.shift((x - w.get_center()[0]) * RIGHT)
        word_ids = VGroup(*[number(v, 0, size=TICK, color=INK if v else MUTED).move_to(np.array([x, 1.35, 0.0]))
                            for v, x in zip(ids, slots_x)])
        padding = label("padding").move_to(np.array([slots_x[6], 2.1, 0.0]))
        sentence_name = label("sentence").move_to(np.array([(slots_x[0] + slots_x[4]) / 2, NAMES_Y, 0.0]))

        body = NumberGrid(d["body"][:, None], size=READOUT, color=INK).move_to(np.array([5.55, 1.75, 0.0]))
        body.pin()
        body_name = label("gripper position").move_to(np.array([5.45, NAMES_Y, 0.0]))
        assert_in_frame(table, body_name, body, picture_name)

        self.play(FadeIn(table), FadeIn(picture_name), run_time=0.8)
        self.play(FadeIn(words, shift=0.15 * UP), FadeIn(sentence_name), run_time=0.7)
        self.play(FadeIn(body), FadeIn(body_name), run_time=0.7)
        self.wait(0.6)

        # ---- the row of tokens
        SIDE, PITCH, GAP, ROW_Y = 0.42, 0.47, 0.25, -1.4
        total = n_pic + n_words + n_body

        def token_at(k):
            x = -6.125 + PITCH * k + GAP * (k >= n_pic) + GAP * (k >= n_pic + n_words)
            return np.array([x, ROW_Y, 0.0])

        def frame_at(k, colour=INK):
            return Square(SIDE, color=colour, stroke_width=2).move_to(token_at(k))

        # the picture: the 64 x 64 image the model is given, as its 16 patches of 16 x 16 pixels
        pixels = (np.clip(d["picture"], 0, 1) * 255).astype(np.uint8)
        cell = table.side / 4
        grid = VGroup(*[Line(table.p((i / 4, 0)), table.p((i / 4, 1)), color=GRIPPER, stroke_width=2) for i in (1, 2, 3)],
                      *[Line(table.p((0, i / 4)), table.p((1, i / 4)), color=GRIPPER, stroke_width=2) for i in (1, 2, 3)])
        patches = Group()
        for k in range(16):
            r, c = divmod(k, 4)                                           # the order the vision transformer reads them in
            m = ImageMobject(pixels[16 * r:16 * r + 16, 16 * c:16 * c + 16])
            m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
            m.scale_to_fit_height(cell).move_to(table.p(((c + 0.5) / 4, 1 - (r + 0.5) / 4)))
            patches.add(m)
        self.play(Create(grid), run_time=0.7)
        self.add(patches, grid)
        self.wait(0.3)
        self.play(LaggedStart(*[m.animate.scale_to_fit_height(SIDE).move_to(token_at(k + 1)) for k, m in enumerate(patches)],
                              lag_ratio=0.08), run_time=2.2)
        summary = frame_at(0)
        g1 = VGroup(under(token_at(0)[0] - SIDE / 2, token_at(n_pic - 1)[0] + SIDE / 2, ROW_Y - 0.42),
                    label("16 patches + 1 summary").move_to(np.array([token_at(0)[0] - SIDE / 2, ROW_Y - 0.74, 0]), aligned_edge=LEFT))
        self.play(FadeIn(summary), run_time=0.4)
        self.play(FadeIn(g1), run_time=0.5)
        self.wait(0.5)

        # the sentence: each word is a number, in 8 slots
        self.play(LaggedStart(*[FadeIn(m, shift=0.12 * DOWN) for m in word_ids], lag_ratio=0.12), FadeIn(padding), run_time=1.1)
        self.wait(0.6)
        word_frames = VGroup(*[frame_at(n_pic + i) for i in range(n_words)])
        self.play(FadeIn(word_frames), run_time=0.4)
        row_ids = word_ids.copy()
        self.play(LaggedStart(*[m.animate.move_to(token_at(n_pic + i)) for i, m in enumerate(row_ids)], lag_ratio=0.08),
                  run_time=1.1)
        g2 = VGroup(under(token_at(n_pic)[0] - SIDE / 2, token_at(n_pic + n_words - 1)[0] + SIDE / 2, ROW_Y - 0.42),
                    label("8 word slots").move_to(np.array([token_at(n_pic)[0] - SIDE / 2, ROW_Y - 0.74, 0]), aligned_edge=LEFT))
        self.play(FadeIn(g2), run_time=0.5)

        # the body: one token
        body_frame = frame_at(total - 1)
        self.play(FadeIn(body_frame), run_time=0.3)
        self.play(FadeOut(body.copy(), target_position=token_at(total - 1), scale=0.2), run_time=0.8)
        g3 = VGroup(under(token_at(total - 1)[0] - SIDE / 2, token_at(total - 1)[0] + SIDE / 2, ROW_Y - 0.42),
                    label("1 position").move_to(np.array([token_at(total - 1)[0] + SIDE / 2, ROW_Y - 0.74, 0]), aligned_edge=RIGHT))
        self.play(FadeIn(g3), run_time=0.5)

        # ---- 17 + 8 + 1 = 26, and the row goes into the transformer
        sum_line = VGroup(maths(rf"{n_pic}+{n_words}+{n_body}={total}"), label("tokens", INK)).arrange(RIGHT, buff=0.22)
        sum_line.move_to(np.array([0.0, -2.85, 0.0]))
        assert_in_frame(g1, g3, sum_line)
        self.play(FadeIn(sum_line), run_time=0.6)
        self.wait(1.4)
        self.play(FadeOut(sum_line), FadeOut(g1), FadeOut(g2), FadeOut(g3), run_time=0.5)
        box = Rectangle(width=3.4, height=0.9, color=INK, stroke_width=3).move_to(np.array([0.0, -2.85, 0.0]))
        box_name = label("transformer", INK).move_to(box)
        self.play(Create(box), FadeIn(box_name), run_time=0.7)
        row = Group(summary, patches, word_frames, row_ids, body_frame)
        self.play(FadeOut(row, target_position=box.get_top() + 0.1 * DOWN, scale=0.15), run_time=1.1)

        # =================================================== phase 2: a chunk comes out, 8 are played, look again
        self.play(FadeOut(grid), FadeOut(picture_name), FadeOut(word_ids), FadeOut(padding), FadeOut(sentence_name),
                  FadeOut(body), FadeOut(body_name), run_time=0.5)
        BIG, CENTRE = 5.4, np.array([-3.85, 0.4, 0.0])
        home = label(SENTENCE, INK, BODY).move_to(np.array([CENTRE[0], -2.9, 0.0]))
        homes = [home[a:b] for a, b in zip(cuts[:-1], cuts[1:])]
        BOX = np.array([2.9, 2.95, 0.0])
        self.play(table.animate.scale(BIG / table.side).move_to(CENTRE), box.animate.move_to(BOX), box_name.animate.move_to(BOX),
                  *[w.animate.move_to(h) for w, h in zip(words, homes)], run_time=1.3)
        table.side = BIG
        table.set_state(states[0])

        feed = dart(np.array([-1.0, BOX[1], 0]), np.array([BOX[0] - 1.8, BOX[1], 0]), MUTED, 3, 0.16)
        feed_name = VGroup(number(total, 0, size=LABEL, color=MUTED), label("tokens")).arrange(RIGHT, buff=0.15)
        feed_name.next_to(feed, DOWN, buff=0.16)
        look = VGroup(label("look", INK), number(1, 0, size=LABEL, color=INK)).arrange(RIGHT, buff=0.16)
        look.next_to(feed, UP, buff=0.16)
        look_anchor = look[0].get_right()
        out = dart(np.array([BOX[0], BOX[1] - 0.5, 0]), np.array([BOX[0], 2.02, 0]), MUTED, 3, 0.16)
        out_name = VGroup(number(chunk, 0, size=LABEL, color=MODEL), label("actions", MODEL)).arrange(RIGHT, buff=0.15)
        out_name.next_to(out, RIGHT, buff=0.3)

        first = NumberGrid(chunks[0][:execute], 1).move_to(np.array([1.6, -0.18, 0.0]))
        rest = NumberGrid(chunks[0][execute:], execute + 1).move_to(np.array([4.8, -0.18, 0.0]))
        first.pin(); rest.pin()
        heads = VGroup()
        for block in (first, rest):                                       # which number is which: to the right, and up
            for j, way in enumerate((RIGHT, UP)):
                at = np.array([block.slot(0, j)[0] - 0.3, block.left.get_top()[1] + 0.24, 0])
                heads.add(dart(at - 0.13 * way, at + 0.13 * way, MUTED, 2.5, 0.1))
        played_name = label("played", TRUE).next_to(first.left.get_bottom() * UP + first.rows.get_center() * RIGHT, DOWN, buff=0.22)
        dropped_name = label("not played").next_to(rest.left.get_bottom() * UP + rest.rows.get_center() * RIGHT, DOWN, buff=0.22)
        assert_in_frame(look, heads, rest, home, table, played_name, dropped_name)

        def arrows_for(k):
            """The chunk drawn at look k as 16 arrows: where the gripper would go if all of it were played."""
            pts = [table.p(s[:2]) for s in planned[k]]
            return [(dart(a, b, MODEL, 4.5, 0.1) if np.linalg.norm(b - a) > 0.03 else VGroup()).set_z_index(4)
                    for a, b in zip(pts[:-1], pts[1:])]

        trail = VMobject(color=TRUE, stroke_width=6)
        trail.set_points_as_corners([table.p(states[0][:2])] * 2)
        trail.set_z_index(1)                                              # the path lies on the table, under the blocks
        table.blocks.set_z_index(2)
        table.gripper.set_z_index(3)

        def play_look(k):
            """The gripper plays the first 8 actions of look k; their rows turn blue and their arrows are used up."""
            def update(m, a):
                at = execute * (k + a)
                i = min(int(np.floor(at + 1e-9)), len(states) - 2)
                f = at - i
                table.set_state((1 - f) * states[i] + f * states[i + 1])
                pts = [table.p(s[:2]) for s in states[: i + 1]] + [table.p(table.state[:2])]
                trail.set_points_as_corners(pts if len(pts) > 1 else pts * 2)
                for j in range(execute):
                    passed = at - execute * k >= j + 0.5
                    first.rows[j].set_color(TRUE if passed else MODEL)
                    live[j].set_opacity(0.0 if passed else 1.0)
            return UpdateFromAlphaFunc(table, update)

        # ---- look 1, slowly
        self.play(FadeIn(feed), FadeIn(feed_name), FadeIn(look), run_time=0.6)
        self.play(box.animate.set_stroke(MODEL, 5), run_time=0.3)
        self.play(box.animate.set_stroke(INK, 3), FadeIn(out), FadeIn(out_name), FadeIn(first.left), FadeIn(first.right),
                  FadeIn(rest.left), FadeIn(rest.right), FadeIn(heads), run_time=0.6)
        live = arrows_for(0)
        self.add(trail)
        rows = [VGroup(b.index[i], b.rows[i]) for b in (first, rest) for i in range(execute)]
        self.play(LaggedStart(*[AnimationGroup(FadeIn(r), FadeIn(a)) for r, a in zip(rows, live)], lag_ratio=0.5), run_time=3.2)
        self.wait(0.9)
        self.play(play_look(0), FadeIn(played_name), run_time=2.6, rate_func=linear)
        self.wait(0.3)
        self.play(*[FadeOut(a) for a in live[execute:]], rest.rows.animate.set_opacity(0.3), FadeIn(dropped_name), run_time=0.6)
        self.wait(0.9)

        # ---- looks 2 to 6, faster
        for k in range(1, 6):
            look[1].set_value(k + 1).next_to(look_anchor, RIGHT, buff=0.16)
            self.play(box.animate.set_stroke(MODEL, 5), first.rows.animate.set_opacity(0.0), rest.rows.animate.set_opacity(0.0),
                      run_time=0.25)
            first.set_values(chunks[k][:execute], 0.0)
            rest.set_values(chunks[k][execute:], 0.0)
            live = arrows_for(k)
            self.play(box.animate.set_stroke(INK, 3), first.rows.animate.set_opacity(1.0), rest.rows.animate.set_opacity(1.0),
                      *[FadeIn(a) for a in live], run_time=0.45)
            self.wait(0.25)
            self.play(play_look(k), run_time=1.0, rate_func=linear)
            self.play(*[FadeOut(a) for a in live[execute:]], rest.rows.animate.set_opacity(0.3), run_time=0.3)
        self.wait(2.4)
