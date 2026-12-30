"""Lecture 04: trained on prediction alone, the encoder gives every image the same latent.

Thesis: if the encoder and the predictor are trained only to make the predictor's guess match the next
image's latent, the cheapest solution is to give every image the same latent, and the loss goes
to zero while the model knows nothing.

Everything drawn is the notebook's prediction-only run (make_data.py s04, same seed): the three tables are the
notebook's three, the numbers beside them are the first three of the 32 numbers the encoder gives them, and the
plane plots number 1 against number 2 for those three and for 200 held-out images, before every training
step. Blue is a real latent, amber is the predictor's guess, red is the distance between a guess and the
real next latent.

Beats
  1. one table goes through the encoder and becomes a latent; its first two numbers place a dot in the
     plane; the other two tables follow, faster
  2. one held-out pair: an image, the predictor's guess for the next one, the real next one, and the distance
     between them; then 200 more images and six more guesses, and the loss as a number
  3. the window widens, then training, slow for the first steps and then faster: the cloud shrinks to a point
     (a faint copy stays where it was before training), the guesses and the distances vanish, the loss falls to
     0.0000006, and the three columns become the same numbers
  4. the last frame: three different tables, one latent, one dot
"""
import numpy as np
from manim import (
    DOWN, LEFT, ORIGIN, RIGHT, UP, Arrow, Create, Dot, FadeIn, FadeOut, LaggedStart, Line, RoundedRectangle, Scene,
    UpdateFromAlphaFunc, ValueTracker, VGroup, VMobject, linear, smooth,
)

from common import (
    AXIS, CAPTION, ERROR, INK, LABEL, MODEL, MUTED, TICK, TRUE, NumberColumn, Table, assert_in_frame, label, load,
    maths, number,
)


class Latent(NumberColumn):
    """The first few numbers of a longer vector, with a row of dots for the rest."""

    def __init__(self, values, inner=1.16, **kw):
        super().__init__(list(values) + [0.0], **kw)
        self.entries.remove(self.entries[-1])
        self.left.set_x(-inner / 2 - 0.16)                  # the brackets set the width; the entries are pinned to them
        self.right.set_x(inner / 2 + 0.16)
        self.more = maths(r"\vdots", size=kw.get("size", 32), color=MUTED)
        self.add(self.more)
        self.pin()

    def pin(self):
        super().pin()
        if hasattr(self, "more"):
            self.more.move_to(np.array([(self.left.get_center()[0] + self.right.get_center()[0]) / 2,
                                        self.slot(len(self.entries))[1], 0]))
        return self


def arrow_shape(color, width):
    return VGroup(VMobject(color=color, stroke_width=width),
                  VMobject(stroke_width=0, fill_color=color, fill_opacity=1))


def set_arrow(m, a, b, tip=0.2):
    """Put an arrow from a to b. Its head shrinks with it, so it can go down to nothing."""
    v = b - a
    length = float(np.linalg.norm(v))
    u = v / length if length > 1e-6 else np.array([1.0, 0.0, 0.0])
    n, t = np.array([-u[1], u[0], 0.0]), min(tip, 0.45 * length)
    m[0].set_points_as_corners([a, b - 0.8 * t * u])
    m[1].set_points_as_corners([b, b - t * u + 0.42 * t * n, b - t * u - 0.42 * t * n, b])
    return m


class Collapse(Scene):
    def construct(self):
        d = load("s04")
        Z0, Z1, ZH, three = d["z0"], d["z1"], d["zh"], d["three"][:, :, :3]
        shown = [int(i) for i in d["shown"][:7]]            # the pairs whose guesses are drawn
        star = shown[0]
        last = len(Z1) - 1                                   # 600: the finished networks
        step, zoom = ValueTracker(0.0), ValueTracker(0.0)    # zoom: 0 close-up on the first cloud, 1 the whole run

        def at(arr, s):
            """Values between two training steps, for smooth motion."""
            k = min(int(np.floor(s)), last - 1)
            return arr[k] + (s - k) * (arr[k + 1] - arr[k])

        def logged(arr, s):
            """The notebook's log: one value per step, and its last entry is step 590."""
            return float(arr[min(int(np.floor(s + 1e-6)), 590)])

        # ------------------------------------------------ left: three tables, one encoder, three latents
        rows = [2.05, -0.15, -2.35]
        side = 1.85
        tables = [Table(s, side=side).move_to(np.array([-5.72, y, 0])) for s, y in zip(d["three_states"], rows)]
        box = RoundedRectangle(width=1.5, height=rows[0] - rows[2] + side, corner_radius=0.12, color=MUTED,
                               stroke_width=3).move_to(np.array([-3.52, rows[1], 0]))
        box_lbl = label("encoder", INK).move_to(box)
        cols = [Latent(three[0][k], places=3, size=LABEL).move_to(np.array([-1.5, y, 0])) for k, y in zip(range(3), rows)]

        def arrow(a, b):
            return Arrow(a, b, buff=0, color=MUTED, stroke_width=3, tip_length=0.16, max_tip_length_to_length_ratio=0.6)

        ins = [arrow(t.get_right() + 0.1 * RIGHT, np.array([box.get_left()[0] - 0.08, y, 0])) for t, y in zip(tables, rows)]
        outs = [arrow(np.array([box.get_right()[0] + 0.08, y, 0]), np.array([c.left.get_left()[0] - 0.1, y, 0]))
                for c, y in zip(cols, rows)]
        pic_lbl = label("image").next_to(tables[0], UP, buff=0.17)
        desc_lbl = label("latent").next_to(cols[0], UP, buff=0.17)
        desc_lbl.align_to(pic_lbl, DOWN)

        # ------------------------------------------------ right: number 1 against number 2
        # The window is animated, as in the lecture 02 clip: a close-up of the cloud before training while the
        # pieces are introduced, then it widens once, before training, to hold the whole run.
        origin, W, H = np.array([1.0, -2.55, 0.0]), 5.44, 4.9
        close, wide = np.array([-0.42, -0.50, 0.473]), np.array([-0.38, -0.75, 0.85])     # left, bottom, width

        def window():
            return close + zoom.get_value() * (wide - close)

        def P(q):
            x, y, w = window()
            return origin + np.array([(float(q[0]) - x) * W / w, (float(q[1]) - y) * W / w, 0.0])

        x_axis = Line(origin, origin + W * RIGHT, color=AXIS, stroke_width=2.5)
        y_axis = Line(origin, origin + H * UP, color=AXIS, stroke_width=2.5)
        x_name = label("number 1").next_to(origin + W / 2 * RIGHT, DOWN, buff=0.75)
        y_name = label("number 2").rotate(np.pi / 2).next_to(origin + H / 2 * UP, LEFT, buff=1.05)
        axes_on = ValueTracker(0.0)

        def tick(value, along_x):
            """A tick and its number: every 0.1 in the close-up, every 0.2 in the wide view. It slides with the window."""
            away = DOWN if along_x else LEFT
            m = VGroup(Line(ORIGIN, 0.1 * away, color=AXIS, stroke_width=2.5), number(value, 1, size=TICK, color=MUTED))
            even = round(value * 10) % 2 == 0

            def place(m):
                x, y, w = window()
                z = zoom.get_value()
                q = P((value, y)) if along_x else P((x, value))
                inside = origin[0] - 1e-6 <= q[0] <= origin[0] + W + 1e-6 and origin[1] - 1e-6 <= q[1] <= origin[1] + H + 1e-6
                m[0].put_start_and_end_on(q, q + 0.1 * away)
                m[1].next_to(q, away, buff=0.2)
                m.set_opacity(axes_on.get_value() * inside * (1.0 if even else 1 - z))
            m.add_updater(place)
            return m

        ticks = [tick(v / 10, True) for v in range(-4, 5)] + [tick(v / 10, False) for v in range(-7, 1)]

        feat = VGroup(*[Dot(radius=0.085, color=TRUE, stroke_color=INK, stroke_width=2) for _ in range(3)])
        cloud = VGroup(*[Dot(radius=0.045, color=TRUE, fill_opacity=0.6) for _ in Z1[0]])
        starts = VGroup(*[Dot(radius=0.065, color=TRUE) for _ in shown])                  # the image of each shown pair
        ends = VGroup(*[Dot(radius=0.065, color=TRUE) for _ in shown])                    # its real next image
        guesses = VGroup(*[arrow_shape(MODEL, 5 if i == star else 3.5) for i in shown])
        gaps = VGroup(*[VMobject(color=ERROR, stroke_width=5 if i == star else 3.5) for i in shown])

        # readouts, above the plane
        x0, x1 = origin[0], origin[0] + W
        step_lbl = label("training step").move_to(np.array([x0, 3.3, 0]), aligned_edge=LEFT)
        step_num = number(0, 0, size=CAPTION)
        spread_num = number(0.058, 4, size=CAPTION).move_to(np.array([x1, 3.3, 0]), aligned_edge=RIGHT)
        spread_lbl = label("spread", TRUE).next_to(spread_num, LEFT, buff=0.2).align_to(step_lbl, DOWN)
        spread_at = spread_lbl.get_right()
        loss_lbl = label("prediction loss", ERROR).move_to(np.array([x0, 2.76, 0]), aligned_edge=LEFT)
        loss_num = number(0.0065, 7, size=CAPTION)

        def show(s):
            """Put everything that depends on the training step and on the window where it belongs."""
            z0, z1, zh, th = at(Z0, s), at(Z1, s), at(ZH, s), at(three, s)
            for k in range(3):
                feat[k].move_to(P(th[k]))
                cols[k].set_values(th[k])
            for m, q in zip(cloud, z1):
                m.move_to(P(q))
            for j, i in enumerate(shown):
                a, b, c = P(z0[i]), P(z1[i]), P(zh[i])
                starts[j].move_to(a)
                ends[j].move_to(b)
                set_arrow(guesses[j], a, c)
                gaps[j].set_points_as_corners([c, b])
            step_num.set_value(int(np.floor(s + 1e-6))).next_to(step_lbl, RIGHT, buff=0.2).align_to(step_lbl, DOWN)
            spread_num.set_value(logged(d["spread"], s)).next_to(spread_at, RIGHT, buff=0.2).align_to(step_lbl, DOWN)
            loss_num.set_value(logged(d["loss"], s)).next_to(loss_lbl, RIGHT, buff=0.2).align_to(loss_lbl, DOWN)

        show(0.0)
        assert_in_frame(*tables, box, *cols, pic_lbl, desc_lbl, x_name, y_name, x_axis, y_axis,
                        step_lbl, spread_num, loss_lbl, loss_num)

        # ------------------------------------------------ beat 1: an image becomes a latent becomes a dot
        self.play(FadeIn(tables[0]), FadeIn(pic_lbl), run_time=0.8)
        self.play(Create(box), FadeIn(box_lbl), FadeIn(ins[0]), run_time=0.8)
        self.play(FadeIn(outs[0]), FadeIn(cols[0]), FadeIn(desc_lbl), run_time=0.8)
        self.wait(0.5)
        self.add(*ticks)
        self.play(Create(x_axis), Create(y_axis), FadeIn(x_name), FadeIn(y_name), axes_on.animate.set_value(1), run_time=1.0)

        def frame_of(col):
            two = VGroup(col.entries[0], col.entries[1])
            return RoundedRectangle(width=two.width + 0.16, height=two.height + 0.18, corner_radius=0.08, color=TRUE,
                                    stroke_width=3).move_to(two)

        f = frame_of(cols[0])
        home = feat[0].get_center().copy()
        feat[0].move_to(f)
        self.play(Create(f), run_time=0.5)
        self.play(FadeIn(feat[0]), run_time=0.3)
        self.play(feat[0].animate.move_to(home), run_time=1.1)
        self.play(FadeOut(f), run_time=0.3)
        self.wait(0.3)
        self.play(LaggedStart(*[FadeIn(VGroup(tables[k], ins[k], outs[k], cols[k])) for k in (1, 2)], lag_ratio=0.4),
                  run_time=1.1)
        frames = VGroup(frame_of(cols[1]), frame_of(cols[2]))
        homes = [feat[k].get_center().copy() for k in (1, 2)]
        for k in (1, 2):
            feat[k].move_to(frames[k - 1])
        self.play(Create(frames), run_time=0.4)
        self.play(FadeIn(feat[1]), FadeIn(feat[2]), run_time=0.3)
        self.play(feat[1].animate.move_to(homes[0]), feat[2].animate.move_to(homes[1]), run_time=0.9)
        self.play(FadeOut(frames), run_time=0.3)
        self.wait(0.3)

        # ------------------------------------------------ beat 2: a guess, the real next latent, the distance
        a, b, c = P(Z0[0][star]), P(Z1[0][star]), P(ZH[0][star])
        now_lbl = label("image", TRUE).next_to(a, LEFT, buff=0.18)
        guess_lbl = label("prediction", MODEL).next_to(c, RIGHT, buff=0.2)
        next_lbl = label("next image", TRUE).next_to(b, RIGHT, buff=0.18)
        gap_lbl = label("distance", ERROR).next_to(c + 0.72 * (b - c), LEFT, buff=0.2)
        assert_in_frame(now_lbl, guess_lbl, next_lbl, gap_lbl)
        self.play(FadeIn(starts[0]), FadeIn(now_lbl), run_time=0.6)
        self.add(guesses[0])
        self.play(UpdateFromAlphaFunc(guesses[0], lambda m, al: set_arrow(m, a, a + al * (c - a)), rate_func=smooth),
                  FadeIn(guess_lbl), run_time=1.0)
        self.wait(0.6)
        self.play(FadeIn(ends[0]), FadeIn(next_lbl), run_time=0.6)
        self.wait(0.4)
        self.play(Create(gaps[0]), FadeIn(gap_lbl), run_time=0.8)
        self.wait(1.3)
        self.play(FadeOut(now_lbl), FadeOut(guess_lbl), FadeOut(next_lbl), FadeOut(gap_lbl), run_time=0.5)

        many_lbl = label("200 more images", TRUE).move_to(loss_lbl, aligned_edge=LEFT)
        self.play(FadeIn(cloud), FadeIn(VGroup(*starts[1:])), FadeIn(VGroup(*ends[1:])), FadeIn(many_lbl), run_time=0.9)
        self.play(LaggedStart(*[FadeIn(VGroup(guesses[j], gaps[j])) for j in range(1, len(shown))], lag_ratio=0.12),
                  run_time=1.4)
        self.wait(0.5)
        self.play(FadeOut(many_lbl), run_time=0.4)
        self.play(FadeIn(VGroup(loss_lbl, loss_num)), run_time=0.6)
        self.play(FadeIn(VGroup(spread_lbl, spread_num)), FadeIn(VGroup(step_lbl, step_num)), run_time=0.6)
        self.wait(0.8)

        # ------------------------------------------------ beat 3: the window widens, then training
        # From here on everything in `live` follows the two trackers and nothing in it is animated on its own.
        live = VGroup(cloud, starts, ends, gaps, guesses, feat, *cols, step_num, spread_num, loss_num)
        self.add(live)
        live.add_updater(lambda m: show(step.get_value()))
        self.play(zoom.animate.set_value(1.0), run_time=1.6)
        self.wait(0.3)

        # A faint copy of the cloud stays where it was before training, to compare with at the end.
        ghost = cloud.copy().set_opacity(0.0)
        before_lbl = label("before training").next_to(VGroup(*ghost, *[g.copy() for g in guesses]), UP, buff=0.12)
        before_lbl.set_opacity(0.0)
        ghost.add_updater(lambda m: m.set_opacity(0.3 * float(np.clip(step.get_value(), 0, 1))))
        before_lbl.add_updater(lambda m: m.set_opacity(float(np.clip(step.get_value() - 0.5, 0, 1))))
        self.add(ghost, before_lbl)
        self.bring_to_front(live)
        assert_in_frame(before_lbl)

        # The step counter runs slowly at first (the first step takes about a second) and then faster and faster.
        T, k = 10.0, 0.66
        self.play(UpdateFromAlphaFunc(step, lambda m, al: m.set_value(last * (np.exp(k * T * al) - 1) / (np.exp(k * T) - 1)),
                                      rate_func=linear), run_time=T)
        for m in (live, ghost, before_lbl):
            m.clear_updaters()
        show(float(last))
        self.remove(guesses, gaps)

        # ------------------------------------------------ beat 4: one latent for every image
        every_lbl = label("every image", TRUE).next_to(feat[0], RIGHT, buff=0.22)
        self.play(FadeIn(every_lbl), run_time=0.6)
        self.wait(2.4)
