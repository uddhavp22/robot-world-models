"""Lecture 06: LeWM is an encoder and a predictor, trained together by two loss terms.

Thesis: LeWM is two networks trained together with two loss terms: the encoder turns each image into a
latent, the predictor takes a latent and an action block and gives the next latent, the
prediction loss pulls that guess to the real next latent, and SIGReg keeps the latents spread out.

Everything drawn comes from the finished run the notebook loads (make_data.py s06): two frames 5 table steps
apart from the first held-out recording of the notebook's "real / imagined" figure, the 5 actions between them,
the first three of the 64 numbers the encoder gives each frame, the predictor's guess, and one batch of 128
held-out latents. White numbers are real latents, amber is the predictor's guess, red is the
prediction loss, blue dots are a batch of latents and violet is SIGReg.

Beats
  1. a training example: frame 1, the block of 5 actions, and frame 2, in which the gripper plays the five
     actions one after another and pushes the block
  2. the encoder turns frame 1 into 64 numbers
  3. the predictor takes those 64 numbers and the 10 numbers of the action block and gives its guess
  4. the same encoder turns frame 2 into the real next latent, beside the guess; the prediction loss of
     this pair is 0.012
  5. the first two numbers of a latent place a dot in a plane; 128 latents make a cloud, and SIGReg
     scores how far the cloud is from a Gaussian one
  6. the whole loss: its first term lights the pair of columns, its second term lights the cloud
"""
import numpy as np
from manim import (
    DOWN, LEFT, ORIGIN, RIGHT, UP, Arrow, Create, Dot, FadeIn, FadeOut, Line, RoundedRectangle, Scene, ValueTracker,
    VGroup, linear, smooth,
)

from common import (
    AVERAGE, AXIS, CAPTION, ERROR, INK, LABEL, MODEL, MUTED, TICK, TRUE, NumberColumn, Table, assert_in_frame, label,
    load, maths, number,
)


class Latent(NumberColumn):
    """The first few numbers of a longer vector, with a row of dots for the rest."""

    def __init__(self, values, inner=0.76, **kw):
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


class ActionBlock(VGroup):
    """A block of actions as its numbers: one row per action, two numbers in a row, between square brackets."""

    def __init__(self, values, row=0.40, pitch=0.86, size=LABEL):
        super().__init__()
        n, k = np.shape(values)
        self.row, h, w = row, row * n + 0.16, pitch * k
        self.left = NumberColumn._bracket(h, +1, MUTED).move_to(LEFT * (w / 2 + 0.12))
        self.right = NumberColumn._bracket(h, -1, MUTED).move_to(RIGHT * (w / 2 + 0.12))
        self.entries = VGroup(*[number(v, 2, True, size, INK) for r in values for v in r])
        for i, e in enumerate(self.entries):
            r, c = divmod(i, k)
            e.move_to(np.array([-w / 2 + pitch * (c + 1) - 0.1, h / 2 - 0.08 - row * (r + 0.5), 0]), aligned_edge=RIGHT)
        self.add(self.left, self.right, self.entries)

    def row_y(self, r):
        return self.left.get_top()[1] - 0.08 - self.row * (r + 0.5)


class LeWM(Scene):
    def construct(self):
        d = load("s06")
        states, action = d["states"], d["action"]
        y_pic, y_enc, y_col = 2.6, 1.2, -0.5
        xa, xp, xg, xb = -5.8, -2.3, 0.2, 1.9               # frame 1 and its latent, predictor, guess, frame 2
        side = 1.4

        def arrow(a, b):
            return Arrow(np.array(a, dtype=float), np.array(b, dtype=float), buff=0, color=MUTED, stroke_width=3,
                         tip_length=0.16, max_tip_length_to_length_ratio=0.6)

        def net(name, x, y, w, h):
            box = RoundedRectangle(width=w, height=h, corner_radius=0.12, color=MUTED, stroke_width=3).move_to(np.array([x, y, 0]))
            return VGroup(box, label(name, INK).move_to(box))

        # ------------------------------------------------ the pieces
        pic1 = Table(states[0], side=side).move_to(np.array([xa, y_pic, 0]))
        pic2 = Table(states[0], side=side).move_to(np.array([xb, y_pic, 0]))
        pic1_lbl = label("frame 1").next_to(pic1, RIGHT, buff=0.16)
        pic2_lbl = label("frame 2").next_to(pic2, LEFT, buff=0.16).shift(0.2 * UP)
        later_lbl = label("5 steps later").next_to(pic2_lbl, DOWN, buff=0.14, aligned_edge=RIGHT)

        acts = ActionBlock(action).move_to(np.array([xp, 2.42, 0]))
        acts_lbl = label("5 actions").next_to(acts, RIGHT, buff=0.18).align_to(acts, UP).shift(0.1 * DOWN)

        enc1, enc2 = net("encoder", xa, y_enc, side, 0.56), net("encoder", xb, y_enc, side, 0.56)
        pred = net("predictor", xp, y_col, 1.9, 1.0)

        col_z = Latent(d["z"][:3], size=LABEL).move_to(np.array([xa, y_col, 0]))
        col_g = Latent(d["guess"][:3], size=LABEL, color=MODEL).move_to(np.array([xg, y_col, 0]))
        col_n = Latent(d["z_next"][:3], size=LABEL).move_to(np.array([xb, y_col, 0]))
        y_sym = col_z.get_bottom()[1] - 0.42
        sym_z = maths("z_t").move_to(np.array([xa, y_sym, 0]))
        sym_g = maths(r"\hat z_{t+1}", color=MODEL).move_to(np.array([xg, y_sym, 0]))
        sym_n = maths("z_{t+1}").move_to(np.array([xb, y_sym, 0]))
        sym_n.align_to(sym_g, DOWN)
        sym_z.align_to(sym_g, DOWN)
        guess_lbl = label("prediction", MODEL).next_to(col_g, UP, buff=0.3)

        top, bottom = col_z.get_top()[1], col_z.get_bottom()[1]
        in1 = arrow(pic1.get_bottom() + 0.06 * DOWN, enc1.get_top() + 0.06 * UP)
        out1 = arrow(enc1.get_bottom() + 0.06 * DOWN, [xa, top + 0.06, 0])
        in2 = arrow(pic2.get_bottom() + 0.06 * DOWN, enc2.get_top() + 0.06 * UP)
        out2 = arrow(enc2.get_bottom() + 0.06 * DOWN, [xb, top + 0.06, 0])
        z_in = arrow([col_z.get_right()[0] + 0.1, y_col, 0], pred.get_left() + 0.06 * LEFT)
        a_in = arrow(acts.get_bottom() + 0.08 * DOWN, pred.get_top() + 0.06 * UP)
        g_out = arrow(pred.get_right() + 0.06 * RIGHT, [col_g.get_left()[0] - 0.1, y_col, 0])
        n64 = label("64 numbers").next_to(z_in, UP, buff=0.14)
        n10 = label("10 numbers").next_to(a_in, LEFT, buff=0.16)

        # the gripper plays the five actions in frame 2; a box marks the action being played
        played = ValueTracker(0.0)

        def state_at(u):
            k = min(int(np.floor(u)), 4)
            return states[k] + (u - k) * (states[k + 1] - states[k])

        def place_mark(m):
            u = played.get_value()
            k = min(int(np.floor(u)), 4)
            r = k + smooth(float(np.clip((u - k - 0.75) / 0.25, 0, 1))) if k < 4 else 4.0
            m.move_to(np.array([acts.get_center()[0], acts.row_y(0) - acts.row * r, 0]))

        # the prediction loss of this pair
        pair = VGroup(col_g, col_n)
        pair_box = RoundedRectangle(width=pair.width + 0.26, height=pair.height + 0.24, corner_radius=0.12, color=ERROR,
                                    stroke_width=3).move_to(pair)
        pair_fill = pair_box.copy().set_stroke(width=0).set_fill(ERROR, opacity=0.16).set_z_index(-1)
        loss_num = number(float(d["pair_loss"]), 3, size=CAPTION)
        loss_lbl = label("prediction loss", ERROR)
        loss = VGroup(loss_lbl, loss_num).arrange(RIGHT, buff=0.2, aligned_edge=DOWN).move_to(
            np.array([pair.get_center()[0], y_sym - 0.58, 0]))

        # the plane: number 1 against number 2 of a batch of latents
        cloud_xy = d["cloud"]
        half = 3.5                                           # the plane shows -3.5 to 3.5 in both numbers
        assert np.abs(cloud_xy).max() < half
        origin, W = np.array([4.05, -1.9, 0.0]), 2.5

        def P(q):
            return origin + np.array([(float(q[0]) + half) * W / (2 * half), (float(q[1]) + half) * W / (2 * half), 0.0])

        x_axis = Line(origin, origin + W * RIGHT, color=AXIS, stroke_width=2.5)
        y_axis = Line(origin, origin + W * UP, color=AXIS, stroke_width=2.5)
        ticks = VGroup()
        for v in (-2, 0, 2):
            qx, qy = P((v, -half)), P((-half, v))
            ticks.add(Line(qx, qx + 0.1 * DOWN, color=AXIS, stroke_width=2.5), number(v, 0, size=TICK, color=MUTED).next_to(qx, DOWN, buff=0.18),
                      Line(qy, qy + 0.1 * LEFT, color=AXIS, stroke_width=2.5), number(v, 0, size=TICK, color=MUTED).next_to(qy, LEFT, buff=0.18))
        x_name = label("number 1").next_to(origin + W / 2 * RIGHT, DOWN, buff=0.58)
        y_name = label("number 2").rotate(np.pi / 2).next_to(origin + W / 2 * UP, LEFT, buff=0.62)
        feat = VGroup(*[Dot(P(q), radius=0.075, color=TRUE, stroke_color=INK, stroke_width=2) for q in cloud_xy[:2]])
        cloud = VGroup(*[Dot(P(q), radius=0.04, color=TRUE, fill_opacity=0.65) for q in cloud_xy[2:]])
        batch_lbl = VGroup(maths("Z", color=TRUE, size=LABEL + 2), label("128 latents", TRUE)).arrange(RIGHT, buff=0.22, aligned_edge=DOWN)
        batch_lbl.move_to(np.array([origin[0], origin[1] + W + 0.42, 0]), aligned_edge=LEFT)
        sig_num = number(float(d["spread"]), 2, size=CAPTION)
        sig_lbl = label("SIGReg", AVERAGE)
        sig = VGroup(sig_lbl, sig_num).arrange(RIGHT, buff=0.2, aligned_edge=DOWN)
        sig.move_to(np.array([origin[0], batch_lbl.get_center()[1] + 0.52, 0]), aligned_edge=LEFT)
        plane_box = RoundedRectangle(width=W + 0.16, height=W + 0.16, corner_radius=0.12, color=AVERAGE, stroke_width=3)
        plane_box.move_to(origin + W / 2 * (RIGHT + UP))
        plane_fill = plane_box.copy().set_stroke(width=0).set_fill(AVERAGE, opacity=0.13).set_z_index(-1)

        # the whole loss
        formula = maths(r"\mathcal{L} = \lVert \hat z_{t+1} - z_{t+1} \rVert^2 + 0.09\;\mathrm{SIGReg}(Z)", size=36)
        glyphs = formula[0]
        assert len(glyphs) == 29                              # "L =" 2, the first term 13, "+ 0.09" 5, the second term 9
        term1, term2 = VGroup(*glyphs[:15]), VGroup(*glyphs[15:])
        VGroup(*glyphs[2:15]).set_color(ERROR)
        VGroup(*glyphs[20:]).set_color(AVERAGE)
        formula.move_to(np.array([-0.6, -3.1, 0]))

        assert_in_frame(pic1, pic2, acts, acts_lbl, enc1, col_z, sym_z, loss, x_name, y_name, plane_box, batch_lbl, sig,
                        formula, x_axis)

        # ------------------------------------------------ beat 1: a training example
        # The example is shown large, in the middle of the frame, and then moves up to where the diagram needs it.
        y0, kp, ka, kl = 0.0, 2.7 / side, 1.5, 1.3
        big = [(pic1, kp, [-4.3, y0, 0]), (pic2, kp, [4.3, y0, 0]), (acts, ka, [0, y0, 0]),
               (pic1_lbl, kl, [-4.3, y0 + 1.75, 0]), (pic2_lbl, kl, [4.3, y0 + 1.75, 0]),
               (later_lbl, kl, [4.3, y0 - 1.75, 0]), (acts_lbl, kl, [0, y0 + 2.0, 0])]
        homes = [m.get_center().copy() for m, _, _ in big]
        for m, k, where in big:
            m.scale(k).move_to(np.array(where, dtype=float))
        pic1.side, pic2.side, acts.row = kp * side, kp * side, ka * acts.row      # the rigs measure with these
        mark = RoundedRectangle(width=acts.width - 0.18, height=acts.row, corner_radius=0.1, color=INK, stroke_width=3)
        place_mark(mark)
        assert_in_frame(pic1, pic2, acts, pic1_lbl, pic2_lbl, later_lbl, acts_lbl)

        self.play(FadeIn(pic1), FadeIn(pic1_lbl), run_time=0.8)
        self.wait(0.3)
        self.play(FadeIn(acts), FadeIn(acts_lbl), run_time=0.8)
        self.wait(0.5)
        self.play(FadeIn(pic2), run_time=0.7)
        self.play(FadeIn(mark), run_time=0.3)
        pic2.add_updater(lambda m: m.set_state(state_at(played.get_value())))
        mark.add_updater(place_mark)
        self.play(played.animate.set_value(5.0), run_time=3.0, rate_func=linear)
        pic2.clear_updaters()
        mark.clear_updaters()
        pic2.set_state(states[5])
        self.play(FadeOut(mark), FadeIn(pic2_lbl), FadeIn(later_lbl), run_time=0.6)
        self.wait(1.0)
        # the labels sit on a different side of their objects in the diagram, so they step out for the move
        names = VGroup(pic1_lbl, pic2_lbl, later_lbl, acts_lbl)
        self.play(FadeOut(names), run_time=0.3)
        self.play(*[m.animate.scale(1 / k).move_to(h) for (m, k, _), h in zip(big[:3], homes[:3])], run_time=1.2)
        pic1.side, pic2.side, acts.row = side, side, acts.row / ka
        for (m, k, _), h in zip(big[3:], homes[3:]):
            m.scale(1 / k).move_to(h)
        self.play(FadeIn(names), run_time=0.4)
        self.wait(0.2)

        # ------------------------------------------------ beat 2: the encoder
        self.play(FadeIn(in1), Create(enc1[0]), FadeIn(enc1[1]), run_time=0.8)
        self.play(FadeIn(out1), FadeIn(col_z), FadeIn(sym_z), run_time=0.9)
        self.wait(0.9)

        # ------------------------------------------------ beat 3: the predictor
        self.play(Create(pred[0]), FadeIn(pred[1]), run_time=0.8)
        self.play(FadeIn(z_in), FadeIn(n64), run_time=0.7)
        self.play(FadeIn(a_in), FadeIn(n10), run_time=0.7)
        self.wait(0.4)
        self.play(FadeIn(g_out), FadeIn(col_g), FadeIn(sym_g), FadeIn(guess_lbl), run_time=0.9)
        self.wait(1.1)

        # ------------------------------------------------ beat 4: the real next latent, and the loss
        self.play(FadeIn(in2), Create(enc2[0]), FadeIn(enc2[1]), run_time=0.8)
        self.play(FadeIn(out2), FadeIn(col_n), FadeIn(sym_n), run_time=0.9)
        self.wait(0.7)
        self.play(Create(pair_box), FadeIn(loss), run_time=0.9)
        self.wait(1.6)

        # ------------------------------------------------ beat 5: a batch of latents, and SIGReg
        self.play(Create(x_axis), Create(y_axis), FadeIn(ticks), FadeIn(x_name), FadeIn(y_name), run_time=0.9)

        def frame_of(col):
            two = VGroup(col.entries[0], col.entries[1])
            return RoundedRectangle(width=two.width + 0.16, height=two.height + 0.18, corner_radius=0.08, color=TRUE,
                                    stroke_width=3).move_to(two)

        for col, dot, fly in ((col_z, feat[0], 1.2), (col_n, feat[1], 0.9)):
            f = frame_of(col)
            home = dot.get_center().copy()
            dot.move_to(f)
            self.play(Create(f), run_time=0.4)
            self.play(FadeIn(dot), run_time=0.3)
            self.play(dot.animate.move_to(home), run_time=fly)
            self.play(FadeOut(f), run_time=0.3)
        self.play(FadeIn(cloud), FadeIn(batch_lbl), run_time=0.9)
        self.bring_to_front(feat)
        self.wait(1.0)
        self.play(FadeIn(sig), run_time=0.7)
        self.wait(1.3)

        # ------------------------------------------------ beat 6: the whole loss, term by term
        self.add(pair_fill, plane_fill)
        pair_fill.set_opacity(0)
        plane_fill.set_opacity(0)
        self.play(FadeIn(term1), pair_fill.animate.set_fill(ERROR, opacity=0.16), run_time=0.9)
        self.wait(1.4)
        self.play(FadeIn(term2), Create(plane_box),
                  plane_fill.animate.set_fill(AVERAGE, opacity=0.13), run_time=0.9)
        self.wait(2.4)
