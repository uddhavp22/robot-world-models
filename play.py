"""Play with the robot. Run from the project folder:

    uv run python play.py drive      # push blocks around with the mouse, record demos
    uv run python play.py dream      # reality next to what LeWM imagines
    uv run python play.py goal       # drag a goal, watch LeWM plan its way there
    uv run python play.py talk       # type a sentence, the VLA acts

    uv run python play.py --selftest --out DIR     # no window: every mode, one PNG each

Each mode is a class with handle(event), update() and draw(surface), called 30 times a second.
"""
import argparse
import os
import sys
import tempfile
import textwrap
import time
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame
import torch

from wm import world
from wm.nets import Decoder, LeWM, TinyVLA
from wm.plan import SKIP, cem, goal_pairs, latent_cost
from wm.train import CKPT, load

FPS = 30
DEV = "cpu"          # one table at a time: the CPU is fast enough, and leaves the GPU free for training
PAD = 24
PAPER, INK, MUTED, FAINT = (255, 255, 255), (25, 25, 25), (110, 110, 110), (218, 218, 218)
BLUE, GOOD, BAD = (37, 125, 224), (0, 130, 50), (205, 45, 45)
RGB = {k: tuple(int(255 * c) for c in v) for k, v in world._RGB.items()}
ENTER = (pygame.K_RETURN, pygame.K_KP_ENTER)


# ---------------------------------------------------------------- drawing helpers
@lru_cache
def font(size, mono=False):
    return pygame.font.SysFont("menlo,consolas,dejavusansmono" if mono else "helveticaneue,arial,segoeui,dejavusans", size)


def write(surf, text, pos, size=16, color=INK, mono=False, right=False):
    img = font(size, mono).render(text, True, color)
    surf.blit(img, (pos[0] - img.get_width() if right else pos[0], pos[1]))


def vec(v):
    """Numbers as signed decimals: [+0.41, -0.07]"""
    return "[" + ", ".join(f"{round(float(x), 2) + 0.0:+.2f}" for x in v) + "]"


@lru_cache
def disc(radius, rgb, width=0):
    """A smooth circle (an outline if width > 0): drawn four times too big, then shrunk."""
    big = pygame.Surface((8 * radius + 8, 8 * radius + 8), pygame.SRCALPHA)
    big.fill((*rgb, 0))
    pygame.draw.circle(big, rgb, (4 * radius + 4, 4 * radius + 4), 4 * radius, 4 * width)
    return pygame.transform.smoothscale(big, (2 * radius + 2, 2 * radius + 2))


class View:
    """A square patch of the window that shows a table."""

    def __init__(self, x, y, size):
        self.x, self.y, self.size = x, y, size

    def to_px(self, p):
        return self.x + float(p[0]) * self.size, self.y + (1 - float(p[1])) * self.size

    def to_table(self, px):
        return torch.tensor([(px[0] - self.x) / self.size, 1 - (px[1] - self.y) / self.size]).clamp(0, 1)

    def show(self, surf, img):
        """img: (3, n, n) floats in [0, 1]. Small images are scaled up."""
        arr = (img.clamp(0, 1) * 255).byte().permute(2, 1, 0).contiguous().numpy()
        surf.blit(pygame.transform.smoothscale(pygame.surfarray.make_surface(arr), (self.size, self.size)), (self.x, self.y))
        pygame.draw.rect(surf, FAINT, (self.x - 1, self.y - 1, self.size + 2, self.size + 2), 1)

    def outline(self, surf, p, radius, rgb):
        pic = disc(round(radius * self.size), rgb, 3)
        surf.blit(pic, pic.get_rect(center=self.to_px(p)))


# ---------------------------------------------------------------- the modes
class Mode:
    """Shared parts: one table on the left, a side panel on the right, key hints at the bottom."""
    T = 560                                                        # table side, pixels
    size = (3 * PAD + T + 270, PAD + T + 48)

    def __init__(self, models, out):
        self.models, self.out = models, Path(out)
        self.view = View(PAD, PAD, self.T)
        self.target = None                                         # where the mouse last was, on the table
        self.frame = 0
        self.reset()

    def chase(self):
        """The action that moves the gripper towards the mouse, at full speed if it is far away."""
        if self.target is None:
            return torch.zeros(1, 2)
        return ((self.target - self.s[:, :2]) / world.SPEED).clamp(-1, 1)

    def draw(self, surf):
        surf.fill(PAPER)
        self.view.show(surf, world.render(self.s, size=self.view.size)[0])
        write(surf, self.hints, (PAD, self.size[1] - 34), 14, MUTED)

    def panel(self, surf, *items):
        """Fill the side panel from the top. An item is None (a line), (text, size, color[, mono]),
        or (label, value, color, dot color): a label on the left with a number on the right."""
        x, right, y = 2 * PAD + self.T, self.size[0] - PAD, PAD
        for it in items:
            if it is None:
                pygame.draw.line(surf, FAINT, (x, y + 4), (right, y + 4))
                y += 18
            elif isinstance(it[1], str):
                label, value, color, dot = it
                if dot:
                    surf.blit(disc(6, dot), (x, y + 3))
                write(surf, label, (x + (20 if dot else 0), y), 16, MUTED)
                write(surf, value, (right, y), 16, color, mono=True, right=True)
                y += 32
            else:
                for line in textwrap.wrap(it[0], int(2 * (right - x) / it[1])):      # a letter is about half as wide as tall
                    write(surf, line, (x, y), *it[1:])
                    y += int(1.35 * it[1])
                y += 8


class Drive(Mode):
    needs = ()
    hints = "mouse  move      S  start / stop recording      R  reset"
    rec = None                                                     # (states, actions) while recording

    def __init__(self, models, out):
        super().__init__(models, out)
        self.file = self.out / "my_demos.pt"
        self.demos = torch.load(self.file, weights_only=True) if self.file.exists() else dict(states=[], actions=[])

    def reset(self):
        self.s, self.a = world.reset(1, 3), torch.zeros(1, 2)

    def handle(self, e):
        if e.type == pygame.MOUSEMOTION:
            self.target = self.view.to_table(e.pos)
        elif e.type == pygame.KEYDOWN and e.key == pygame.K_s:
            self.rec = self.stop() if self.rec else ([self.s[0]], [])
        elif e.type == pygame.KEYDOWN and e.key == pygame.K_r:
            self.stop()                                            # a demo never spans two tables
            self.reset()

    def stop(self):
        """Finish the recording and append it to my_demos.pt."""
        if self.rec and self.rec[1]:
            self.demos["states"].append(torch.stack(self.rec[0]))  # (T+1, 8)
            self.demos["actions"].append(torch.stack(self.rec[1]))  # (T, 2)
            part = self.file.with_suffix(".part")                  # write aside, then swap in
            torch.save(self.demos, part)
            part.replace(self.file)
        self.rec = None

    def update(self):
        self.a = self.chase()
        self.s = world.step(self.s, self.a)
        if self.rec:
            self.rec[0].append(self.s[0])
            self.rec[1].append(self.a[0])

    def draw(self, surf):
        super().draw(surf)
        xy = self.s.reshape(-1, 2)
        self.panel(surf, ("state", 18, INK), ("gripper", vec(xy[0]), INK, RGB["agent"]),
                   *[(c, vec(xy[i + 1]), INK, RGB[c]) for i, c in enumerate(world.COLORS)], None,
                   ("action", 18, INK), ("velocity", vec(self.a[0]), BLUE, None), None,
                   ("demos", 18, INK), ("saved", str(len(self.demos["states"])), INK, None),
                   *([("recording", f"{len(self.rec[1])} steps", BAD, BAD)] if self.rec else []))


class Dream(Mode):
    needs = ("lewm", "lewm_decoder")
    T = 440
    size = (3 * PAD + 2 * T, 660)
    hints = "mouse  move      SPACE  sync dream to reality      R  reset"

    def __init__(self, models, out):
        super().__init__(models, out)
        self.view, self.right = View(PAD, 52, self.T), View(2 * PAD + self.T, 52, self.T)

    def reset(self):
        self.s = world.reset(1, 1)
        self.sync()

    def sync(self):
        """Let the model look at reality once. From here on it only hears the actions."""
        self.zs = [self.models["lewm"].encode(world.render(self.s))]      # imagined latents, each (1, latent)
        self.blocks, self.pending = [], []                         # action blocks; table steps not yet in a block
        self.errors = [0.0]
        self.picture = self.models["lewm_decoder"](self.zs[0])[0]

    def handle(self, e):
        if e.type == pygame.MOUSEMOTION:
            self.target = self.view.to_table(e.pos)
        elif e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
            self.sync()
        elif e.type == pygame.KEYDOWN and e.key == pygame.K_r:
            self.reset()

    def update(self):
        a = self.chase()
        self.s = world.step(self.s, a)
        self.pending.append(a)
        if len(self.pending) < SKIP:                               # 5 table steps = one model step
            return
        # previous latents + action blocks -> next latent: the same loop as LeWM.imagine, but live
        model = self.models["lewm"]
        self.blocks.append(torch.cat(self.pending, 1))             # 5 actions = 10 numbers
        self.pending = []
        h = model.history
        z = model.predict(torch.stack(self.zs[-h:], 1), torch.stack(self.blocks[-h:], 1))[:, -1]
        self.zs.append(z)
        self.picture = self.models["lewm_decoder"](z)[0]
        real = model.encode(world.render(self.s))                  # for the error only, never fed back
        self.errors.append((z - real).norm().item())

    def draw(self, surf):
        super().draw(surf)
        self.right.show(surf, self.picture)
        write(surf, "reality", (self.view.x, 20), 18)
        write(surf, "LeWM's dream", (self.right.x, 20), 18)
        y, edge = 52 + self.T + 22, self.size[0] - PAD
        write(surf, "latent error  ||z_imagined - z_real||", (PAD, y), 16, MUTED)
        write(surf, f"{self.errors[-1]:.2f}", (PAD, y + 24), 34, BLUE, mono=True)
        write(surf, f"{len(self.blocks)} model steps since it last looked", (PAD + self.T, y + 40), 14, MUTED, right=True)
        # the last 80 errors as a line; the scale grows if it has to
        e = self.errors[-80:]
        x0, w, h, top = self.right.x, self.T - 44, 66, max(4.0, *e)
        for value, line in ((top, y), (0.0, y + h)):
            pygame.draw.line(surf, FAINT, (x0, line), (x0 + w, line))
            write(surf, f"{value:.1f}", (edge, line - 8), 13, MUTED, mono=True, right=True)
        if len(e) > 1:
            pygame.draw.aalines(surf, BLUE, False, [(x0 + w * i / 79, y + h * (1 - v / top)) for i, v in enumerate(e)])


class Goal(Mode):
    needs = ("lewm",)
    hints = "drag  the two outlines to set a goal      ENTER  go      R  new table"
    H, REPLANS = 5, 20                                             # look up to 5 action blocks ahead
    CLOSE = 0.05                                                   # good enough, in table widths
    samples = 150

    def reset(self):
        starts, goals = goal_pairs(8, seed=int(torch.randint(10_000, (1,))))
        self.s, self.goal = starts[:1], goals[:1]
        self.held, self.replans = None, 0                          # held: 0 = gripper, 2 = block, while dragging
        self.halt("set a goal")
        self.look()

    def halt(self, status):
        self.running, self.status = False, status
        self.queue, self.warm = [], None

    def look(self):
        """Encode the table and the goal picture, and compare them the way the planner does."""
        self.z, self.zg = [self.models["lewm"].encode(world.render(s)) for s in (self.s, self.goal)]
        self.cost = ((self.z - self.zg) ** 2).sum().item()

    def gap(self, i):
        return (self.s - self.goal)[0, i:i + 2].norm().item()

    def handle(self, e):
        if e.type == pygame.KEYDOWN and e.key == pygame.K_r:
            self.reset()
        elif e.type == pygame.KEYDOWN and e.key in ENTER and not self.running:
            self.halt("planning")
            self.running, self.held, self.replans = True, None, 0
        elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
            p = self.view.to_table(e.pos)
            near, i = min(((p - self.goal[0, i:i + 2]).norm().item() / r, i) for i, r in ((0, world.R_AGENT), (2, world.R_BLOCK)))
            if near < 1.2:
                self.held = i
                self.halt("set a goal")
        elif e.type == pygame.MOUSEMOTION and self.held is not None:
            goal = self.goal.clone()
            goal[0, self.held:self.held + 2] = self.view.to_table(e.pos)
            self.goal = world.step(goal, torch.zeros(1, 2))        # physics keeps the goal possible: no overlaps
            self.look()
        elif e.type == pygame.MOUSEBUTTONUP:
            self.held = None

    def plan(self):
        """Search for actions whose imagined ending looks like the goal. Run the first block of 5, then plan again.

        Look 5 blocks ahead, then 4, 3, 2, 1, then 5 again. Always looking 5 ahead would let the robot
        put off arriving forever.
        """
        t = time.time()
        ahead = self.H - self.replans % self.H
        best = cem(latent_cost(self.models["lewm"], self.z, self.zg, ahead), ahead * SKIP * 2,
                   samples=self.samples, iters=6, init=self.warm, dev=DEV)
        self.queue = list(best.reshape(-1, 1, 2)[:SKIP])
        self.warm = best[:, SKIP * 2:] if ahead > 1 else None      # the rest of this plan is the next first guess
        self.replans += 1
        if time.time() - t > 0.3:                                  # slow machine: search less, stay responsive
            self.samples = max(60, int(self.samples * 0.7))

    def update(self):
        self.frame += 1
        if not self.running or self.frame % 2:                     # half speed, easier to watch
            return
        if not self.queue:
            if max(self.gap(0), self.gap(2)) < self.CLOSE:
                return self.halt("reached")
            if self.replans == self.REPLANS:
                return self.halt("gave up")
            self.plan()
        self.s = world.step(self.s, self.queue.pop(0))
        self.look()

    def draw(self, surf):
        super().draw(surf)
        self.view.outline(surf, self.goal[0, 2:4], world.R_BLOCK, RGB["red"])
        self.view.outline(surf, self.goal[0, :2], world.R_AGENT, RGB["agent"])
        self.panel(surf, (self.status, 22, {"reached": GOOD, "gave up": BAD}.get(self.status, INK)), None,
                   ("latent cost  ||z - z_goal||^2", 16, MUTED), (f"{self.cost:.2f}", 34, BLUE, True), None,
                   ("distance to goal", 18, INK), ("block", f"{self.gap(2):.2f}", INK, RGB["red"]),
                   ("gripper", f"{self.gap(0):.2f}", INK, RGB["agent"]), None,
                   ("plans made", f"{self.replans} / {self.REPLANS}", INK, None))


KNOWN = {world.sentence(k, v): k for k in range(len(world.TASKS)) for v in range(5)}      # sentence -> task number


class Talk(Mode):
    needs = ("vla",)
    size = (Mode.size[0], Mode.size[1] + 64)
    hints = "ENTER  go      TAB  new table"
    EXECUTE, LIMIT = 8, 120                                        # actions used per chunk of 16; steps before giving up
    text = ""

    def reset(self):
        self.s = world.reset(1, 3)
        self.said, self.error, self.status, self.running = "", "", "", False

    def handle(self, e):
        if e.type != pygame.KEYDOWN:
            return
        if e.key == pygame.K_TAB:
            self.reset()
        elif e.key in ENTER:
            if self.text.strip():
                self.say(self.text.strip())
        elif e.key == pygame.K_BACKSPACE:
            self.text = self.text[:-1]
        elif e.unicode.isprintable() and len(self.text) < 42:
            self.text += e.unicode

    def say(self, text):
        self.running, self.error = False, ""
        try:
            self.words = world.tokenize(text)[None]
        except ValueError as err:
            self.error = str(err)                                  # the text stays in the box, to be fixed
            return
        self.said, self.text, self.task = text, "", KNOWN.get(" ".join(text.lower().replace(".", "").split()))
        self.queue, self.steps, self.running = [], 0, True
        self.status = "acting" if self.task is None else "not done yet"

    def update(self):
        self.frame += 1
        if not self.running or self.frame % 2:                     # half speed, easier to watch
            return
        if self.task is not None and world.done(self.s, torch.tensor([self.task])):
            self.status, self.running = "done", False
        elif self.steps == self.LIMIT:
            self.status, self.running = "stopped" if self.task is None else "not done", False
        else:
            if not self.queue:                                     # look: picture + words + gripper -> 16 actions
                chunk = self.models["vla"].act(world.render(self.s), self.words, self.s[:, :2] * 2 - 1)
                self.queue = list(chunk[0, :self.EXECUTE, None])
            self.s = world.step(self.s, self.queue.pop(0))
            self.steps += 1

    def draw(self, surf):
        super().draw(surf)
        if self.error:
            self.panel(surf, (self.error, 16, BAD))
        elif self.said:
            self.panel(surf, ("sentence", 16, MUTED), (self.said, 22, INK), None,
                       (self.status, 22, {"done": GOOD, "not done": BAD}.get(self.status, INK)),
                       ("steps", f"{self.steps} / {self.LIMIT}", INK, None),
                       *([("not one of the 15 trained tasks", 16, MUTED)] if self.task is None else []))
        box = pygame.Rect(PAD, PAD + self.T + 16, self.size[0] - 2 * PAD, 44)
        pygame.draw.rect(surf, BLUE, box, 2, border_radius=8)
        write(surf, self.text or " push the red block left", (box.x + 14, box.y + 10), 20, INK if self.text else (170, 170, 170))
        if time.time() % 1 < 0.6:                                  # blinking cursor
            x = box.x + 15 + font(20).size(self.text)[0]
            pygame.draw.line(surf, INK, (x, box.y + 11), (x, box.y + 33), 2)


MODES = dict(drive=Drive, dream=Dream, goal=Goal, talk=Talk)


# ---------------------------------------------------------------- running
def get_models(names, untrained_ok=False):
    """Load the checkpoints a mode needs. A missing one stops the program and shows the command that makes it."""
    blank = dict(lewm=LeWM, lewm_decoder=Decoder, vla=lambda: TinyVLA(len(world.WORDS)))
    models = {}
    for name in names:
        try:
            models[name] = load(name, blank[name](), DEV)[0]
        except Exception as err:                                   # missing, half-written, or an old shape
            problem = "could not be read: " + type(err).__name__ if (CKPT / f"{name}.pt").exists() else "is missing"
            if not untrained_ok:
                sys.exit(f"\ncheckpoints/{name}.pt {problem}. Train it first:\n\n    uv run python -m wm.train {name.split('_')[0]}\n")
            print(f"  {name}.pt {problem}, using an untrained model")
            models[name] = blank[name]().to(DEV).eval()
    return models


def run(name):
    models = get_models(MODES[name].needs)                         # before opening a window
    pygame.init()
    if name == "talk":
        pygame.key.set_repeat(350, 35)                             # so that holding backspace works
    mode = MODES[name](models, Path(__file__).resolve().parent)
    screen = pygame.display.set_mode(mode.size)
    pygame.display.set_caption(f"robot: {name}")
    clock, alive = pygame.time.Clock(), True
    while alive:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                alive = False
            else:
                mode.handle(e)
        mode.update()
        mode.draw(screen)
        pygame.display.flip()
        clock.tick(FPS)
    if name == "drive":
        mode.stop()                                                # quitting also keeps the demo
    pygame.quit()


def script(name, mode, i):
    """The pretend user of the self-test: which events happen on frame i?"""
    key = lambda k, char="": pygame.event.Event(pygame.KEYDOWN, key=k, unicode=char)
    mouse = lambda kind, p: pygame.event.Event(kind, pos=mode.view.to_px(p), button=1)
    typed = lambda text: [key(0, c) for c in text] + [key(pygame.K_RETURN, "\r")]
    if name in ("drive", "dream"):                                 # chase the red block; record / re-sync on the way
        keys = {5: pygame.K_s, 45: pygame.K_s, 50: pygame.K_s} if name == "drive" else {20: pygame.K_SPACE}
        return [mouse(pygame.MOUSEMOTION, mode.s[0, 2:4])] + ([key(keys[i])] if i in keys else [])
    if name == "goal":                                             # drag the block outline, then go
        p = mode.goal[0, 2:4]
        return {2: [mouse(pygame.MOUSEBUTTONDOWN, p)], 3: [mouse(pygame.MOUSEMOTION, (p + 0.5) / 2)],
                4: [mouse(pygame.MOUSEBUTTONUP, p)], 6: typed("")}.get(i, [])
    if i == 5:                                                     # fix the sentence after the error message
        assert "fetch" in mode.error, "an unknown word should show an error"
        return [key(pygame.K_BACKSPACE)] * 19 + typed("touch the red block")
    return typed("fetch the red block") if i == 1 else []


def selftest(names, out, frames=60):
    """Run the modes without a window, with scripted events, and save what they look like."""
    out = Path(out or tempfile.mkdtemp(prefix="play_"))
    out.mkdir(parents=True, exist_ok=True)
    pygame.init()
    torch.manual_seed(0)
    for name in names:
        print(name)
        mode = MODES[name](get_models(MODES[name].needs, untrained_ok=True), out)
        screen, slowest = pygame.display.set_mode(mode.size), 0
        for i in range(frames):
            t = time.time()
            for e in script(name, mode, i):
                mode.handle(e)
            mode.update()
            mode.draw(screen)
            slowest = max(slowest, time.time() - t)
        pygame.image.save(screen, str(out / f"{name}.png"))
        if name == "drive":                                        # replaying a saved demo must give the same states
            S, A = [torch.load(mode.file, weights_only=True)[k][-1] for k in ("states", "actions")]
            assert torch.allclose(world.rollout(S[:1], A[None])[0], S, atol=1e-5)
        print(f"  {frames} frames, slowest {1000 * slowest:.0f} ms, saved {out / name}.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Play with the robot.")
    ap.add_argument("mode", nargs="?", choices=list(MODES))
    ap.add_argument("--selftest", action="store_true", help="run without a window and save a PNG per mode")
    ap.add_argument("--out", help="where --selftest saves its PNGs (default: a temp folder)")
    args = ap.parse_args()
    if not args.mode and not args.selftest:
        ap.error("pick a mode: " + ", ".join(MODES))
    torch.set_grad_enabled(False)
    if args.selftest:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        selftest([args.mode] if args.mode else list(MODES), args.out)
    else:
        run(args.mode)
