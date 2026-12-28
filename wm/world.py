"""The tabletop: a round gripper pushing round blocks on a 1 x 1 table.

Everything is batched torch code. A state is one row of numbers,

    [agent_x, agent_y, block0_x, block0_y, block1_x, ...]

and an action is a 2-D velocity command, each entry in [-1, 1].
The models never see the state. They see `render(state)`, a 64 x 64 image.
"""
import math
import torch

R_AGENT = 0.060      # gripper radius, in table widths
R_BLOCK = 0.085      # block radius
SPEED = 0.035        # how far the gripper moves in one step at full speed
SIZE = 64            # image side, pixels
COLORS = ["red", "green", "blue"]
DIRECTIONS = {"left": (-1., 0.), "right": (1., 0.), "up": (0., 1.), "down": (0., -1.)}

_RGB = {"table": (0.957, 0.949, 0.933), "agent": (0.16, 0.17, 0.20),
        "red": (0.925, 0.275, 0.278), "green": (0.0, 0.60, 0.20), "blue": (0.145, 0.49, 0.878)}


def device():
    """Best device on this machine: Apple GPU, NVIDIA GPU, or CPU."""
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def n_blocks(state):
    return (state.shape[-1] - 2) // 2


# ---------------------------------------------------------------- physics
def step(state, action):
    """Advance the table by one step. state (B, 2+2K), action (B, 2) -> new state."""
    K = n_blocks(state)
    agent = state[:, :2]
    blocks = state[:, 2:].reshape(-1, K, 2)
    move = action.clamp(-1, 1) * SPEED
    for _ in range(2):                                  # two half-steps, for accuracy
        agent = (agent + move / 2).clamp(R_AGENT, 1 - R_AGENT)
        # 1. the gripper shoves any block it overlaps, straight out along the contact line
        blocks = blocks + _overlap(blocks - agent[:, None], R_AGENT + R_BLOCK)
        # 2. blocks shove each other
        if K > 1:
            for _ in range(2):
                diff = blocks[:, :, None] - blocks[:, None, :]          # (B, K, K, 2)
                push = _overlap(diff, 2 * R_BLOCK)
                eye = torch.eye(K, device=state.device)[None, :, :, None]
                blocks = blocks + 0.5 * (push * (1 - eye)).sum(2)
        # 3. walls stop blocks, and a stuck block stops the gripper
        blocks = blocks.clamp(R_BLOCK, 1 - R_BLOCK)
        agent = agent + _overlap(agent[:, None] - blocks, R_AGENT + R_BLOCK).sum(1)
        agent = agent.clamp(R_AGENT, 1 - R_AGENT)
    return torch.cat([agent, blocks.reshape(-1, 2 * K)], -1)


def _overlap(diff, min_dist):
    """Displacement that separates two discs whose centres differ by `diff`."""
    dist = diff.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return diff / dist * (min_dist - dist).clamp_min(0)


def rollout(state, actions):
    """actions (B, T, 2) -> states (B, T+1, S), including the start."""
    out = [state]
    for t in range(actions.shape[1]):
        out.append(step(out[-1], actions[:, t]))
    return torch.stack(out, 1)


def reset(B, K=1, seed=None, dev="cpu", margin=0.24):
    """Random tables with no overlaps."""
    g = torch.Generator().manual_seed(seed if seed is not None else torch.seed() % 2**31)
    agent = torch.rand(B, 2, generator=g) * 0.84 + 0.08
    blocks = torch.rand(B, K, 2, generator=g) * (1 - 2 * margin) + margin
    for _ in range(200):                                # resample whatever still overlaps
        pts = torch.cat([agent[:, None], blocks], 1)
        d = torch.cdist(pts, pts) + 9 * torch.eye(K + 1)
        bad = (d < 2 * R_BLOCK + 0.03).flatten(1).any(1)
        if not bad.any():
            break
        n = int(bad.sum())
        agent[bad] = torch.rand(n, 2, generator=g) * 0.84 + 0.08
        blocks[bad] = torch.rand(n, K, 2, generator=g) * (1 - 2 * margin) + margin
    return torch.cat([agent, blocks.reshape(B, -1)], -1).to(dev)


# ---------------------------------------------------------------- camera
_grid = {}


def render(state, size=SIZE, colors=None):
    """state (..., 2+2K) -> image (..., 3, size, size), floats in [0, 1]. Red is block 0."""
    lead = state.shape[:-1]
    s = state.reshape(-1, state.shape[-1])
    key = (size, str(s.device))
    if key not in _grid:
        c = (torch.arange(size, device=s.device) + 0.5) / size
        yy, xx = torch.meshgrid(1 - c, c, indexing="ij")           # y points up
        _grid[key] = torch.stack([xx, yy], -1)
    grid = _grid[key]
    img = torch.tensor(_RGB["table"], device=s.device).view(1, 3, 1, 1).expand(len(s), 3, size, size)
    names = colors or COLORS[:n_blocks(s)]
    discs = [(s[:, 2 + 2 * k:4 + 2 * k], R_BLOCK, _RGB[names[k]]) for k in range(len(names))]
    discs.append((s[:, :2], R_AGENT, _RGB["agent"]))
    for centre, r, rgb in discs:
        dist = (grid[None] - centre[:, None, None]).norm(dim=-1)
        cover = ((r - dist) * size + 0.5).clamp(0, 1)[:, None]     # soft edge, one pixel wide
        img = img * (1 - cover) + cover * torch.tensor(rgb, device=s.device).view(1, 3, 1, 1)
    return img.reshape(*lead, 3, size, size)


# ---------------------------------------------------------------- scripted expert
def push_expert(state, block, direction, spin):
    """A hand-written controller: walk around the block until behind it, then push.

    block (B,) index, direction (B, 2) unit vector, spin (B,) +1/-1 = which way round to walk.
    """
    B = len(state)
    idx = torch.arange(B, device=state.device)
    a = state[:, :2]
    b = state[:, 2:].reshape(B, -1, 2)[idx, block]
    rel = a - b
    dist = rel.norm(dim=-1)
    here = torch.atan2(rel[:, 1], rel[:, 0])
    want = torch.atan2(-direction[:, 1], -direction[:, 0])
    gap = torch.remainder(want - here + math.pi, 2 * math.pi) - math.pi      # signed, (-pi, pi]
    behind = gap.abs() < 0.45

    # walking round: aim for a point a bit further along the circle around the block
    way = torch.where(gap.abs() > 2.2, spin, gap.sign())                    # nearly opposite: either way works
    turn = way * gap.abs().clamp(max=0.7)
    orbit = R_AGENT + R_BLOCK + 0.035
    radius = torch.where(dist > orbit + 0.12, torch.full_like(dist, orbit + 0.02), torch.full_like(dist, orbit))
    ang = here + turn
    around = b + radius[:, None] * torch.stack([ang.cos(), ang.sin()], -1)
    v_around = (around - a) / SPEED

    # pushing: go forward, and slide sideways to stay centred behind the block
    side = torch.stack([-direction[:, 1], direction[:, 0]], -1)
    lateral = (rel * side).sum(-1, keepdim=True)
    v_push = direction * 0.9 - side * lateral / SPEED * 0.8
    v = torch.where(behind[:, None], v_push, v_around)
    return v / v.abs().amax(-1, keepdim=True).clamp_min(1)


def touch_expert(state, block):
    B = len(state)
    b = state[:, 2:].reshape(B, -1, 2)[torch.arange(B, device=state.device), block]
    v = (b - state[:, :2]) / SPEED
    return v / v.abs().amax(-1, keepdim=True).clamp_min(1)


# ---------------------------------------------------------------- data for world models
def play_data(n_episodes, T=60, K=1, seed=0, noise=0.5):
    """Undirected play: shove a random block in a random direction, change your mind, add noise.

    No goals, no rewards, no labels. Returns states (N, T+1, S) and actions (N, T, 2).
    """
    g = torch.Generator().manual_seed(seed)
    s = reset(n_episodes, K, seed=seed)
    states, actions = [s], []
    wander = torch.zeros(n_episodes, 2)
    for t in range(T):
        if t % 20 == 0:
            block = torch.randint(K, (n_episodes,), generator=g)
            ang = torch.rand(n_episodes, generator=g) * 2 * math.pi
            direction = torch.stack([ang.cos(), ang.sin()], -1)
            spin = torch.randint(2, (n_episodes,), generator=g) * 2. - 1
            lazy = torch.rand(n_episodes, generator=g) < 0.35          # these ones just wander
        wander = 0.85 * wander + 0.5 * torch.randn(n_episodes, 2, generator=g)
        a = push_expert(s, block, direction, spin)
        a = torch.where(lazy[:, None], wander, a + noise * wander).clamp(-1, 1)
        s = step(s, a)
        states.append(s)
        actions.append(a)
    return torch.stack(states, 1), torch.stack(actions, 1)


# ---------------------------------------------------------------- language tasks for VLAs
TEMPLATES = {
    "push": ["push the {c} block {d}", "move the {c} block {d}", "slide {c} {d}",
             "push {c} to the {d}", "shove the {c} one {d}"],
    "touch": ["touch the {c} block", "go to {c}", "reach the {c} one"],
}
WORDS = ["<pad>"] + sorted({w for ts in TEMPLATES.values() for t in ts for w in t.split() if "{" not in w}
                           | set(COLORS) | set(DIRECTIONS))
MAX_WORDS = 8
# 15 tasks: 0-11 are push (colour, direction); 12-14 are touch (colour)
TASKS = [("push", c, d) for c in COLORS for d in DIRECTIONS] + [("touch", c, None) for c in COLORS]
EDGE = 0.22          # a push counts as done when the block centre is this close to the wall


def sentence(task, variant=0):
    verb, c, d = TASKS[task]
    ts = TEMPLATES[verb]
    return ts[variant % len(ts)].format(c=c, d=d)


def tokenize(text):
    """Words -> integer ids. Unknown words raise a readable error."""
    ids = []
    for w in text.lower().replace(".", "").split():
        if w not in WORDS:
            raise ValueError(f"'{w}' is not in this robot's {len(WORDS) - 1}-word vocabulary: {' '.join(WORDS[1:])}")
        ids.append(WORDS.index(w))
    if len(ids) > MAX_WORDS:
        raise ValueError(f"at most {MAX_WORDS} words")
    return torch.tensor(ids + [0] * (MAX_WORDS - len(ids)))


def done(state, task, edge=EDGE):
    """Which rows have finished their task? task: (B,) long."""
    B = len(state)
    task = task.to(state.device)
    push = task < 12
    c = torch.where(push, task // 4, task - 12)
    b = state[:, 2:].reshape(B, -1, 2)[torch.arange(B, device=state.device), c]
    touching = (b - state[:, :2]).norm(dim=-1) < R_AGENT + R_BLOCK + 0.02
    d = task % 4
    pushed = torch.stack([b[:, 0] < edge, b[:, 0] > 1 - edge, b[:, 1] > 1 - edge, b[:, 1] < edge], -1)
    pushed = pushed[torch.arange(B, device=state.device), d]
    return torch.where(push, pushed, touching)


def task_expert(state, task, spin):
    dirs = torch.tensor(list(DIRECTIONS.values()), device=state.device)
    push = task < 12
    c = torch.where(push, task // 4, task - 12)
    a_push = push_expert(state, c, dirs[task % 4], spin)
    return torch.where(push[:, None], a_push, touch_expert(state, c))


def demos(n, T=60, seed=0, tasks=None, noise=0.25, stop_edge=0.13, idle=4):
    """Expert demonstrations with language labels.

    Executed actions are perturbed, recorded labels are the clean expert action, so the
    data also shows how to recover from small mistakes.

    stop_edge: the expert pushes until the block is this close to the wall, well past the line
    at which a push counts (EDGE). idle: how many steps of standing still to keep at the end.
    Notebook 11 shows what happens if you get these two wrong.

    Returns dict(states (N,T+1,S), actions (N,T,2), task (N,), length (N,)).
    """
    g = torch.Generator().manual_seed(seed)
    tasks = torch.arange(len(TASKS)) if tasks is None else torch.as_tensor(tasks)
    task = tasks[torch.randint(len(tasks), (n,), generator=g)]
    s = reset(n, 3, seed=seed)
    spin = torch.randint(2, (n,), generator=g) * 2. - 1
    S, A = [s], []
    finished = torch.zeros(n, dtype=torch.bool)
    length = torch.zeros(n, dtype=torch.long)
    wobble = torch.zeros(n, 2)
    for _ in range(T):
        a = task_expert(s, task, spin)
        finished |= done(s, task, stop_edge)
        a = torch.where(finished[:, None], torch.zeros_like(a), a)      # done: stop moving
        length += ~finished
        wobble = 0.8 * wobble + 0.6 * torch.randn(n, 2, generator=g)
        s = step(s, torch.where(finished[:, None], a, a + noise * wobble))
        S.append(s)
        A.append(a)
    return dict(states=torch.stack(S, 1), actions=torch.stack(A, 1), task=task, length=(length + idle).clamp(max=T))
