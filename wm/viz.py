"""Plot style, GIFs and filmstrips for the notebooks."""
import io
import numpy as np
import matplotlib.pyplot as plt
import torch
from . import world

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, MUTED, FAINT = "#191919", "#666666", "#dddddd"


def style():
    """Call once at the top of a notebook."""
    plt.rcParams.update({
        "figure.dpi": 110, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb",
        "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titlecolor": INK, "axes.labelsize": 10,
        "axes.grid": True, "grid.color": "#eeeeee", "grid.linewidth": 0.8, "axes.axisbelow": True,
        "lines.linewidth": 2, "legend.frameon": False, "legend.fontsize": 9,
        "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED])})


def to_np(img):
    """(3, H, W) float tensor -> (H, W, 3) uint8"""
    return (img.detach().float().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def gif(frames, fps=15, width=None):
    """List of uint8 images -> an inline looping GIF, saved inside the notebook."""
    import imageio.v2 as iio
    from IPython.display import Image
    buf = io.BytesIO()
    iio.mimsave(buf, list(frames), format="GIF", duration=1000 / fps, loop=0)
    return Image(data=buf.getvalue(), format="gif", width=width)


def fig_to_np(fig):
    fig.canvas.draw()
    out = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return out


def table_gif(paths, size=140, cols=4, fps=15, hold=8, ghost=None, every=1):
    """Several runs side by side. paths (N, T, S). ghost (N, S): goal, drawn faintly underneath."""
    paths = paths.detach().cpu()
    N, T, _ = paths.shape
    img = world.render(paths[:, ::every], size=size)
    if ghost is not None:
        g = world.render(ghost.detach().cpu(), size=size)[:, None]
        blank = world.render(torch.full((1, paths.shape[-1]), -5.), size=size)[None]
        img = torch.where((img - blank).abs().sum(2, keepdim=True) > 0.05, img, 0.35 * g + 0.65 * blank)
    cols = min(cols, N)
    frames = []
    for t in range(img.shape[1]):
        tiles = [np.pad(to_np(img[n, t]), ((3, 3), (3, 3), (0, 0)), constant_values=255) for n in range(N)]
        while len(tiles) % cols:
            tiles.append(np.full_like(tiles[0], 255))
        frames.append(np.concatenate([np.concatenate(tiles[i:i + cols], 1) for i in range(0, len(tiles), cols)], 0))
    return gif(frames + [frames[-1]] * hold, fps)


def strip(rows, labels=None, size=1.15, titles=None):
    """Grid of images. rows: list of (T, 3, H, W) tensors, one per row."""
    R, C = len(rows), max(len(r) for r in rows)
    fig, ax = plt.subplots(R, C, figsize=(C * size, R * size * 1.08), squeeze=False)
    for i in range(R):
        for j in range(C):
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([]); ax[i, j].grid(False)
            for s in ax[i, j].spines.values():
                s.set_visible(False)
            if j < len(rows[i]):
                ax[i, j].imshow(to_np(rows[i][j]))
            if i == 0 and titles:
                ax[i, j].set_title(titles[j], fontsize=9, color=MUTED, loc="center")
        if labels:
            ax[i, 0].set_ylabel(labels[i], rotation=0, ha="right", va="center", fontsize=9, color=INK, labelpad=8)
    fig.subplots_adjust(wspace=0.05, hspace=0.06)
    plt.show()


def bars(names, values, title="", fmt="{:.0%}", lim=None, highlight=None, counts=None):
    """Horizontal bars with the number written at the end. One colour; the highlighted bar is darker."""
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(names) + 0.6))
    y = np.arange(len(names))[::-1]
    for i, v in enumerate(values):
        ax.barh(y[i], v, height=0.58, color=BLUE if highlight is None or i in np.atleast_1d(highlight) else "#b6d5f8")
        txt = fmt.format(v) + (f"   ({counts[i]})" if counts else "")
        ax.text(v, y[i], "  " + txt, va="center", fontsize=10, color=INK)
    ax.set_yticks(y, names, color=INK)
    ax.set_xticks([]); ax.grid(False)
    for s in ("bottom", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlim(0, (lim or max(max(values), 1e-9)) * 1.18)
    ax.set_title(title)
    plt.show()
