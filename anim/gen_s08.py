"""Data for s08_surprise.py: experiment 2 of notebook 08, the film the notebook shows (number 7) with its teleport."""
import torch

from make_data import save


def make():
    from wm import world
    from wm.nets import LeWM
    from wm.train import load

    dev = world.device()
    torch.manual_seed(0)
    model, _ = load("lewm", LeWM())

    F_, A_ = world.play_data(300, T=40, seed=777)                   # the notebook's 300 films of ordinary play
    frames = F_[:, ::5].to(dev); acts = A_.reshape(300, 8, 10).to(dev)           # 9 frames, 8 action blocks
    normal = world.render(frames)
    jumped = frames.clone(); jumped[:, 4:, 2:4] = world.reset(300, 1, seed=5).to(dev)[:, None, 2:4]
    teleport = world.render(jumped)
    paint = normal.clone(); paint[:, 4:] = world.render(frames[:, 4:], colors=["blue"])

    @torch.no_grad()
    def surprise(pics, keep=None):
        z = model.encode(pics); out = []
        for t in range(1, 9):
            lo = max(0, t - 3)
            pred = model.predict(z[:, lo:t], acts[:, lo:t])[:, -1]
            if keep is not None:
                keep.append(pred.cpu())
            out.append(((pred - z[:, t]) ** 2).mean(-1))
        return torch.stack(out, 1).cpu(), z.cpu()

    expected = []
    curves = {"normal": surprise(normal)[0], "paint": surprise(paint)[0]}
    curves["teleport"], seen = surprise(teleport, expected)
    expected = torch.stack(expected, 1)                             # (300, 8, 64): what LeWM expected at steps 5..40

    k = 7                                                           # the film in the notebook's filmstrip
    save("s08", states=F_[k], block_after=jumped[k, 4, 2:4].cpu(), seen=seen[k], expected=expected[k],
         surprise=curves["teleport"][k], surprise_normal=curves["normal"][k],
         mean_normal=curves["normal"].mean(0), mean_teleport=curves["teleport"].mean(0))
    base = curves["normal"][:, 3].mean()
    for n in ("teleport", "paint"):
        print(f"{n}: {curves[n][:, 3].mean() / base:.0f} times the normal surprise at step 20, "
              f"{curves[n][:, 4:].mean() / curves['normal'][:, 4:].mean():.0f} times afterwards")
    print("(the lecture says teleport 170 and 4, paint 416 and 93)")
    print("film 7, surprise at steps 5..40:", [round(v, 4) for v in curves["teleport"][k].tolist()])
    print("film 7 left alone:              ", [round(v, 4) for v in curves["normal"][k].tolist()])
    print("all 300 films, teleport:        ", [round(v, 4) for v in curves["teleport"].mean(0).tolist()])
