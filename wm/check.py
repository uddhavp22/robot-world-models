"""Auto-checks for the "Your turn" cells. They never crash the notebook: they tell you what is off."""
import math
import torch


def _run(name, fn):
    try:
        msg = fn()
    except NotImplementedError:
        print(f"[ ] {name}: not written yet. Replace `raise NotImplementedError` and run again.")
        return
    except Exception as e:                                          # noqa: BLE001 - shown to the learner
        print(f"[x] {name}: your code raised {type(e).__name__}: {e}")
        return
    print(f"[ok] {name}: correct." if msg is None else f"[x] {name}: {msg}")


def close(name, fn, cases, tol=1e-4):
    """cases: list of (args, expected). Compares fn(*args) with expected."""
    def go():
        for args, want in cases:
            got = torch.as_tensor(fn(*args), dtype=torch.float32)
            want = torch.as_tensor(want, dtype=torch.float32)
            if got.shape != want.shape:
                return f"expected shape {tuple(want.shape)}, got {tuple(got.shape)}"
            if not torch.allclose(got, want, atol=tol, rtol=tol):
                g, w = got.flatten(), want.flatten()
                i = (g - w).abs().argmax()
                return f"expected {w[i]:+.4f}, got {g[i]:+.4f} (worst entry)"
    _run(name, go)


def that(name, fn):
    """fn() returns None when happy, or a hint string."""
    _run(name, fn)
