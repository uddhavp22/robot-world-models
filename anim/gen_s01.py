"""Data for s01_feedback.py: the cart from notebook 01 under u = kp e and under u = kp e - kd v."""
import numpy as np

from make_data import save


def make():
    """The notebook's simulate(), run with its 'second try' P(20) and its 'third try' PD(20, 9)."""
    DT = 0.02                                   # 50 decisions per second

    def simulate(controller, mass=1.0, push=0.0, delay=0, T=4.0, x0=0.0):
        """controller(position, velocity, t) -> force. Returns times, positions, velocities, forces."""
        x, v, log, seen = x0, 0.0, [], []
        for i in range(int(T / DT)):
            seen.append((x, v))
            xs, vs = seen[max(0, i - delay)]                   # what the controller sees may be old
            u = float(np.clip(controller(xs, vs, i * DT), -20, 20))
            log.append((i * DT, x, v, u))
            v += (u + push) / mass * DT                        # Newton: acceleration = force / mass
            x += v * DT
        return np.array(log).T

    P = lambda kp: (lambda x, v, t: kp * (1 - x))
    PD = lambda kp, kd: (lambda x, v, t: kp * (1 - x) - kd * v)

    KP, KD = 20.0, 9.0
    p, pd = simulate(P(KP)), simulate(PD(KP, KD))               # rows: t, x, v, u
    save("s01", p=p, pd=pd, kp=KP, kd=KD, dt=DT)
    print(f"kp = 20 alone: the cart turns around at {p[1].max():.2f} and comes back to {p[1, 60:].min():.2f}"
          "  (the lecture says 2 and 0)")
    print(f"kp = 20, kd = 1: overshoots to {simulate(PD(20, 1))[1].max():.2f}  (the lecture says 1.70)")
    print(f"kp = 20, kd = 9: highest point {pd[1].max():.3f}, ends at {pd[1, -1]:.3f};"
          f"  critical kd = {2 * np.sqrt(1.0 * KP):.2f}  (the lecture says 8.94)")
    print("first crossing of the target with kp alone at t =", p[0][np.argmax(p[1] >= 1)],
          " speed there", round(float(p[2][np.argmax(p[1] >= 1)]), 2), " |u| max", np.abs(p[3]).max(), np.abs(pd[3]).max())
    print("kd*v max", (KD * pd[2]).max(), "u min", pd[3].min(), "u crosses zero at t =", pd[0][np.argmax(pd[3] < 0)])
