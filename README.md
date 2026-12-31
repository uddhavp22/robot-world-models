# Robot world models: control, LeWM and VLAs at toy size

I thought world models and VLAs were interesting, so I made these notebooks to learn them in the simplest possible way. Compute is hard to get, and it's hard to train these models at a meaningful scale, which is a big reason everything here is small enough to run on a laptop.

You don't need a robot or a cloud GPU. The run times below are from an M3 Pro MacBook. The lectures can also be read as a website at [uddhavp22.github.io/robot-world-models](https://uddhavp22.github.io/robot-world-models/).

## Setup

```bash
uv run jupyter lab notebooks
```

Run that inside this folder. `uv` sets up the environment the first time, so there's nothing else to install. Then open `00_the_loop.ipynb` and go in order. Every notebook is saved with its outputs, so you can also read without running anything.

In VS Code, open the folder and choose `.venv` as the kernel.

## Lectures

| | what it covers | minutes to run |
|---|---|---|
| **Control** | | |
| [00 The control loop](notebooks/00_the_loop.ipynb) | states, observations, actions, open-loop and closed-loop control | 1 |
| [01 Feedback control](notebooks/01_feedback_control.ipynb) | PD control of a cart: gains, critical damping, steady-state error, delay | 1 |
| [02 Planning with a model](notebooks/02_planning.ipynb) | random shooting, CEM and MPC on a pendulum swing-up, then LQR | 1 |
| **World models** | | |
| [03 Learning the dynamics](notebooks/03_learned_dynamics.ipynb) | a dynamics model fit to data, rollout error, data coverage | 1 |
| [04 JEPA and representation collapse](notebooks/04_from_pixels.ipynb) | pixel loss, prediction in latent space, collapse | 2 |
| [05 SIGReg](notebooks/05_sigreg.ipynb) | the Epps-Pulley statistic and random projections | 1 |
| **LeWM** | | |
| [06 LeWM: design and training](notebooks/06_lewm_from_scratch.ipynb) | frame skip, projector, action conditioning, step-wise SIGReg, and a small LeWM trained | 1 |
| [07 Planning in latent space](notebooks/07_planning_with_lewm.ipynb) | reaching a goal image with CEM on LeWM's rollouts | 4 |
| [08 Probing the world model](notebooks/08_what_does_it_know.ipynb) | linear probes, surprise, temporal straightening, reliability of the cost | 2 |
| **VLAs** | | |
| [09 Imitation learning](notebooks/09_imitation.ipynb) | behavior cloning, compounding error, DAgger, action chunks | 3 |
| [10 Flow matching](notebooks/10_flow_matching.ipynb) | multimodal actions, flow matching, action tokens | 1 |
| [11 A tiny VLA](notebooks/11_tiny_vla.ipynb) | a 5.4-million-parameter VLA: tokens, prefix network, action expert, ablations | 2 |
| [12 World model vs. VLA](notebooks/12_world_model_vs_vla.ipynb) | LeWM planning and the VLA on the same tables, alone and combined | 8 |

Lectures 00 to 11 end with exercises, most of which are code that checks itself, with the answers folded away underneath. Lecture 12 ends with a list of projects.

The shortest path to LeWM is 00, 02, 03, 04, 05, 06, 07, and the shortest path to the VLA is 00, 09, 10, 11.

## Live demos

Four demos open in a window:

```bash
uv run python play.py drive
```

```bash
uv run python play.py dream
```

```bash
uv run python play.py goal
```

```bash
uv run python play.py talk
```

- **drive**: the gripper follows your mouse. **S** records your own demonstrations to `my_demos.pt`.
- **dream**: the real table on the left and LeWM's rollout on the right. LeWM is only given the first frame, so try to make it lose track.
- **goal**: drag the outlines, press Enter, and LeWM plans its way there.
- **talk**: type "push the green block left".

## Website

The website version of the lectures is in `site/`, and that is what gets published at the link above. To look at it locally:

```bash
uv run python -m http.server 8811 --directory site
```

Then go to `http://localhost:8811`. After changing a notebook, rebuild the site:

```bash
uv run python build_site.py
```

The workflow in `.github/workflows/pages.yml` publishes `site/` with GitHub Pages on every push to `main`. In a fork, open Settings, then Pages, set Source to **GitHub Actions**, and change `REPO_URL` at the top of `build_site.py` so the pages link to your copy. The formulas are drawn by KaTeX, which the pages load from a CDN, so they need a connection.

## Animations

Each lecture has one short animation, drawn with [Manim Community](https://www.manim.community/) from the same data and checkpoints the notebook uses. The scenes are `anim/sNN_*.py`, and each reads `anim/data/sNN.npz`, which `anim/gen_sNN.py` computes. Rendering needs Manim and LaTeX; the notebooks don't.

```bash
uv run python anim/make_data.py s02
```

```bash
./anim/render.sh s02_mpc.py MPC
```

```bash
./anim/export.sh s02_mpc
```

The first command recomputes the data, the second renders at 1080p into `anim/media/` (add `-ql` for a quick draft), and the third compresses the render into `video/`.

## Training the models

The trained weights are already in `checkpoints/`. To redo them:

```bash
uv run python -m wm.train lewm
```

```bash
uv run python -m wm.train vla
```

```bash
uv run python -m wm.train lewm3
```

Each one takes roughly 15 to 35 minutes on an M3 Pro and overwrites the file that's there. A number at the end sets the step count, so `uv run python -m wm.train lewm 1000` gets you a rough model quickly.

## Repository layout

```
notebooks/     the thirteen lectures
play.py        the live demos
wm/world.py    the table: physics, camera, scripted expert, instructions
wm/nets.py     LeWM, TinyVLA, SIGReg
wm/plan.py     the search (CEM) and goal reaching
wm/train.py    training loops
wm/viz.py      plots and GIFs            wm/check.py    the exercise checker
site/          the website, built by build_site.py from the notebooks
web/           the website's styles and scripts
anim/          Manim scenes for the lecture animations, one per lecture
video/         the rendered animations, used by the notebooks and the site
docs/cheatsheet.md     the formulas and terms on one page
docs/real_models.md    how to run SmolVLA, LeRobot and the official LeWM
```

## Differences from the real models

The LeWM here follows the paper's design: the same loss, the same SIGReg settings as the published code, the same action conditioning and the same planner. It is about a tenth of the size, and the table is a lot simpler than the tasks in the paper.

The VLA is laid out like pi0 and SmolVLA, but there is no pretrained language or vision model inside it, so it knows 18 words and nothing about the world. All of the numbers in the notebooks are measured on this toy table, so they say nothing about how the real systems compare.

Sources: [LeWM](https://arxiv.org/abs/2603.19312), [pi0](https://arxiv.org/abs/2410.24164), [SmolVLA](https://arxiv.org/abs/2506.01844), [OpenVLA](https://arxiv.org/abs/2406.09246), [ACT](https://arxiv.org/abs/2304.13705), [a critique of latent planning](https://arxiv.org/abs/2609.05461).
