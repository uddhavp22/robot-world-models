# Robot world models, from a sliding cart to LeWM and VLAs

I didn't know much about robotics, control or world models, so I made these thirteen notebooks in order to learn it by building everything at toy size. The series starts with a cart on a rail and ends with two small models that share one simulated table, where the first is **LeWM** which is a world model that plans by imagining, and the second is a small **vision-language-action model** that does what you type.

Everything runs on a laptop so you don't need a robot or a cloud GPU, and the run times below are from an M3 Pro MacBook. The lectures can also be read as a website at [uddhavp22.github.io/robot-world-models](https://uddhavp22.github.io/robot-world-models/).

## start

```bash
uv run jupyter lab notebooks
```

Run that inside this folder. `uv` sets up the environment the first time so there's nothing else to install. Then open `00_the_loop.ipynb` and go in order. Every notebook is saved with its outputs, which means reading without running anything also works.

In VS Code, open the folder and choose `.venv` as the kernel.

## the lectures

| | what it covers | minutes to run |
|---|---|---|
| **Control** | | |
| [00 The loop](notebooks/00_the_loop.ipynb) | what a policy and a world model are, plus pushing a block by hand | 1 |
| [01 Feedback](notebooks/01_feedback_control.ipynb) | getting a cart to stop where you want, and where the gains come from | 1 |
| [02 Planning](notebooks/02_planning.ipynb) | swinging up a pendulum by searching through imagined futures | 1 |
| **World models** | | |
| [03 Learned dynamics](notebooks/03_learned_dynamics.ipynb) | doing the same thing when nobody gives you the physics | 1 |
| [04 From pixels](notebooks/04_from_pixels.ipynb) | why predicting pixels is a bad idea, and what collapse is | 2 |
| [05 SIGReg](notebooks/05_sigreg.ipynb) | the one part of LeWM that isn't a standard building block | 1 |
| **LeWM** | | |
| [06 LeWM from scratch](notebooks/06_lewm_from_scratch.ipynb) | building and training the model, then watching it dream | 1 |
| [07 Planning with LeWM](notebooks/07_planning_with_lewm.ipynb) | reaching a goal that's only given as a photo | 4 |
| [08 What does it know?](notebooks/08_what_does_it_know.ipynb) | checking how much you should trust it | 2 |
| **VLAs** | | |
| [09 Imitation](notebooks/09_imitation.ipynb) | copying an expert, and why robots predict chunks of actions | 3 |
| [10 Flow matching](notebooks/10_flow_matching.ipynb) | how to output one answer when several are right | 1 |
| [11 A tiny VLA](notebooks/11_tiny_vla.ipynb) | typing a sentence and having the robot do it | 1 |
| [12 World model meets VLA](notebooks/12_world_model_vs_vla.ipynb) | both on the same table, compared and then combined | 6 |

Each notebook takes about an hour to read properly. Every notebook ends with a **your turn** section where you write some code that checks itself, and the answers are folded away underneath.

Short on time? 00, 02, 04, 06, 07 gets you to LeWM, and 00, 09, 10, 11 gets you to the VLA.

## play

There are four live demos that open in a window:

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
- **dream**: reality on the left and what LeWM imagines on the right. LeWM only ever saw the first frame, so try to make it lose track.
- **goal**: drag the outlines, press Enter, and LeWM plans its way there.
- **talk**: type "push the green block left".

## the website

The same lectures as a website live in `site/`, and that's what gets published at the link above. To look at it locally:

```bash
uv run python -m http.server 8811 --directory site
```

Then go to `http://localhost:8811`. After changing a notebook, rebuild the site:

```bash
uv run python build_site.py
```

The workflow in `.github/workflows/pages.yml` publishes `site/` with GitHub Pages on every push to `main`. In a fork, open Settings, then Pages, set Source to **GitHub Actions**, and change `REPO_URL` at the top of `build_site.py` so the pages link to your copy. The formulas are drawn by KaTeX, which the pages load from a CDN, so they need a connection.

## training the models yourself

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

## what's in the folder

```
notebooks/     the thirteen lessons
play.py        the live demos
wm/world.py    the table: physics, camera, scripted expert, instructions
wm/nets.py     LeWM, TinyVLA, SIGReg
wm/plan.py     the search (CEM) and goal reaching
wm/train.py    training loops
wm/viz.py      plots and GIFs            wm/check.py    the exercise checker
site/          the website, built by build_site.py from the notebooks
web/           the website's styles and scripts
docs/cheatsheet.md     every formula and term on one page
docs/real_models.md    how to run SmolVLA, LeRobot and the official LeWM
```

## how close is this to the real thing?

The LeWM here follows the paper's design so it has the same loss, the same SIGReg settings as the published code, the same action conditioning and the same planner. The differences are that it's about a tenth of the size and the table is a lot simpler than the tasks in the paper. The VLA is laid out like pi0 and SmolVLA but there is **no pretrained language or vision model** inside it, which means it knows 18 words and nothing about the world. All of the numbers in the notebooks are measured on this toy table so they don't tell you anything about how the real systems compare.

Sources: [LeWM](https://arxiv.org/abs/2603.19312), [pi0](https://arxiv.org/abs/2410.24164), [SmolVLA](https://arxiv.org/abs/2506.01844), [OpenVLA](https://arxiv.org/abs/2406.09246), [ACT](https://arxiv.org/abs/2304.13705), [a critique of latent planning](https://arxiv.org/abs/2609.05461).
