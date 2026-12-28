# Robot world models, from a sliding cart to LeWM and VLAs

Thirteen notebooks that teach how robots decide what to do. You start with a cart on a rail and finish with two small but complete systems on the same simulated table: **LeWM**, a world model that plans by imagining, and a **vision-language-action model** that does what you type.

Everything runs on this Mac. No robot, no cloud GPU, no downloads.

## Start

```bash
uv run jupyter lab notebooks
```

Run it inside this folder. The environment is already installed, and `uv` repairs it if anything is missing. Open `00_the_loop.ipynb` and go in order. Every notebook ships with its outputs, so you can also just read.

In VS Code, open the folder and choose `.venv` as the kernel.

## The path

| | you can do this afterwards | minutes to run |
|---|---|---|
| **Control** | | |
| [00 The loop](notebooks/00_the_loop.ipynb) | say what a policy and a world model are, and push a block by hand | 1 |
| [01 Feedback](notebooks/01_feedback_control.ipynb) | make a cart stop where you want, and compute the gains | 1 |
| [02 Planning](notebooks/02_planning.ipynb) | swing up a pendulum by searching through imagined futures | 1 |
| **World models** | | |
| [03 Learned dynamics](notebooks/03_learned_dynamics.ipynb) | do the same when nobody gives you the physics | 1 |
| [04 From pixels](notebooks/04_from_pixels.ipynb) | explain why predicting pictures is a bad idea, and what collapse is | 2 |
| [05 SIGReg](notebooks/05_sigreg.ipynb) | build LeWM's one unusual ingredient | 1 |
| **LeWM** | | |
| [06 LeWM from scratch](notebooks/06_lewm_from_scratch.ipynb) | build and train the model, and watch it dream | 1 |
| [07 Planning with LeWM](notebooks/07_planning_with_lewm.ipynb) | reach a goal given only as a photo | 4 |
| [08 What does it know?](notebooks/08_what_does_it_know.ipynb) | test whether to trust it | 2 |
| **VLAs** | | |
| [09 Imitation](notebooks/09_imitation.ipynb) | copy an expert, and see why robots predict action chunks | 3 |
| [10 Flow matching](notebooks/10_flow_matching.ipynb) | draw one of several right answers | 1 |
| [11 A tiny VLA](notebooks/11_tiny_vla.ipynb) | type a sentence and have it obeyed | 1 |
| [12 World model meets VLA](notebooks/12_world_model_vs_vla.ipynb) | compare both, and combine them | 6 |

Allow about an hour of reading per notebook. Each ends with **Your turn**: short code to write, checked automatically, with the answers folded away underneath.

In a hurry? 00, 02, 04, 06, 07 is the LeWM line. 00, 09, 10, 11 is the VLA line.

## Play

Live demos in a window:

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
- **dream**: reality on the left, LeWM's imagination on the right. It saw only the first frame. Try to make it lose track.
- **goal**: drag the outlines, press Enter, and LeWM plans its way there.
- **talk**: type "push the green block left".

## The website

The same lectures as a website, in `site/`. Open `site/index.html` in a browser, or serve it:

```bash
uv run python -m http.server 8811 --directory site
```

Then go to `http://localhost:8811`. After you change a notebook, rebuild the site:

```bash
uv run python build_site.py
```

To put it online with GitHub Pages:

1. Create a repository on GitHub and push this folder to its `main` branch.
2. In the repository, open Settings, then Pages, and set Source to **GitHub Actions**.
3. The included workflow (`.github/workflows/pages.yml`) publishes `site/` on every push. The address is `https://<your-name>.github.io/<repository>/`.

Optional: put the repository address in `REPO_URL` at the top of `build_site.py` and rebuild, so the pages link to it. The formulas are drawn by KaTeX, which the pages load from a CDN, so they need a connection.

## Train the models yourself

Finished weights are in `checkpoints/`. To redo them:

```bash
uv run python -m wm.train lewm
```

```bash
uv run python -m wm.train vla
```

```bash
uv run python -m wm.train lewm3
```

Each takes roughly 15 to 35 minutes on an M3 Pro, and overwrites the shipped file. A number at the end sets the step count: `uv run python -m wm.train lewm 1000` gives a rough model quickly.

## What is in the folder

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

## How faithful is this?

LeWM here has the paper's design: same loss, same SIGReg settings as the published code, same action conditioning, same planner. It is about a tenth of the size, and the table is far simpler than the paper's tasks. The VLA has the layout of pi0 and SmolVLA but **no pretrained language or vision model** inside, so it knows 18 words and nothing about the world. Numbers in the notebooks are measured on this toy table and say nothing about how the real systems compare.

Sources: [LeWM](https://arxiv.org/abs/2603.19312), [pi0](https://arxiv.org/abs/2410.24164), [SmolVLA](https://arxiv.org/abs/2506.01844), [OpenVLA](https://arxiv.org/abs/2406.09246), [ACT](https://arxiv.org/abs/2304.13705), [a critique of latent planning](https://arxiv.org/abs/2609.05461).
