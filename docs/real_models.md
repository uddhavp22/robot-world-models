# Running the real models

Everything in the notebooks is the real idea at toy size, and this page is for when you want the real size. The commands are copied from the official pages as they were on 14 December 2026. I have **not** run these commands myself yet, so if one of them breaks you should check the linked page first because it's probably more up to date than this page.

Give each project its own folder and its own Python environment. Don't install them into this one.

## step 1: LeRobot, the easiest way in

[LeRobot](https://huggingface.co/docs/lerobot/installation) is Hugging Face's robotics library. LeRobot has the policies from notebooks 09 to 11 which are ACT, diffusion, SmolVLA and pi0, and it comes with simulators so you don't need an actual robot. LeRobot needs Python 3.12 or newer, and Apple GPU support needs macOS 15 or newer.

```bash
pip install lerobot
```

```bash
pip install 'lerobot[training]'
```

**I think the best first project** is training ACT, which is the model that made action chunks popular. ACT has about 80 million parameters and it comes with the base install. Pick any dataset from the Hub and put its name in `--dataset.repo_id`.

```bash
lerobot-train --dataset.repo_id=YOUR_DATASET --policy.type=act --output_dir=outputs/train/act_test --job_name=act_test --policy.device=mps
```

The docs quote about an hour for 100,000 steps on an NVIDIA A100. A laptop is going to be many times slower than an A100 so it's better to start with a few thousand steps. The [simulation page](https://huggingface.co/docs/lerobot/main/en/il_sim) says `mps` can be used on Apple silicon but the page doesn't promise that everything is supported.

## step 2: SmolVLA, a real VLA you can fine-tune

[SmolVLA](https://huggingface.co/docs/lerobot/en/smolvla) has 450 million parameters and the same layout as the TinyVLA from notebook 11. Fine-tuning takes roughly 4 hours for 20,000 steps on one A100, and for people without a GPU the same page links a Colab notebook. The authors' advice is to start with about 50 demonstrations because 25 weren't enough in their test.

```bash
pip install 'lerobot[smolvla]'
```

```bash
lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=lerobot/svla_so100_pickplace \
  --policy.repo_id=${HF_USER}/my_smolvla \
  --rename_map='{"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --batch_size=64 \
  --steps=20000 \
  --output_dir=outputs/train/my_smolvla \
  --job_name=my_smolvla_training \
  --policy.device=cuda
```

`--rename_map` matches the dataset's camera names to the ones the model expects. Leaving it out is the usual reason for a "feature mismatch" error.

## step 3: the official LeWM

Code: [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm). Paper: [arXiv 2603.19312](https://arxiv.org/abs/2603.19312). Project page: [le-wm.github.io](https://le-wm.github.io).

The README only talks about training on a GPU and never mentions Macs, so I'd plan on renting an NVIDIA GPU for the official LeWM. The paper says training takes a few hours on a single GPU.

```bash
uv venv --python=3.10
```

```bash
source .venv/bin/activate
```

```bash
uv pip install "stable-worldmodel[train,env]"
```

Download the data from the `quentinll/lewm` collection on Hugging Face, unpack it, and put the `.h5` files under `~/.stable-wm/`. Then, inside the cloned repository:

```bash
python train.py data=pusht
```

```bash
python eval.py --config-name=pusht.yaml policy=pusht/lewm
```

Trained weights are on Hugging Face as `quentinll/lewm-pusht`, `lewm-cube`, `lewm-tworooms` and `lewm-reacher`. The weights have to be converted first with the script in the README.

**Things in `jepa.py` and `module.py` that you'll recognize from the notebooks:**

| there | here |
|---|---|
| `SIGReg`, 17 knots from 0 to 3, 1024 directions | `wm/nets.py` `SIGReg`, the same numbers |
| `ConditionalBlock` | `AdaBlock` |
| `JEPA.rollout` | `LeWM.imagine` |
| `JEPA.criterion` | `wm/plan.py` `latent_cost` |

One thing to know before you compare the paper with its code is that they differ in small ways. For example, the paper's appendix describes speeds from 0.2 to 4, and the code uses 0 to 3.

## what to read, in this order

1. **ACT**, [2304.13705](https://arxiv.org/abs/2304.13705). The ACT paper is short and concrete, and after notebook 09 you already know everything in it.
2. **LeWM**, [2603.19312](https://arxiv.org/abs/2603.19312). After notebooks 04 to 08.
3. **pi0**, [2410.24164](https://arxiv.org/abs/2410.24164), then **SmolVLA**, [2506.01844](https://arxiv.org/abs/2506.01844). After 10 and 11.
4. **OpenVLA**, [2406.09246](https://arxiv.org/abs/2406.09246), for the other way to output actions.
5. **Do Latent World Models Really Select the Right Actions?**, [2609.05461](https://arxiv.org/abs/2609.05461). This paper is the skeptical take on planning in latent space, and it makes the most sense after notebook 08.
