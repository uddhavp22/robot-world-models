"""Build the course website into site/ from the executed notebooks.

    uv run python build_site.py

Every page comes from notebooks/*.ipynb and docs/*.md, so re-run this after changing them.
The look lives in web/ (site.css, site.js, table.js). Open site/index.html to read it.
"""
import base64, html, io, json, re, shutil
from pathlib import Path

from nbconvert.filters.markdown_mistune import markdown2html_mistune
from PIL import Image
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer

ROOT = Path(__file__).parent
OUT = ROOT / "site"
COURSE = "Robot world models"
REPO_URL = "https://github.com/uddhavp22/robot-world-models"
AUTHOR, AUTHOR_URL = "Uddhav Panchavati", "https://uddhavp22.github.io/"
KATEX = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist"

# part name, disc colour, lectures (file stem, what it covers, minutes to run)
PARTS = [
    ("Control", "", [
        ("00_the_loop", "states, observations, actions, open-loop and closed-loop control", 1),
        ("01_feedback_control", "PD control of a cart: gains, critical damping, steady-state error, delay", 1),
        ("02_planning", "random shooting, CEM and MPC on a pendulum swing-up, then LQR", 1)]),
    ("World models", "red", [
        ("03_learned_dynamics", "a dynamics model fit to data, rollout error, data coverage", 1),
        ("04_from_pixels", "pixel loss, prediction in latent space, collapse", 2),
        ("05_sigreg", "the Epps-Pulley statistic and random projections", 1)]),
    ("LeWM", "green", [
        ("06_lewm_from_scratch", "frame skip, projector, action conditioning, step-wise SIGReg, and a small LeWM trained", 1),
        ("07_planning_with_lewm", "reaching a goal image with CEM on LeWM's rollouts", 4),
        ("08_what_does_it_know", "linear probes, surprise, temporal straightening, reliability of the cost", 2)]),
    ("VLAs", "blue", [
        ("09_imitation", "behavior cloning, compounding error, DAgger, action chunks", 3),
        ("10_flow_matching", "multimodal actions, flow matching, action tokens", 1),
        ("11_tiny_vla", "a 5.4-million-parameter VLA: tokens, prefix network, action expert, ablations", 2),
        ("12_world_model_vs_vla", "LeWM planning and the VLA on the same tables, alone and combined", 8)]),
]
DOCS = [("cheatsheet", "Cheat sheet"), ("real_models", "The real models")]

LOGO = ('<svg viewBox="0 0 32 32" aria-hidden="true"><rect width="32" height="32" fill="#f4f2ee"/>'
        '<circle cx="11" cy="20" r="6.5" fill="#ec4647"/><circle cx="21.5" cy="11" r="4.6" fill="#292b33"/></svg>')
FAVICON = ("data:image/svg+xml," + LOGO.replace(' aria-hidden="true"', ' xmlns="http://www.w3.org/2000/svg"')
           .replace("#", "%23").replace('"', "'").replace("<", "%3C").replace(">", "%3E"))


# ---------------------------------------------------------------------------------------- text
def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", html.unescape(re.sub(r"<[^>]+>", "", text)).lower()).strip("-")


def markdown(text, sections=None):
    """Markdown -> HTML. Formulas are left as $...$ for KaTeX. Collects (id, title) of every h2 in `sections`."""
    h = markdown2html_mistune(text)
    h = re.sub(r'<a class="anchor-link"[^>]*>.*?</a>', "", h)
    h = re.sub(r'href="(?:\.\./notebooks/)?(\d\d_\w+)\.ipynb"', r'href="\1.html"', h)
    h = re.sub(r'href="(?:\.\./docs/|docs/)?(\w+)\.md"', r'href="\1.html"', h)
    # an animation: <video src="../video/02-mpc.mp4" ...> in the notebook -> a figure that plays the copy in site/video/
    # a tag without "muted" is a narrated clip: it keeps its sound and only plays when asked
    h = re.sub(r'(?:<p>)?<video src="\.\./video/([\w-]+)\.mp4"(?![^>]*muted)[^>]*></video>(?:</p>)?',
               r'<figure class="clip talk"><video src="video/\1.mp4" poster="video/\1.jpg" width="1280" height="720" '
               r'controls playsinline preload="none"></video></figure>', h)
    h = re.sub(r'(?:<p>)?<video src="\.\./video/([\w-]+)\.mp4"[^>]*></video>(?:</p>)?',
               r'<figure class="clip"><video src="video/\1.mp4" poster="video/\1.jpg" width="1920" height="1080" '
               r'controls loop muted playsinline preload="none"></video></figure>', h)
    # a paragraph in italics right under the clip is its caption
    h = re.sub(r'(<figure class="clip(?: talk)?">.*?</video>)</figure>\s*<p><em>((?:(?!</p>).)*)</em></p>', r'\1<figcaption>\2</figcaption></figure>', h, flags=re.S)

    def heading(m):
        level, inner = m.group(1), m.group(2)
        if sections is not None and level == "2":
            sections.append((slug(inner), re.sub(r"<[^>]+>", "", inner)))
        return f'<h{level} id="{slug(inner)}">{inner}</h{level}>'
    return re.sub(r"<h([1-4])[^>]*>(.*?)</h\1>", heading, h, flags=re.S)


def code(source):
    return ('<div class="code"><pre><code>'
            + highlight(source, PythonLexer(), HtmlFormatter(nowrap=True)).rstrip("\n") + "</code></pre></div>")


def outputs(cell, stem, counter):
    """Printed text and pictures of one code cell. Pictures are written to site/img/."""
    parts, text = [], ""
    for o in cell.get("outputs", []):
        if o["output_type"] == "stream":
            text += "".join(o["text"])
            continue
        data = o.get("data", {})
        for mime, ext in (("image/png", "png"), ("image/gif", "gif")):
            if mime in data:
                if text.strip():
                    parts.append(text); text = ""
                raw = base64.b64decode(data[mime] if isinstance(data[mime], str) else "".join(data[mime]))
                counter[0] += 1
                name = f"img/{stem[:2]}-{counter[0]:02d}.{ext}"
                (OUT / name).write_bytes(raw)
                w, hgt = Image.open(io.BytesIO(raw)).size
                kind = "Animation" if ext == "gif" else "Figure"
                parts.append(f'<figure><img src="{name}" width="{w}" height="{hgt}" loading="lazy" '
                             f'alt="{kind} produced by the code above"></figure>')
                break
    if text.strip():
        parts.append(text)
    body = "".join(p if p.startswith("<figure") else
                   "<pre>" + html.escape(re.sub(r"\x1b\[[0-9;]*m", "", p).rstrip()) + "</pre>" for p in parts)
    return f'<div class="out">{body}</div>' if body else ""


# ---------------------------------------------------------------------------------------- pages
def head(title, description, front=False):
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<meta name="description" content="{html.escape(description, quote=True)}">
<link rel="icon" href="{FAVICON}">
<link rel="stylesheet" href="assets/site.css">
{'' if front else f'<link rel="stylesheet" href="{KATEX}/katex.min.css">'}
</head>
"""


def sidebar(current, sections=()):
    rows = []
    for part, disc, lectures in PARTS:
        rows.append(f'<h2><span class="disc {disc}"></span>{part}</h2><ul>')
        for stem, _, _ in lectures:
            here = ' aria-current="page"' if stem == current else ""
            rows.append(f'<li><a href="{stem}.html"{here}><span class="n">{stem[:2]}</span>{SHORT[stem]}</a>')
            if stem == current and sections:
                rows.append('<ul class="sections">' + "".join(f'<li><a href="#{i}">{t}</a></li>' for i, t in sections) + "</ul>")
            rows.append("</li>")
        rows.append("</ul>")
    rows.append('<ul class="more">')
    for stem, title in DOCS:
        here = ' aria-current="page"' if stem == current else ""
        rows.append(f'<li><a href="{stem}.html"{here}>{title}</a></li>')
    rows.append(f'</ul><p class="by">by <a href="{AUTHOR_URL}">{AUTHOR}</a></p>')
    return f"""<nav class="side" aria-label="Lectures">
<a class="brand" href="index.html">{LOGO}{COURSE}</a>
<button class="menu-btn" type="button" aria-expanded="false">All lectures</button>
<div class="links">{''.join(rows)}</div>
</nav>"""


def page(current, title, description, header, body, pager="", sections=()):
    return f"""{head(f"{title} | {COURSE}", description)}<body>
<a class="skip" href="#content">Skip to the lecture</a>
<div class="layout">
{sidebar(current, sections)}
<main class="main" id="content">
<header>{header}</header>
{body}
{pager}
</main>
</div>
<script defer src="{KATEX}/katex.min.js"></script>
<script defer src="{KATEX}/contrib/auto-render.min.js"></script>
<script defer src="assets/site.js"></script>
</body>
</html>
"""


def read_title(stem):
    nb = json.loads((ROOT / "notebooks" / f"{stem}.ipynb").read_text())
    first = "".join(nb["cells"][0]["source"]).split("\n")[0]
    return nb, re.sub(r"^#\s*\d+\.\s*", "", first).strip()


def lecture(k, stem, part, disc, minutes):
    nb = NOTEBOOKS[stem]
    sections, body, counter = [], [], [0]
    for i, cell in enumerate(nb["cells"]):
        src = "".join(cell["source"])
        if cell["cell_type"] == "markdown":
            if i == 0:
                src = src.split("\n", 1)[1]                      # the title goes in the page header
            wide = " wide" if "\n|" in src else ""               # tables may use the full width
            h = markdown(src, sections)
            if i > 0 and nb["cells"][i - 1]["cell_type"] == "code":   # a paragraph in italics right under a figure is its caption
                h = re.sub(r'^\s*<p><em>((?:(?!</p>).)*)</em></p>', r'<p class="figcap">\1</p>', h, count=1, flags=re.S)
            body.append(f'<div class="md{wide}">{h}</div>')
        elif src.strip():
            body.append(f'<div class="cell">{code(src)}{outputs(cell, stem, counter)}</div>')
    shutil.copy(ROOT / "notebooks" / f"{stem}.ipynb", OUT / "notebooks" / f"{stem}.ipynb")
    first = "".join(nb["cells"][0]["source"]).split("\n", 2)[2]
    description = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", first.split("\n")[0])      # link text only
    description = re.sub(r"[*$`\\]", "", description)[:200]
    source = f' or <a href="{REPO_URL}">get the whole course</a>' if REPO_URL else ""
    header = (f'<p class="where"><span class="disc {disc}"></span>{part}, lecture {stem[:2]}</p><h1>{TITLES[stem]}</h1>'
              f'<p class="meta">Runs in about {minutes} minute{"s" if minutes > 1 else ""}. To do the exercises, '
              f'<a href="notebooks/{stem}.ipynb" download>download this notebook</a>{source}.</p>')
    links = []
    if k > 0:
        links.append(f'<a class="prev" href="{ORDER[k - 1]}.html"><span>Previous</span><b>{SHORT[ORDER[k - 1]]}</b></a>')
    if k < len(ORDER) - 1:
        links.append(f'<a class="next" href="{ORDER[k + 1]}.html"><span>Next</span><b>{SHORT[ORDER[k + 1]]}</b></a>')
    pager = f'<nav class="pager" aria-label="Previous and next lecture">{"".join(links)}</nav>'
    (OUT / f"{stem}.html").write_text(page(stem, f"{stem[:2]} {TITLES[stem]}", description, header, "\n".join(body), pager, sections))
    return counter[0]


def doc(stem, title):
    src = (ROOT / "docs" / f"{stem}.md").read_text()
    first, rest = src.split("\n", 1)
    sections = []
    body = f'<div class="md wide">{markdown(rest, sections)}</div>'
    description = rest.strip().split("\n")[0][:200]
    (OUT / f"{stem}.html").write_text(page(stem, title, description, f"<h1>{first.lstrip('# ')}</h1>", body, sections=sections))


def front():
    parts = []
    for part, disc, lectures in PARTS:
        rows = "".join(f'<li><a href="{stem}.html"><span class="n">{stem[:2]}</span><span class="t">{SHORT[stem]}</span>'
                       f'<span class="b">{blurb[0].upper() + blurb[1:]}</span><span class="m">{m} min to run</span></a></li>'
                       for stem, blurb, m in lectures)
        parts.append(f'<div class="part"><h3><span class="disc {disc}"></span>{part}</h3><ol>{rows}</ol></div>')
    line = lambda stems: ", ".join(f'<a href="{s}.html">{s[:2]}</a>' for s in stems)
    lewm = line(["00_the_loop", "02_planning", "03_learned_dynamics", "04_from_pixels", "05_sigreg", "06_lewm_from_scratch", "07_planning_with_lewm"])
    vla = line(["00_the_loop", "09_imitation", "10_flow_matching", "11_tiny_vla"])
    get = (f'<p>Everything can be read without running it, but the notebooks are meant to be run. '
           f'<a href="{REPO_URL}">Get the course folder</a> and run this inside it:</p>' if REPO_URL else
           '<p>Everything can be read without running it, but the notebooks are meant to be run. Run this inside the course folder:</p>')
    (OUT / "index.html").write_text(f"""{head(f"{COURSE}: control, LeWM and VLAs at toy size",
        "Thirteen notebooks I made to learn robot control, world models, LeWM and vision-language-action models by building each of them at toy size. Everything runs on a laptop.", front=True)}<body>
<a class="skip" href="#path">Skip to the lectures</a>
<header class="top">
<a class="brand" href="index.html">{LOGO}{COURSE}</a>
<nav aria-label="Site"><a href="#path">Lectures</a><a href="cheatsheet.html">Cheat sheet</a><a href="real_models.html">The real models</a></nav>
</header>
<main class="front">

<div class="hero">
<div>
<h1>Robot world models</h1>
<p class="lede">I thought world models and VLAs were interesting, so I made these notebooks to learn them in the simplest possible way. Compute is hard to get, and it's hard to train these models at a meaningful scale, which is a big reason everything here is small enough to run on a laptop.</p>
<p class="by">by <a href="{AUTHOR_URL}">{AUTHOR}</a></p>
<p class="cta"><a class="btn" href="00_the_loop.html">Start with lecture 00</a><a href="#path">See all thirteen</a></p>
</div>
<div class="rig">
<canvas id="table" tabindex="0" role="img" aria-label="A table seen from above with a dark gripper and a red, a green and a blue block. Move the pointer or use the arrow keys to drive the gripper and push the blocks."></canvas>
<p class="hint"><b>Move your pointer over the table.</b> This is the table from the lectures, and your pointer moves the gripper.</p>
<dl class="readout">
<dt>State</dt><dd id="sees"><span></span><span class="red"></span><span class="green"></span><span class="blue"></span></dd>
<dt>Action</dt><dd id="does"><span class="act"></span></dd>
</dl>
<button id="reset" type="button">Put the blocks back</button>
</div>
</div>

<section id="path">
<h2>Lectures</h2>
{''.join(parts)}
<p class="shortcuts">The shortest path to LeWM is {lewm}, and the shortest path to the VLA is {vla}.</p>
</section>

<section>
<h2>Running the notebooks</h2>
<div class="two">
<div>
{get}
<pre class="cmd">uv run jupyter lab notebooks</pre>
<p>Lectures 00 to 11 end with exercises, most of which are code that checks itself, with the answers folded away underneath. Each lecture page also links its notebook.</p>
</div>
<div>
<p>Four live demos open in a window. Run <code>uv run python play.py</code> with one of these words:</p>
<ul class="demos">
<li><code>drive</code><span>The gripper follows your mouse, and you can record your own demonstrations.</span></li>
<li><code>dream</code><span>The real table on the left and LeWM's rollout on the right.</span></li>
<li><code>goal</code><span>Drag the blocks to where you want them and LeWM plans its way there.</span></li>
<li><code>talk</code><span>Type "push the green block left" and the VLA acts on it.</span></li>
</ul>
</div>
</div>
</section>

<section>
<h2>Differences from the real models</h2>
<p>The LeWM here follows the paper's design: the same loss, the same SIGReg settings as the published code, the same action conditioning and the same planner. It is about a tenth of the size, and the table is a lot simpler than the tasks in the paper.</p>
<p>The VLA is laid out like &pi;<sub>0</sub> and SmolVLA, but there is no pretrained language or vision model inside it, so it knows 18 words and nothing about the world. All of the numbers in the lectures are measured on this toy table, so they say nothing about how the real systems compare.</p>
<p>The papers: <a href="https://arxiv.org/abs/2603.19312">LeWM</a>, <a href="https://arxiv.org/abs/2410.24164">&pi;<sub>0</sub></a>, <a href="https://arxiv.org/abs/2506.01844">SmolVLA</a>, <a href="https://arxiv.org/abs/2406.09246">OpenVLA</a>, <a href="https://arxiv.org/abs/2304.13705">ACT</a>, and <a href="https://arxiv.org/abs/2609.05461">a critique of latent planning</a>. The <a href="real_models.html">real models</a> page has the commands for running the full-size versions.</p>
</section>

</main>
<footer class="foot">Made by <a href="{AUTHOR_URL}">{AUTHOR}</a>. The pages are built from the course notebooks with <code>build_site.py</code>.</footer>
<script defer src="assets/table.js"></script>
</body>
</html>
""")


if __name__ == "__main__":
    shutil.rmtree(OUT, ignore_errors=True)
    for d in ("img", "notebooks", "assets"):
        (OUT / d).mkdir(parents=True)
    for f in (ROOT / "web").iterdir():
        shutil.copy(f, OUT / "assets" / f.name)
    if (ROOT / "video").is_dir():                                 # the animations, made by anim/export.sh
        shutil.copytree(ROOT / "video", OUT / "video")
    (OUT / ".nojekyll").write_text("")                           # tells GitHub Pages to serve the files as they are

    ORDER = [stem for _, _, lectures in PARTS for stem, _, _ in lectures]
    NOTEBOOKS, TITLES = {}, {}
    for stem in ORDER:
        NOTEBOOKS[stem], TITLES[stem] = read_title(stem)
    SHORT = {stem: t.split(":")[0] for stem, t in TITLES.items()}          # for menus: the part before a colon

    k = 0
    for part, disc, lectures in PARTS:
        for stem, _, minutes in lectures:
            n = lecture(k, stem, part, disc, minutes); k += 1
            print(f"{stem}.html   {n} pictures")
    for stem, title in DOCS:
        doc(stem, title)
    front()
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e6
    print(f"site/ is ready: {k} lectures, {len(DOCS)} reference pages, {size:.1f} MB. Open site/index.html")
