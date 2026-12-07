# DATS0001 Foundations of Data Science

Materials for DATS0001 Foundations of Data Science, ULiège, Fall 2026.

- Instructor: Gilles Louppe
- Teaching assistant: Matthias Pirlet
- When: Monday 1:30 PM
- Classroom: B28/1.21
- Discord: [https://discord.gg/qpvh4ueEFQ](https://discord.gg/qpvh4ueEFQ)

## Agenda

| Date | Topic |
| --- | --- |
| September 14 | [Course syllabus](https://glouppe.github.io/dats0001-foundations-of-data-science/?p=course-syllabus.md) [[PDF](https://glouppe.github.io/dats0001-foundations-of-data-science/pdf/course-syllabus.pdf)]<br> Lecture 1: [Build, compute, critique, repeat](https://glouppe.github.io/dats0001-foundations-of-data-science/?p=lecture1.md) [[PDF](https://glouppe.github.io/dats0001-foundations-of-data-science/pdf/lec1.pdf)]<br>`nb01`: Build, compute, critique, repeat [[notebook](./nb01-box-loop.ipynb)]<br>Reading: Gelman, Vehtari, McElreath et al, [Bayesian Workflow](https://avehtari.github.io/Bayesian-Workflow/), 2026 [Chapter 2]<br>Reading: Blei, [Build, Compute, Critique, Repeat](https://www.cs.columbia.edu/~blei/papers/Blei2014.pdf), 2014 [Section 1]<br>Reading: Box, [Science and Statistics](https://www.jstor.org/stable/2286841), 1976 |
| September 21 | Lecture 2: [Data and exploratory analysis](https://glouppe.github.io/dats0001-foundations-of-data-science/?p=lecture2.md) [[PDF](https://glouppe.github.io/dats0001-foundations-of-data-science/pdf/lec2.pdf)]<br>`nb02a`: Arrays with NumPy [[notebook](./nb02a-tables.ipynb)]<br>`nb02b`: Arrays with JAX [[notebook](./nb02b-jax.ipynb)]<br>`nb02c`: Data wrangling with Pandas [[notebook](./nb02c-data-wrangling.ipynb)]<br>`nb02d`: Exploratory data analysis [[notebook](./nb02d-eda.ipynb)] |
| September 28 | Lecture 3: [Visualization](https://glouppe.github.io/dats0001-foundations-of-data-science/?p=lecture3.md) [[PDF](https://glouppe.github.io/dats0001-foundations-of-data-science/pdf/lec3.pdf)]<br>`nb03`: Plots with Matplotlib [[notebook](./nb03-plots.ipynb)]<br>Reading: Rougier et al, [Ten Simple Rules for Better Figures](https://journals.plos.org/ploscompbiol/article/file?id=10.1371/journal.pcbi.1003833&type=printable), 2014<br>Reading: Wilke, [Fundamentals of Data Visualization](https://clauswilke.com/dataviz/), 2019 [Chapters 2-5, 16-18]<br>Reading: Doumont, [Effective graphical displays](https://www.principiae.be/X0100.php), 2009 [4-page summary] |
| October 5 | Lecture 4: [Latent variable models](https://glouppe.github.io/dats0001-foundations-of-data-science/?p=lecture4.md) [[PDF](https://glouppe.github.io/dats0001-foundations-of-data-science/pdf/lec4.pdf)]<br>`nb04a`: Gaussian model [[notebook](./nb04a-gaussian.ipynb)]<br>`nb04b`: Probabilistic PCA [[notebook](./nb04b-ppca.ipynb)]<br>Reading: Blei, [Build, Compute, Critique, Repeat](https://www.cs.columbia.edu/~blei/papers/Blei2014.pdf), 2014 [Sections 1-3]<br>Reading: Gelman, Vehtari, McElreath et al, [Bayesian Workflow](https://avehtari.github.io/Bayesian-Workflow/), 2026 [Chapter 19]<br>Reading: Hogg, Bovy & Lang, [Data analysis recipes: Fitting a model to data](https://arxiv.org/abs/1008.4686), 2010 [Sections 1-3] |
| October 12 | Lecture 5: [State-space models](https://glouppe.github.io/dats0001-foundations-of-data-science/?p=lecture5.md) [[PDF](https://glouppe.github.io/dats0001-foundations-of-data-science/pdf/lec5.pdf)]<br>`nb05`: State-space models [[notebook](./nb05-wolf.ipynb)]<br>Reading: Särkkä & Svensson, [Bayesian Filtering and Smoothing, 2nd ed.](https://users.aalto.fi/~ssarkka/pub/bfs_book_2023_online.pdf), 2023 [Chapters 6, 12]<br>Reading: Gelman, Vehtari, McElreath et al, [Bayesian Workflow](https://avehtari.github.io/Bayesian-Workflow/), 2026 [Chapter 26] |
| October 19 | Lecture 6: [Markov chain Monte Carlo](https://glouppe.github.io/dats0001-foundations-of-data-science/?p=lecture6.md) [[PDF](https://glouppe.github.io/dats0001-foundations-of-data-science/pdf/lec6.pdf)]<br>`nb06a`: Markov chains [[notebook](./nb06a-markov-chains.ipynb)]<br>`nb06b`: MCMC [[notebook](./nb06b-mcmc.ipynb)]<br>Reading: Gelman, Vehtari, McElreath et al, [Bayesian Workflow](https://avehtari.github.io/Bayesian-Workflow/), 2026 [Chapters 11, 14]<br>Reading: Hogg & Foreman-Mackey, [Data analysis recipes: Using Markov chain Monte Carlo](https://arxiv.org/abs/1710.06068), 2018 |
| October 26 | _No lecture (Toussaint break)_ |
| November 2 | _No lecture_ |
| November 9 | _No lecture_ |
| November 16 | Lecture 6 (continued): [Markov chain Monte Carlo](https://glouppe.github.io/dats0001-foundations-of-data-science/?p=lecture6.md) [[PDF](https://glouppe.github.io/dats0001-foundations-of-data-science/pdf/lec6.pdf)]<br>Lecture 7: [Model criticism and validation](https://glouppe.github.io/dats0001-foundations-of-data-science/?p=lecture7.md) [[PDF](https://glouppe.github.io/dats0001-foundations-of-data-science/pdf/lec7.pdf)]<br>`nb07a`: Model checking [[notebook](./nb07a-model-checking.ipynb)]<br>`nb07b`: Model comparison [[notebook](./nb07b-model-comparison.ipynb)]<br>`nb07c`: Bayesian Occam's razor [[notebook](./nb07c-bayesian-occam-razor.ipynb)]<br>Reading: Gelman, Vehtari, McElreath et al, [Bayesian Workflow](https://avehtari.github.io/Bayesian-Workflow/), 2026 [Chapters 8, 9]<br>Reading: Vehtari, Gelman & Gabry, [Practical Bayesian model evaluation using leave-one-out cross-validation and WAIC](https://arxiv.org/abs/1507.04544), 2017 |
| November 23 | Lecture 8: [Expectation-maximization](https://glouppe.github.io/dats0001-foundations-of-data-science/?p=lecture8.md) [[PDF](https://glouppe.github.io/dats0001-foundations-of-data-science/pdf/lec8.pdf)]<br>`nb08`: Expectation-maximization [[notebook](./nb08-em.ipynb)]<br>Reading: Dempster et al, [Maximum Likelihood from Incomplete Data via EM](https://www.jstor.org/stable/2984875), 1977<br>Reading: Neal & Hinton, [A view of the EM algorithm that justifies incremental, sparse, and other variants](https://glizen.com/radfordneal/ftp/emk.pdf), 1998 |
| November 30 | Lecture 9: [Variational inference](https://glouppe.github.io/dats0001-foundations-of-data-science/?p=lecture9.md) [[PDF](https://glouppe.github.io/dats0001-foundations-of-data-science/pdf/lec9.pdf)]<br>`nb09`: Automatic differentiation variational inference [[notebook](./nb09-advi.ipynb)]<br>Reading: Blei, Kucukelbir & McAuliffe, [Variational inference: a review for statisticians](https://arxiv.org/abs/1601.00670), 2017<br>Reading: Kucukelbir et al, [Automatic differentiation variational inference](https://arxiv.org/abs/1603.00788), 2016 |
| December 7 | Lecture 10: [Simulation-based inference](https://glouppe.github.io/dats0001-foundations-of-data-science/?p=lecture10.md) [[PDF](https://glouppe.github.io/dats0001-foundations-of-data-science/pdf/lec10.pdf)]<br>Reading: Cranmer, Brehmer & Louppe, [The frontier of simulation-based inference](https://arxiv.org/abs/1911.01429), 2020<br>Reading: Dax et al, [An introduction to Bayesian and frequentist simulation-based inference with machine learning](https://arxiv.org/abs/2607.21702), 2026 |
| December 18 | [Case study](./project/case-study.ipynb) due |

## Case study

The [case study](./project/case-study.ipynb) models tides, storm surge and sea level in the harbour of Boston. It is due on December 18, 2026, and accounts for 40% of the grade, evaluated through a 30-minute oral discussion during the January exam session.

## Exam

The oral exam on theory accounts for 60% of the grade. Each student draws one of the 10 [exam starters](https://glouppe.github.io/dats0001-foundations-of-data-science/pdf/exam-starters.pdf) at random, followed by sub-questions.

## Setup

The notebooks run in a Python environment managed by [uv](https://docs.astral.sh/uv/). Install uv:

```bash
# macOS and Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Then clone the repository and create the environment:

```bash
git clone https://github.com/glouppe/dats0001-foundations-of-data-science.git
cd dats0001-foundations-of-data-science
uv sync
```

`uv sync` downloads Python 3.13 and installs the exact package versions pinned in `uv.lock` into a local `.venv/` directory. Launch Jupyter with

```bash
uv run jupyter lab
```

or, in VS Code, select `.venv` as the notebook kernel. To get new materials during the semester, run `git pull` followed by `uv sync`.

## Slides

The slides are Markdown files rendered in the browser. To view them locally, serve the repository with Python's built-in web server from its root directory:

```bash
uv run python -m http.server
```

Then open [http://localhost:8000/?p=lecture1.md](http://localhost:8000/?p=lecture1.md), replacing `lecture1.md` with the lecture you want. Opening `index.html` directly from disk does not work, since browsers block it from loading the Markdown file.
