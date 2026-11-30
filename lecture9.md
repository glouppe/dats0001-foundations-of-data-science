class: middle, center, title-slide

# Foundations of Data Science

Lecture 9: Variational inference

<br><br>
Prof. Gilles Louppe<br>
[g.louppe@uliege.be](mailto:g.louppe@uliege.be)

---

class: middle

.center.width-50[![](figures/lec9/lvm.svg)]

Given observed variables $\mathbf{x}$ and $m$ latent variables $\mathbf{z} = (z\_1, \ldots, z\_m)$, we want the posterior
$$p(\mathbf{z} \mid \mathbf{x}) = \frac{p(\mathbf{x} \mid \mathbf{z}) p(\mathbf{z})}{p(\mathbf{x})}, \qquad p(\mathbf{x}) = \int p(\mathbf{x}, \mathbf{z}) d\mathbf{z}.$$
The integral is intractable in most models, and so is the posterior.

.info[

In this lecture, the latent variables $\mathbf{z}$ gather all the unknowns, parameters included.

]

---

class: middle

.italic[Example.] A ball is thrown from a height of 1.5 m with speed $v$ and angle $\alpha$, and lands at distance $x$, measured with a noise of 0.5 m. Here $\mathbf{z} = (v, \alpha)$, with uniform priors. Many speeds and angles land at the same distance, so the posterior is a curved ridge.

.center.width-70[![](figures/lec9/projectile.png)]

.center[

Left: the posterior $p(v, \alpha \mid x\_\text{obs})$, sampled by MCMC. <br>Right: trajectories of posterior draws of $(v, \alpha)$, all landing near $x\_\text{obs}$.

]

---

class: middle

# Variational inference

---

class: middle

.bold[Variational inference] (VI) approximates the posterior by the closest distribution in a family $\mathcal{Q}$ of simpler distributions,
$$q^\* = \arg\min\_{q \in \mathcal{Q}} \text{KL}(q(\mathbf{z}) \\| p(\mathbf{z} \mid \mathbf{x})).$$

---

class: middle

The KL divergence is not symmetric. The .bold[forward] divergence $\text{KL}(p(\mathbf{z} \mid \mathbf{x}) \\| q(\mathbf{z}))$ is an expectation over the posterior, so it would need samples of the posterior. VI minimizes the .bold[reverse] divergence $\text{KL}(q(\mathbf{z}) \\| p(\mathbf{z} \mid \mathbf{x}))$, an expectation over $q$.

.center.width-45[![](figures/lec9/kl-directions.png)]

.center[

A two-mode $p$, and the Gaussians $q$ that minimize each divergence. <br>$\text{KL}(p \\| q)$ spreads $q$ over both modes, $\text{KL}(q \\| p)$ settles on one of them.

]

---

class: middle

## Evidence lower bound

Expanding the reverse divergence with Bayes' rule,
$$\begin{aligned}
\text{KL}(q(\mathbf{z}) \\| p(\mathbf{z} \mid \mathbf{x})) &= \mathbb{E}\_{q(\mathbf{z})}\left[\log q(\mathbf{z}) - \log p(\mathbf{z} \mid \mathbf{x})\right] \\\\
&= \mathbb{E}\_{q(\mathbf{z})}\left[\log q(\mathbf{z}) - \log p(\mathbf{x}, \mathbf{z})\right] + \log p(\mathbf{x}) \\\\
&= -\mathcal{L}(q) + \log p(\mathbf{x}),
\end{aligned}$$
where $\mathcal{L}(q) = \mathbb{E}\_{q(\mathbf{z})}\left[\log \frac{p(\mathbf{x}, \mathbf{z})}{q(\mathbf{z})}\right]$ is the .bold[evidence lower bound] (ELBO). Since $\log p(\mathbf{x})$ does not depend on $q$,
$$q^\* = \arg\min\_{q \in \mathcal{Q}} \text{KL}(q(\mathbf{z}) \\| p(\mathbf{z} \mid \mathbf{x})) = \arg\max\_{q \in \mathcal{Q}} \mathcal{L}(q).$$
Unlike the KL divergence, the ELBO involves only the joint density $p(\mathbf{x}, \mathbf{z})$, which we can evaluate.

---

class: middle

## Variational family

A .bold[variational family] is a parametric family of distributions over $\mathbf{z}$,
$$\mathcal{Q} = \\{ q(\mathbf{z}; \phi) : \phi \in \Phi \\},$$
indexed by .bold[variational parameters] $\phi$. For instance, the Gaussians $\mathcal{N}(\mathbf{z} \mid \boldsymbol{\mu}, \boldsymbol{\Sigma})$, with $\phi = (\boldsymbol{\mu}, \boldsymbol{\Sigma})$.

Its members must be easy to sample from and to evaluate, since the ELBO is an expectation over $q$ of $\log p(\mathbf{x}, \mathbf{z}) - \log q(\mathbf{z})$.

---

class: middle

Each $q \in \mathcal{Q}$ is $q(\mathbf{z}; \phi)$ for some $\phi \in \Phi$. The search over distributions becomes a search over parameters,
$$q^\* = \arg\max\_{q \in \mathcal{Q}} \mathcal{L}(q) = q(\mathbf{z}; \phi^\*), \qquad \phi^\* = \arg\max\_{\phi \in \Phi} \mathcal{L}(\phi),$$
with $\mathcal{L}(\phi) = \mathbb{E}\_{q(\mathbf{z}; \phi)}\left[\log p(\mathbf{x}, \mathbf{z}) - \log q(\mathbf{z}; \phi)\right]$.

.center.width-45[![](figures/lec9/variational-family.png)]

.center[

The optimum $q(\mathbf{z}; \phi^\*)$ is where a level set of $\text{KL}(q \Vert p(\mathbf{z} \mid \mathbf{x}))$ touches $\mathcal{Q}$. <br>If $p(\mathbf{z} \mid \mathbf{x}) \in \mathcal{Q}$, the optimum is the posterior itself.

]

---

class: middle

## Mean-field variational inference

The simplest choice of $\mathcal{Q}$ makes the latent variables independent,
$$q(\mathbf{z}; \phi) = \prod\_{j=1}^m q\_j(z\_j; \phi\_j),$$
each factor with its own variational parameters. This is the .bold[mean-field] family. With Gaussian factors, $\phi\_j = (\mu\_j, \sigma\_j)$.

Independence makes $q$ easy to sample and to evaluate, but it cannot represent correlations between the latent variables.

---

class: middle

Fitted to a correlated posterior, the mean field gets the means right. However, it misses the correlations and .bold[underestimates] every variance.

.center.width-45[![](figures/lec9/mean-field.png)]

.center[The mean-field Gaussian for a correlated Gaussian posterior. <br>Its marginal variances are too small, so it is overconfident.]

---

class: middle

To show it, we fit the mean field to a Gaussian posterior $p(\mathbf{z} \mid \mathbf{x}) = \mathcal{N}(\mathbf{z} \mid \boldsymbol{\mu}, \boldsymbol{\Sigma})$, for which the ELBO has a closed form. With the precision matrix $\boldsymbol{\Lambda} = \boldsymbol{\Sigma}^{-1}$,
$$\log p(\mathbf{z} \mid \mathbf{x}) = -\frac{1}{2} (\mathbf{z} - \boldsymbol{\mu})^T \boldsymbol{\Lambda} (\mathbf{z} - \boldsymbol{\mu}) + \text{const}.$$
For mean-field Gaussian factors $q(\mathbf{z}; \phi) = \mathcal{N}(\mathbf{z} \mid \mathbf{m}, \text{diag}(\mathbf{s}^2))$, writing $\log p(\mathbf{x}, \mathbf{z}) = \log p(\mathbf{z} \mid \mathbf{x}) + \log p(\mathbf{x})$, the ELBO is
$$\begin{aligned}
\mathcal{L}(\phi) &= \mathbb{E}\_{q(\mathbf{z}; \phi)}\left[\log p(\mathbf{z} \mid \mathbf{x})\right] - \mathbb{E}\_{q(\mathbf{z}; \phi)}\left[\log q(\mathbf{z}; \phi)\right] + \log p(\mathbf{x}) \\\\
&= -\frac{1}{2} \mathbb{E}\_{q(\mathbf{z}; \phi)}\left[(\mathbf{z} - \boldsymbol{\mu})^T \boldsymbol{\Lambda} (\mathbf{z} - \boldsymbol{\mu})\right] + \sum\_j \log s\_j + \text{const},
\end{aligned}$$
since the entropy of a Gaussian, $-\mathbb{E}\_q[\log q]$, is $\sum\_j \log s\_j$ up to a constant.

---

class: middle

The expectation expands term by term,
$$\begin{aligned}
\mathbb{E}\_{q(\mathbf{z}; \phi)}\left[(\mathbf{z} - \boldsymbol{\mu})^T \boldsymbol{\Lambda} (\mathbf{z} - \boldsymbol{\mu})\right] &= \sum\_{j, k} \Lambda\_{jk} \mathbb{E}\_{q}\left[(z\_j - \mu\_j)(z\_k - \mu\_k)\right] \\\\
&= \sum\_{j, k} \Lambda\_{jk} \left[(m\_j - \mu\_j)(m\_k - \mu\_k) + \text{Cov}\_q(z\_j, z\_k)\right] \\\\
&= (\mathbf{m} - \boldsymbol{\mu})^T \boldsymbol{\Lambda} (\mathbf{m} - \boldsymbol{\mu}) + \sum\_j \Lambda\_{jj} s\_j^2,
\end{aligned}$$
since under $q$ the factors are independent, $\text{Cov}\_q(z\_j, z\_k) = 0$ for $j \neq k$, and $\text{Cov}\_q(z\_j, z\_j) = s\_j^2$. Hence
$$\mathcal{L}(\phi) = -\frac{1}{2} (\mathbf{m} - \boldsymbol{\mu})^T \boldsymbol{\Lambda} (\mathbf{m} - \boldsymbol{\mu}) - \frac{1}{2} \sum\_j \Lambda\_{jj} s\_j^2 + \sum\_j \log s\_j + \text{const}.$$
Setting the gradients to zero gives $\mathbf{m} = \boldsymbol{\mu}$ and $s\_j^2 = 1 / \Lambda\_{jj}$, from
$$\nabla\_{\mathbf{m}} \mathcal{L} = -\boldsymbol{\Lambda} (\mathbf{m} - \boldsymbol{\mu}) = \mathbf{0}, \qquad \frac{\partial \mathcal{L}}{\partial s\_j} = -\Lambda\_{jj} s\_j + \frac{1}{s\_j} = 0.$$

---

class: middle

The mean field captures the posterior means exactly. To compare its variances $s\_j^2 = 1 / \Lambda\_{jj}$ with the posterior variances $\Sigma\_{jj}$, let $\mathbf{e}\_j$ be the $j$-th basis vector, $\boldsymbol{\Sigma}^{1/2}$ the symmetric square root of $\boldsymbol{\Sigma}$, and
$$\mathbf{a} = \boldsymbol{\Sigma}^{1/2} \mathbf{e}\_j, \qquad \mathbf{b} = \boldsymbol{\Sigma}^{-1/2} \mathbf{e}\_j.$$
Then
$$\begin{aligned}
\mathbf{a}^T \mathbf{b} &= \mathbf{e}\_j^T \boldsymbol{\Sigma}^{1/2} \boldsymbol{\Sigma}^{-1/2} \mathbf{e}\_j = \mathbf{e}\_j^T \mathbf{e}\_j = 1, \\\\
\mathbf{a}^T \mathbf{a} &= \mathbf{e}\_j^T \boldsymbol{\Sigma}^{1/2} \boldsymbol{\Sigma}^{1/2} \mathbf{e}\_j = \mathbf{e}\_j^T \boldsymbol{\Sigma} \mathbf{e}\_j = \Sigma\_{jj}, \\\\
\mathbf{b}^T \mathbf{b} &= \mathbf{e}\_j^T \boldsymbol{\Sigma}^{-1/2} \boldsymbol{\Sigma}^{-1/2} \mathbf{e}\_j = \mathbf{e}\_j^T \boldsymbol{\Lambda} \mathbf{e}\_j = \Lambda\_{jj}.
\end{aligned}$$
By the Cauchy-Schwarz inequality, $(\mathbf{a}^T \mathbf{b})^2 \leq (\mathbf{a}^T \mathbf{a})(\mathbf{b}^T \mathbf{b})$, so $1 \leq \Sigma\_{jj} \Lambda\_{jj}$ and
$$s\_j^2 = \frac{1}{\Lambda\_{jj}} \leq \Sigma\_{jj},$$
with equality only when $z\_j$ is uncorrelated with the others. Every mean-field variance is too small.

---

class: middle

## Automatic differentiation variational inference

For most models, such as the projectile, the ELBO has no closed form. ADVI maximizes it by stochastic gradient ascent, given only a differentiable $\log p(\mathbf{x}, \mathbf{z})$, in three steps.
1. Map the latent variables to $\mathbb{R}^m$.
2. Choose a Gaussian family in $\mathbb{R}^m$.
3. Follow sampled gradients of the ELBO.

.footnote[Credits: [Kucukelbir et al](https://arxiv.org/abs/1603.00788), 2016.]

---

class: middle

## Step 1: unconstrained space

ADVI approximates the posterior with a Gaussian, which puts mass on all of $\mathbb{R}^m$. The latent variables are often constrained, as the speed of the projectile is positive. ADVI therefore maps them to $\mathbb{R}^m$ with an invertible $T$, as $\boldsymbol{\zeta} = T(\mathbf{z})$.

.center.width-70[![](figures/lec9/advi-transform.png)]

.center[A density on $z > 0$, and the density of $\zeta = \log z$. <br>The map changes the density.]

---

class: middle

## Change of variables

Let $\mathbf{z} \sim p(\mathbf{z})$ and $\boldsymbol{\zeta} = T(\mathbf{z}) \sim p(\boldsymbol{\zeta})$, with $T$ invertible and differentiable.

.center.width-45[![](figures/lec9/change-of-variables.png)]

.center[Each interval of $z$ and its image under $T$ carry the same mass. <br>Where $T$ is steep, around 0, the image is wider and the density of $\zeta$ lower.]

---

class: middle

In one dimension, with $T$ increasing, $\zeta \leq a$ holds exactly when $z \leq T^{-1}(a)$. The cumulative distribution functions are therefore equal,
$$P(\zeta \leq a) = P(z \leq T^{-1}(a)).$$
Differentiating both sides with respect to $a$, by the chain rule,
$$p\_\zeta(a) = p\_z(T^{-1}(a)) \, \frac{d T^{-1}(a)}{da}.$$
Differentiating $T(T^{-1}(a)) = a$ in the same way gives
$$T'(T^{-1}(a)) \, \frac{d T^{-1}(a)}{da} = 1 \quad \Rightarrow \quad p\_\zeta(a) = p\_z(z) \, \frac{1}{T'(z)}, \qquad z = T^{-1}(a).$$

For $T$ decreasing, the inequality flips, $P(\zeta \leq a) = 1 - P(z \leq T^{-1}(a))$, and the derivative changes sign. In both cases,
$$p\_\zeta(\zeta) = p\_z(z) \left| T'(z) \right|^{-1}, \qquad z = T^{-1}(\zeta).$$

---

class: middle

In $m$ dimensions, $T$ is close to its linear approximation around $\mathbf{z}$,
$$T(\mathbf{z} + \boldsymbol{\delta}) \approx T(\mathbf{z}) + J\_T(\mathbf{z}) \boldsymbol{\delta},$$
with $J\_T$ the Jacobian of $T$. A linear map scales volumes by the absolute value of its determinant. A small region of volume $dV$ around $\mathbf{z}$ goes to a region of volume $\left| \det J\_T(\mathbf{z}) \right| dV$ around $\boldsymbol{\zeta}$.

.center.width-70[![](figures/lec9/change-of-variables-2d.png)]

.center[A small square of volume $dV$, and its image under $T$, close to the parallelogram <br>spanned by the Jacobian (dashed).]

---

class: middle

Both regions carry the same mass, therefore $p(\mathbf{z}) \, dV = p(\boldsymbol{\zeta}) \left| \det J\_T(\mathbf{z}) \right| dV$. This gives the .bold[change of variables] theorem,
$$p(\boldsymbol{\zeta}) = p(\mathbf{z}) \left| \det J\_T(\mathbf{z}) \right|^{-1} \quad \Leftrightarrow \quad p(\mathbf{z}) = p(\boldsymbol{\zeta}) \left| \det J\_T(\mathbf{z}) \right|, \qquad \mathbf{z} = T^{-1}(\boldsymbol{\zeta}).$$

.center.width-70[![](figures/lec9/change-of-variables-density.png)]

.center[

A Gaussian $p(\mathbf{z})$, and the density of $\boldsymbol{\zeta} = T(\mathbf{z}) = (z\_1 / 2, z\_2)$. <br>The columns over the square and over its image have the same volume.

]

---

class: middle

ADVI reparameterizes $\mathbf{z}$. It draws $\boldsymbol{\zeta} \sim q(\boldsymbol{\zeta})$ and sets $\mathbf{z} = T^{-1}(\boldsymbol{\zeta})$. By the theorem, the density of $\mathbf{z}$ is $q(\mathbf{z}) = q(\boldsymbol{\zeta}) \left| \det J\_T(\mathbf{z}) \right|$.

Since ADVI evaluates $T^{-1}$, we write this Jacobian in terms of $T^{-1}$. Differentiating $T(T^{-1}(\boldsymbol{\zeta})) = \boldsymbol{\zeta}$ with the chain rule, as in one dimension,
$$J\_T(\mathbf{z}) \, J\_{T^{-1}}(\boldsymbol{\zeta}) = I \quad \Rightarrow \quad \left| \det J\_T(\mathbf{z}) \right| = \left| \det J\_{T^{-1}}(\boldsymbol{\zeta}) \right|^{-1}.$$
The ELBO becomes an expectation over $\boldsymbol{\zeta}$,
$$\begin{aligned}
\mathcal{L}(q) &= \mathbb{E}\_{q(\mathbf{z})}\left[\log p(\mathbf{x}, \mathbf{z}) - \log q(\mathbf{z})\right] \\\\
&= \mathbb{E}\_{q(\boldsymbol{\zeta})}\left[\log p(\mathbf{x}, T^{-1}(\boldsymbol{\zeta})) + \log \left| \det J\_{T^{-1}}(\boldsymbol{\zeta}) \right| - \log q(\boldsymbol{\zeta})\right].
\end{aligned}$$

---

class: middle

.italic[Example.] For the projectile, $v \in (0, 10)$ and $\alpha \in (0, \pi / 2)$. The logistic function $\sigma(\zeta) = 1 / (1 + e^{-\zeta})$ maps $\mathbb{R}$ onto $(0, 1)$, so
$$T^{-1}(\boldsymbol{\zeta}) = \left(10 \, \sigma(\zeta\_1), \frac{\pi}{2} \sigma(\zeta\_2)\right)$$
maps $\mathbb{R}^2$ onto the box. Its Jacobian is diagonal, and $\sigma'(\zeta) = \sigma(\zeta)(1 - \sigma(\zeta))$, so
$$\begin{aligned}
&\log p(x, T^{-1}(\boldsymbol{\zeta})) + \log \left| \det J\_{T^{-1}}(\boldsymbol{\zeta}) \right| \\\\
&= \log p(x, v, \alpha) + \log\left[10 \, \sigma'(\zeta\_1)\right] + \log\left[\frac{\pi}{2} \sigma'(\zeta\_2)\right].
\end{aligned}$$

---

class: middle

.center.width-70[![](figures/lec9/projectile-zeta.png)]

.center[The posterior in $(v, \alpha)$ and in $\boldsymbol{\zeta}$. It still curves in $\boldsymbol{\zeta}$, where ADVI fits a Gaussian.]

---

class: middle

## Step 2: Gaussian family

In $\mathbb{R}^m$, the family is chosen to be Gaussian, with variational parameters $\phi$.
- Mean field, $q(\boldsymbol{\zeta}; \phi) = \mathcal{N}(\boldsymbol{\zeta} \mid \boldsymbol{\mu}, \text{diag}(\boldsymbol{\sigma}^2))$, with $\phi = (\boldsymbol{\mu}, \boldsymbol{\sigma})$.
- Full rank, $q(\boldsymbol{\zeta}; \phi) = \mathcal{N}(\boldsymbol{\zeta} \mid \boldsymbol{\mu}, \mathbf{L} \mathbf{L}^T)$, with $\phi = (\boldsymbol{\mu}, \mathbf{L})$ and $\mathbf{L}$ lower triangular.

In both, $\boldsymbol{\zeta} = \boldsymbol{\mu} + \mathbf{L} \boldsymbol{\epsilon}$ with $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, and $\mathbf{L} = \text{diag}(\boldsymbol{\sigma})$ for the mean field.

The ELBO becomes $\mathcal{L}(\phi) = \mathbb{E}\_{q(\boldsymbol{\zeta}; \phi)}\left[g\_\phi(\boldsymbol{\zeta})\right]$, with
$$g\_\phi(\boldsymbol{\zeta}) = \log p(\mathbf{x}, T^{-1}(\boldsymbol{\zeta})) + \log \left| \det J\_{T^{-1}}(\boldsymbol{\zeta}) \right| - \log q(\boldsymbol{\zeta}; \phi).$$

---

class: middle

## Step 3: stochastic gradients

The expectation is over $q$, which depends on $\phi$. Writing $\boldsymbol{\zeta} = \boldsymbol{\mu} + \mathbf{L} \boldsymbol{\epsilon}$ moves $\phi$ inside the expectation. This is the .bold[reparameterization trick],
$$\begin{aligned}
\mathcal{L}(\phi) &= \mathbb{E}\_{\mathcal{N}(\boldsymbol{\epsilon} \mid \mathbf{0}, \mathbf{I})}\left[g\_\phi(\boldsymbol{\mu} + \mathbf{L} \boldsymbol{\epsilon})\right], \\\\
\nabla\_\phi \mathcal{L}(\phi) &= \mathbb{E}\_{\mathcal{N}(\boldsymbol{\epsilon} \mid \mathbf{0}, \mathbf{I})}\left[\nabla\_\phi \, g\_\phi(\boldsymbol{\mu} + \mathbf{L} \boldsymbol{\epsilon})\right] \\\\
&\approx \frac{1}{B} \sum\_{b=1}^B \nabla\_\phi \, g\_\phi(\boldsymbol{\mu} + \mathbf{L} \boldsymbol{\epsilon}\_b), \qquad \boldsymbol{\epsilon}\_b \sim \mathcal{N}(\mathbf{0}, \mathbf{I}).
\end{aligned}$$
Automatic differentiation computes each gradient. Stochastic gradient ascent follows this unbiased estimate.

---

class: middle

.italic[Example.] ADVI on the projectile, with a mean-field Gaussian in $\boldsymbol{\zeta}$.

.center.width-45[![](figures/lec9/projectile-mean-field.png)]

.center[It covers only the middle of the ridge, <br>and misses how $v$ and $\alpha$ vary together along it.]

---

class: middle

.italic[Example.] ADVI on the projectile, with a full-rank Gaussian in $\boldsymbol{\zeta}$.

.center.width-45[![](figures/lec9/projectile-full-rank.png)]

.center[The full-rank Gaussian tilts with the ridge, slightly, but cannot follow its curve. <br>It also covers only the middle.]

---

class: middle

## VI or MCMC?

MCMC becomes exact as the chains grow. VI is only as good as its family, and typically underestimates the variance, but it is fast and scales to large data sets.

---

class: end-slide, center
count: false

The end.
