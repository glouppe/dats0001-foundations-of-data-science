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

.center[The mean-field Gaussian for a correlated Gaussian posterior. <br>Too narrow in every direction, it is overconfident.]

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

The mean field captures the posterior means exactly. Its variances $1 / \Lambda\_{jj}$ are conditional variances. With $\mathbf{z}\_{-j}$, all the latent variables but $z\_j$, held fixed,
$$\log p(\mathbf{z} \mid \mathbf{x}) = -\frac{1}{2} \Lambda\_{jj} z\_j^2 + (\text{terms linear in } z\_j) + \text{const},$$
the log density of a Gaussian in $z\_j$, so $\mathbb{V}[z\_j \mid \mathbf{z}\_{-j}, \mathbf{x}] = 1 / \Lambda\_{jj}$.
By the law of total variance,
$$\Sigma\_{jj} = \mathbb{V}[z\_j \mid \mathbf{x}] = \mathbb{E}\left[\mathbb{V}[z\_j \mid \mathbf{z}\_{-j}, \mathbf{x}]\right] + \mathbb{V}\left[\mathbb{E}[z\_j \mid \mathbf{z}\_{-j}, \mathbf{x}]\right] \geq \frac{1}{\Lambda\_{jj}},$$
with equality only when $z\_j$ is uncorrelated with the others. Every mean-field variance is therefore too small.

---

class: middle

## Automatic differentiation variational inference

For most models, such as the projectile, the ELBO has no closed form, and its optimum cannot be derived by hand as for the Gaussian posterior. .bold[Automatic differentiation variational inference] (ADVI) maximizes it by stochastic gradient ascent, for any model whose log density $\log p(\mathbf{x}, \mathbf{z})$ is written as a differentiable program. It proceeds in three steps.
1. Map the latent variables to $\mathbb{R}^m$, where a Gaussian is a sensible family.
2. Choose a Gaussian family in $\mathbb{R}^m$.
3. Estimate the gradient of the ELBO by sampling, and follow it.

.footnote[Credits: [Kucukelbir et al](https://arxiv.org/abs/1603.00788), 2016.]

---

class: middle

## Step 1: unconstrained space

Latent variables may be constrained, such as $v > 0$ and $0 < \alpha < \pi / 2$ for the projectile. A Gaussian puts mass everywhere, including where the prior is zero. ADVI therefore maps the latent variables to $\mathbb{R}^m$ with an invertible map $T$, as
$$\boldsymbol{\zeta} = T(\mathbf{z}),$$
for instance $\zeta = \log z$ for $z > 0$. Mapping the latent variables changes their density. The change of variables theorem tells how.

.center.width-70[![](figures/lec9/advi-transform.png)]

.center[A density on $z > 0$, and the density of $\zeta = \log z$, on the whole real line.]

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
$$\begin{aligned}
p\_\zeta(a) &= p\_z(T^{-1}(a)) \, \frac{d T^{-1}(a)}{da} \\\\
&= p\_z(z) \, \frac{1}{T'(z)}, \qquad z = T^{-1}(a),
\end{aligned}$$
since the derivative of the inverse is the inverse of the derivative.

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

Both regions carry the same mass, $p(\boldsymbol{\zeta}) \left| \det J\_T(\mathbf{z}) \right| dV = p(\mathbf{z}) \, dV$. This gives the .bold[change of variables] theorem,
$$p(\boldsymbol{\zeta}) = p(\mathbf{z}) \left| \det J\_T(\mathbf{z}) \right|^{-1} \quad \Leftrightarrow \quad p(\mathbf{z}) = p(\boldsymbol{\zeta}) \left| \det J\_T(\mathbf{z}) \right|, \qquad \mathbf{z} = T^{-1}(\boldsymbol{\zeta}).$$

---

class: middle

ADVI reparameterizes $\mathbf{z}$. It draws $\boldsymbol{\zeta} \sim q(\boldsymbol{\zeta})$ and sets $\mathbf{z} = T^{-1}(\boldsymbol{\zeta})$. By the theorem, the density of $\mathbf{z}$ is $q(\mathbf{z}) = q(\boldsymbol{\zeta}) \left| \det J\_{T^{-1}}(\boldsymbol{\zeta}) \right|^{-1}$, and the ELBO becomes an expectation over $\boldsymbol{\zeta}$,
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

In $\mathbb{R}^m$, the variational family is Gaussian, with variational parameters $\phi$.
- Mean field, $q(\boldsymbol{\zeta}; \phi) = \mathcal{N}(\boldsymbol{\zeta} \mid \boldsymbol{\mu}, \text{diag}(\boldsymbol{\sigma}^2))$, with $\phi = (\boldsymbol{\mu}, \boldsymbol{\sigma})$.
- Full rank, $q(\boldsymbol{\zeta}; \phi) = \mathcal{N}(\boldsymbol{\zeta} \mid \boldsymbol{\mu}, \mathbf{L} \mathbf{L}^T)$, with $\phi = (\boldsymbol{\mu}, \mathbf{L})$ and $\mathbf{L}$ lower triangular.

In both, $\boldsymbol{\zeta} = \boldsymbol{\mu} + \mathbf{L} \boldsymbol{\epsilon}$ with $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, and $\mathbf{L} = \text{diag}(\boldsymbol{\sigma})$ for the mean field.

The ELBO becomes $\mathcal{L}(\phi) = \mathbb{E}\_{q(\boldsymbol{\zeta}; \phi)}\left[g\_\phi(\boldsymbol{\zeta})\right]$, with
$$g\_\phi(\boldsymbol{\zeta}) = \log p(\mathbf{x}, T^{-1}(\boldsymbol{\zeta})) + \log \left| \det J\_{T^{-1}}(\boldsymbol{\zeta}) \right| - \log q(\boldsymbol{\zeta}; \phi).$$

---

class: middle

## Step 3: stochastic gradients

The expectation is over $q$, which depends on $\phi$. Writing $\boldsymbol{\zeta} = \boldsymbol{\mu} + \mathbf{L} \boldsymbol{\epsilon}$ moves $\phi$ inside the expectation. This is the .bold[reparameterization],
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

MCMC samples the posterior, and becomes exact as the chains grow. VI optimizes over a family, and is only as good as the family: with the reverse divergence, it typically underestimates the variance.

VI is fast, and scales to large data sets with stochastic gradients. The Laplace approximation is another Gaussian approximation, fitted at the mode with the curvature there, where VI optimizes the ELBO.

Calibration and posterior predictive checks apply to VI as to MCMC.

---

class: middle

# Amortized variational inference

---

class: middle

## Amortized variational inference

With $N$ observations $\mathbf{x}\_i$, each with its own latent variables $\mathbf{z}\_i$, VI fits one distribution $q(\mathbf{z}\_i)$ per observation.

.bold[Amortized] VI instead trains one network $f(\mathbf{x}; \varphi)$ that maps any observation to the parameters of its variational distribution,
$$q(\mathbf{z}\_i \mid \mathbf{x}\_i; \varphi) = q(\mathbf{z}\_i \mid f(\mathbf{x}\_i; \varphi)).$$
The network is trained by maximizing the expected ELBO over observations,
$$\varphi^\* = \arg\max\_\varphi \mathbb{E}\_{p(\mathbf{x})}\left[\mathbb{E}\_{q(\mathbf{z} \mid \mathbf{x}; \varphi)}\left[\log p(\mathbf{x}, \mathbf{z}) - \log q(\mathbf{z} \mid \mathbf{x}; \varphi)\right]\right],$$
estimated by averaging over the observations $\mathbf{x}\_1, \ldots, \mathbf{x}\_N$. Once trained, the variational distribution of a new observation costs one pass through the network.

---

class: middle

## Normalizing flows

A Gaussian is too simple for a curved posterior such as the projectile's. A .bold[normalizing flow] composes $K$ invertible networks, each also taking $\mathbf{x}$ as input,
$$\mathbf{z}\_K = g\_K \circ \cdots \circ g\_1(\mathbf{z}\_0), \qquad \mathbf{z}\_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}).$$
By the change of variables,
$$\log q(\mathbf{z}\_K \mid \mathbf{x}) = \log p(\mathbf{z}\_0) - \sum\_{k=1}^K \log \left| \det J\_{g\_k}(\mathbf{z}\_{k-1}) \right|.$$

.center.width-70[![](figures/lec9/normalizing-flow.png)]

.center[A Gaussian through two invertible functions.]

---

class: middle

.italic[Example.] One conditional flow $q(v, \alpha \mid x; \varphi)$ for the projectile, trained with the expected ELBO over landing distances $x \sim p(x)$ simulated from the model.

.center.width-70[![](figures/lec9/amortized-flow.png)]

.center[The flow (blue) against MCMC (grey), for three landing distances. <br>Each posterior costs one pass through the flow, and follows the curved ridge.]

---

class: middle

With model parameters $\theta$ shared by all observations, the network and the model are fitted together, by maximizing the expected ELBO in both,
$$\varphi^\*, \theta^\* = \arg\max\_{\varphi, \theta} \mathbb{E}\_{p(\mathbf{x})}\left[\mathbb{E}\_{q(\mathbf{z} \mid \mathbf{x}; \varphi)}\left[\log p(\mathbf{x}, \mathbf{z} \mid \theta) - \log q(\mathbf{z} \mid \mathbf{x}; \varphi)\right]\right],$$
estimated by averaging over the observations $\mathbf{x}\_1, \ldots, \mathbf{x}\_N$.

---

class: middle

Maximizing the expected ELBO in both $\varphi$ and $\theta$ is variational EM. The network $f$ replaces the E-step, and gradient steps on $\theta$ replace the M-step. When $p(\mathbf{x} \mid \mathbf{z}, \theta)$ is also a neural network, the model is a .bold[variational autoencoder], with $q$ as encoder and $p(\mathbf{x} \mid \mathbf{z}, \theta)$ as decoder.

.footnote[Credits: [Kingma and Welling](https://arxiv.org/abs/1312.6114), 2013.]

---

class: end-slide, center
count: false

The end.
