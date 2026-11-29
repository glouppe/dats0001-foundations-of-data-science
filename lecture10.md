class: middle, center, title-slide

# Foundations of Data Science

Lecture 10: Simulation-based inference

<br><br>
Prof. Gilles Louppe<br>
[g.louppe@uliege.be](mailto:g.louppe@uliege.be)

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

.center.width-70[![](figures/lec10/normalizing-flow.png)]

.center[A Gaussian through two invertible functions.]

---

class: middle

.italic[Example.] One conditional flow $q(v, \alpha \mid x; \varphi)$ for the projectile, trained with the expected ELBO over landing distances $x \sim p(x)$ simulated from the model.

.center.width-70[![](figures/lec10/amortized-flow.png)]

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

class: middle

The parameters $\varphi$ of the inference model could be learned by maximizing the ELBO averaged over the dataset. 

However, because we want to amortize inference, we can rewrite the objective as the minimization of the expected forward KL divergence over the observations,
$$\varphi^* = \arg\min\_\varphi \mathbb{E}\_{p(x)} \left[ \text{KL}(p(z|x) || q(z | f(x; \varphi))) \right].$$

---

class: middle

While the forward KL divergence was previously inaccessible due to the lack of samples from the true posterior, in the amortized setting we can use samples from the joint distribution $p(z, x)$ to estimate the expected KL divergence!

$$\begin{aligned}
\mathbb{E}\_{p(x)} \left[ \text{KL}(p(z|x) || q(z | f(x; \varphi))) \right] &= \mathbb{E}\_{p(x)} \left[ \mathbb{E}\_{p(z|x)} \left[ \log \frac{p(z|x)}{q(z | f(x; \varphi))} \right] \right] \\\\
&= \mathbb{E}\_{p(x, z)} \left[ \log \frac{p(z|x)}{q(z | f(x; \varphi))} \right] \\\\
&= -\mathbb{E}\_{p(x, z)} \left[ \log q(z | f(x; \varphi)) \right] + \text{const}.
\end{aligned}$$

In other words, we can learn the inference model by maximizing the expected posterior log-density under the joint distribution! 

---

class: middle

## Neural posterior estimation (NPE)

Neural posterior estimation is an amortized variational inference method where the inference model is parameterized using neural networks.

.center.width-100[![](figures/lec10/npe-diagram.svg)]

.footnote[Credits: Adapted from [Deistler et al](https://arxiv.org/abs/2508.12939), 2025.]

---

class: middle

The variational distribution can be defined in different ways, such as
- $q(z | f(x; \varphi))$, using a simple distribution (e.g., Gaussian) and a .bold[neural network]  $f(x; \varphi)$ that outputs the parameters of the variational distribution given an observation $x$,
- or as $q(z | f(x; \varphi); \phi)$ using a flexible density estimator, such as (conditional) .bold[normalizing flows], with parameters $\phi$, and a neural network $f(x; \varphi)$ that outputs a sufficient statistic of $x$.

---

class: middle

For training, we can generate samples from the joint distribution $p(z, x)$ by first sampling $z \sim p(z)$ from the prior and then sampling $x \sim p(x|z)$ from the likelihood.

The parameters $\varphi$ (and $\phi$ if applicable) can then be learned by maximizing the expected posterior log-density using stochastic gradient ascent,
$$\begin{aligned}
\varphi^\*, \phi^\* &= \arg\max\_{\varphi, \phi} \mathbb{E}\_{p(x, z)} \left[ \log q(z | f(x; \varphi); \phi) \right]. 
\end{aligned}$$

---

class: middle

.center.width-10[![](figures/lec10/lightning.png)]

## Strengths and weaknesses

- NPE leverages neural networks to learn flexible inference models that can capture complex posterior distributions.
- NPE only requires samples from the joint distribution $p(z, x)$, making it applicable to a large class of models.
- NPE amortizes inference across multiple observations, making inference as fast as a forward pass through the neural network. However, this comes at the cost of an upfront training phase. 

---

class: middle

## Simulation-based inference

NPE is an example of simulation-based inference (SBI) methods, which are designed for scenarios where the likelihood $p(x|z)$ (resp. $p(x|\theta)$) is intractable but we can still generate samples from the joint distribution $p(z, x)$ (resp. $p(\theta, x)$) using a simulator.

SBI algorithms are a major evolution in Bayesian inference, enabling posterior inference in complex models where traditional methods fail, .bold[without simplifying assumptions].

---

class: middle

Alternative simulation-based inference algorithms include:
- Neural likelihood estimation (NLE): learns a surrogate likelihood model $q(x | \theta; \phi)$ using samples from $p(\theta, x)$, then performs inference using standard methods (e.g., MCMC, VI) with the surrogate likelihood.
- Neural ratio estimation (NRE): learns a likelihood-to-evidence ratio model $r(x, \theta; \phi) = \frac{p(x|\theta)}{p(x)}$ using samples from $p(\theta, x)$, then performs inference using standard methods with the learned ratio.
- Neural score estimation (NSE): learns a score function model $s(\theta | x; \phi) = \nabla_\theta \log p(\theta | x; \phi)$ using samples from $p(\theta, x)$, then performs inference using score-based methods.

These methods are not variational inference methods per se, but they share the same goal of approximating the posterior distribution in complex models.

---

class: end-slide, center
count: false

The end.
