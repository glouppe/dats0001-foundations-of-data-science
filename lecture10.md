class: middle, center, title-slide

# Foundations of Data Science

Lecture 10: Simulation-based inference

<br><br>
Prof. Gilles Louppe<br>
[g.louppe@uliege.be](mailto:g.louppe@uliege.be)

---

class: black-slide
background-image: url(figures/lec10/ocean-x.jpg)
background-size: cover

.overlay-box.overlay-top-left[
.overlay-title[Ocean currents]

.italic[Observations.] The height $x$ of the sea surface, measured coarsely by satellites along their tracks.
]

.footnote[Sea surface height, Gulf Stream off North Carolina, January 21, 2023, from 7 altimeters. Credits: NASA/JPL-Caltech/Copernicus Marine Service ([PIA25773](https://science.nasa.gov/photojournal/sea-level-visualization-of-gulf-stream)).]

---

class: black-slide

.bg-video[<video autoplay muted loop playsinline poster="figures/lec10/ocean-z-poster.jpg" src="figures/lec10/videos/ocean-z.mp4"></video>]

.overlay-box.overlay-top-left[
.overlay-title[Ocean currents]

.italic[Latent states.] The currents $z$ that shape the surface, the Gulf Stream, its jets and eddies.
]

.footnote[Perpetual Ocean, ECCO2 model. Credits: NASA/Goddard Space Flight Center Scientific Visualization Studio ([SVS 3827](https://svs.gsfc.nasa.gov/3827)).]

---

class: black-slide

.bg-video[<video autoplay muted loop playsinline poster="figures/lec10/ocean-theta-poster.jpg" src="figures/lec10/videos/ocean-theta.mp4"></video>]

.overlay-box.overlay-top-left[
.overlay-title[Ocean currents]

.italic[Parameters.] The constants $\theta$ of the ocean model, such as its viscosity $\nu$.
]

.footnote[Two-dimensional turbulence with the same forcing and three viscosities; current speed.]

---

class: black-slide

.bg-video[<video autoplay muted loop playsinline poster="figures/lec10/gw-x-poster.jpg" src="figures/lec10/videos/gw-x.mp4"></video>]

.overlay-box.overlay-top-left[
.overlay-title[Gravitational waves]

.italic[Observations.] The strain $x$ recorded by a LIGO detector. In time and frequency, a chirp rises out of the noise.
]

.footnote[Data: LIGO Hanford, GW150914, September 14, 2015 ([GWOSC](https://gwosc.org/events/GW150914/)). Strain filtered to 35–350 Hz (white), and its time-frequency transform, 20–512 Hz.]

---

class: black-slide

.bg-video[<video autoplay muted loop playsinline poster="figures/lec10/gw-z-poster.jpg" src="figures/lec10/videos/gw-z.mp4"></video>]

.overlay-box.overlay-top-left[
.overlay-title[Gravitational waves]

.italic[Latent states.] The signal $z$ of two black holes that spiral into each other, merge, and ripple space-time.
]

.footnote[Simulation: B. J. Kelly, C. Henze, T. Sandstrom, [NASA SVS 13197](https://svs.gsfc.nasa.gov/13197).]

---

class: black-slide
background-image: url(figures/lec10/gw-theta.jpg)
background-size: cover

.overlay-box.overlay-top-left[
.overlay-title[Gravitational waves]

.italic[Parameters.] The properties $\theta$ of the two black holes, their masses, spins, distance, orientation and position in the sky, 15 numbers in total.
]

.footnote[Illustration: LIGO/Caltech/MIT/Sonoma State (Aurore Simonnet).]

---

class: black-slide

.bg-video[<video autoplay muted loop playsinline poster="figures/lec10/exo-x-poster.jpg" src="figures/lec10/videos/exo-x.mp4"></video>]

.overlay-box.overlay-top-right.exo-spectrum[
![](figures/lec10/exo-x-spectrum.png)
]

.overlay-box.overlay-intro[
.overlay-title[Exoplanets]

.italic[Observations.] The spectrum $x$ of a planet, the brightness of its light at each wavelength.
]

.footnote[HR 8799 and four planets, Keck, 2009–2016: Jason Wang (Caltech), Christian Marois (NRC Herzberg), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Spectrum: simulated benchmark of [Vasist et al](https://arxiv.org/abs/2301.06575), 2023.]

---

class: black-slide
background-image: url(figures/lec10/exo-z.jpg)
background-size: cover

.overlay-box.overlay-intro[
.overlay-title[Exoplanets]

.italic[Latent states.] The atmosphere $z$, its temperature at each altitude, its molecules, its clouds.
]

.footnote[VHS 1256 b. Illustration: NASA, ESA, CSA, Joseph Olmsted (STScI).]

---

class: black-slide
background-image: url(figures/lec10/exo-theta.jpg)
background-size: cover

.overlay-box.overlay-intro[
.overlay-title[Exoplanets]

.italic[Parameters.] The bulk properties $\theta$ of the planet, its temperature, gravity, radius, chemical composition and clouds.
]

.footnote[Ten hot Jupiters studied with Hubble ([Sing et al](https://doi.org/10.1038/nature16068), 2016). Illustration: ESA/Hubble & NASA.]

---

class: middle

.center.width-80[![](figures/lec10/setup.svg)]

## Inverse problems

Given an observation $x$, we want the posterior
$$p(\theta \mid x) = \frac{p(x \mid \theta) \, p(\theta)}{p(x)}, \qquad p(x \mid \theta) = \int p(x \mid z) \, p(z \mid \theta) \, dz,$$
of the parameters $\theta$, with the latent states $z$ integrated out.

---

class: middle

.grid[
.kol-1-4[&nbsp;]
.kol-3-4[.flow.flow-right[Generation]]
]

.grid[
.kol-1-4[&nbsp;]
.kol-1-4[.center[.icons[![](figures/lec10/icons/des-questions.png)]<br>.bold[Prior] $p(\theta)$]]
.kol-1-4[.center[.icons[![](figures/lec10/icons/galaxie.png)![](figures/lec10/icons/exoplanet.png)]<br>.bold[Physics] $p(z \mid \theta)$]]
.kol-1-4[.center[.icons[![](figures/lec10/icons/observatoire.png)![](figures/lec10/icons/satellite.png)]<br>.bold[Instrument] $p(x \mid z)$]]
]

.recipe[
.grid[
.kol-1-4[.italic[Ocean currents]]
.kol-1-4[.center[viscosity, mixing, drag]]
.kol-1-4[.center[fluid dynamics]]
.kol-1-4[.center[altimetry, noise]]
]
.grid[
.kol-1-4[.italic[Gravitational waves]]
.kol-1-4[.center[masses, spins, distance]]
.kol-1-4[.center[general relativity]]
.kol-1-4[.center[detector response, noise]]
]
.grid[
.kol-1-4[.italic[Exoplanets]]
.kol-1-4[.center[temperature, composition, clouds]]
.kol-1-4[.center[radiative transfer]]
.kol-1-4[.center[spectrograph, noise]]
]
]

.grid[
.kol-1-4[&nbsp;]
.kol-3-4[.flow.flow-left[Inference]]
]

---

class: middle

# A minimal exoplanet simulator

---

class: middle

## Simulators

The model is a .bold[simulator], a program that draws $\theta \sim p(\theta)$, $z \sim p(z \mid \theta)$ and $x \sim p(x \mid z)$. It generates data, but it does not evaluate their density.

The latent states $z$ hold millions of variables, such as the currents at every point of the ocean, or the random numbers drawn inside the program. The likelihood
$$p(x \mid \theta) = \int p(x \mid z) \, p(z \mid \theta) \, dz$$
is then intractable.

---

class: middle

## A minimal exoplanet simulator

Prior, $\theta \sim p(\theta)$: six parameters, each uniform over a range.

.center[
<video poster="figures/lec10/toy-walk-1.png" muted loop autoplay playsinline class="anim">
<source src="figures/lec10/videos/toy-walk-1.mp4" type="video/mp4">
</video>
]

---

class: middle

## A minimal exoplanet simulator

Physics, $z = g(\theta)$: temperature, molecules and clouds at each pressure.

.center[
<video poster="figures/lec10/toy-walk-2.png" muted loop autoplay playsinline class="anim">
<source src="figures/lec10/videos/toy-walk-2.mp4" type="video/mp4">
</video>
]

---

class: middle

## A minimal exoplanet simulator

Radiative transfer, the light $f(\theta)$ that the atmosphere emits at each wavelength.

.center[
<video poster="figures/lec10/toy-walk-3.png" muted loop autoplay playsinline class="anim">
<source src="figures/lec10/videos/toy-walk-3.mp4" type="video/mp4">
</video>
]

---

class: middle

## A minimal exoplanet simulator

Instrument, $x \sim p(x \mid z)$: binned into 94 wavelengths, with noise.

.center[
<video poster="figures/lec10/toy-walk-4.png" muted loop autoplay playsinline class="anim">
<source src="figures/lec10/videos/toy-walk-4.mp4" type="video/mp4">
</video>
]

---

class: middle

## Prior predictive check

We draw $\theta \sim p(\theta)$, simulate $x$, and compare a summary statistic with known objects. Here, the J − K colour compares the brightness at 1.25 and 2.2 μm.

.center[
<video poster="figures/lec10/toy-prior-pc.png" muted loop autoplay playsinline class="anim">
<source src="figures/lec10/videos/toy-prior-pc.mp4" type="video/mp4">
</video>
]

The toy fails. Many draws are redder than any known object, and a real analysis would revise the prior or the physics first.

---

class: black-slide

.bg-video[<video autoplay muted loop playsinline poster="figures/lec10/galaxy-1.jpg" src="figures/lec10/videos/galaxy-1.mp4"></video>]

.overlay-box.overlay-bottom-left.narrow-box[
.overlay-title[Inference algorithms]

Algorithms for $p(\theta \mid x)$. Classical methods in blue, simulation-based inference in pink.
]

---

count: false
class: black-slide

.bg-video[<video autoplay muted playsinline poster="figures/lec10/galaxy-2.jpg" src="figures/lec10/videos/galaxy-2.mp4"></video>]

.overlay-box.overlay-bottom-left.narrow-box[
.overlay-title[Inference algorithms]

Algorithms for $p(\theta \mid x)$. Classical methods in blue, simulation-based inference in pink.
]

---

class: middle

# Neural posterior estimation

---

class: middle

## Amortized variational inference

Variational inference maximizes the ELBO of one observation $x$,
$$\mathcal{L}(\phi; x) = \mathbb{E}\_{q\_\phi(\theta \mid x)}\left[\log p(x, \theta) - \log q\_\phi(\theta \mid x)\right].$$
.bold[Amortized] VI fits one conditional variational distribution $q\_\phi(\theta \mid x)$ for all observations, by maximizing the ELBO on average,
$$\phi^\* = \arg\max\_\phi \mathbb{E}\_{p(x)}\left[\mathcal{L}(\phi; x)\right].$$

---

class: middle

## Normalizing flows

A Gaussian is too simple for most posteriors. A .bold[normalizing flow] composes $K$ invertible networks $g\_k$, each also taking $x$ as input,
$$\theta = g\_K \circ \cdots \circ g\_1(u\_0), \qquad u\_0 \sim \mathcal{N}(0, I).$$
By the change of variables, its density is exact,
$$\log q\_\phi(\theta \mid x) = \log \mathcal{N}(u\_0 \mid 0, I) - \sum\_{k=1}^K \log \left| \det J\_{g\_k}(u\_{k-1}) \right|, \qquad u\_k = g\_k(u\_{k-1}).$$

.center.width-70[![](figures/lec10/normalizing-flow.png)]

.center[A Gaussian through two invertible functions.]

---

class: middle

.italic[Example.] One conditional flow $q\_\phi(v, \alpha \mid x)$ for the projectile, trained with the expected ELBO over landing distances $x \sim p(x)$ simulated from the model.

.center.width-70[![](figures/lec10/amortized-flow.png)]

.center[The flow (blue) against MCMC (grey), for three landing distances. <br>Each posterior costs one pass through the flow, and follows the curved ridge.]

---

class: middle

## The forward KL divergence

The ELBO needs $\log p(x, \theta) = \log p(x \mid \theta) + \log p(\theta)$, which a simulator does not give.

Taking the KL divergence the other way, averaged over observations,
$$\begin{aligned}
\mathbb{E}\_{p(x)}\left[\text{KL}(p(\theta \mid x) \Vert q\_\phi(\theta \mid x))\right] &= \mathbb{E}\_{p(x)}\left[\mathbb{E}\_{p(\theta \mid x)}\left[\log p(\theta \mid x) - \log q\_\phi(\theta \mid x)\right]\right] \\\\
&= \mathbb{E}\_{p(x, \theta)}\left[\log p(\theta \mid x) - \log q\_\phi(\theta \mid x)\right] \\\\
&= -\mathbb{E}\_{p(x, \theta)}\left[\log q\_\phi(\theta \mid x)\right] + \text{const},
\end{aligned}$$
where the constant does not depend on $\phi$.

The last expectation runs over pairs $(\theta, x) \sim p(\theta, x)$, which the simulator draws as $\theta \sim p(\theta)$, then $x \sim p(x \mid \theta)$.

---

class: middle

## Neural posterior estimation

.bold[Neural posterior estimation] (NPE) trains a normalizing flow $q\_\phi(\theta \mid x)$ by minimizing
$$\phi^\* = \arg\min\_\phi \mathbb{E}\_{p(\theta, x)}\left[-\log q\_\phi(\theta \mid x)\right].$$

The parameters come from the prior and the observations from the simulator, so the likelihood is sampled but never evaluated.

The loss is the expected forward divergence, up to a constant. Its minimum, over a family rich enough, is the posterior itself, $q\_{\phi^\*}(\theta \mid x) = p(\theta \mid x)$ for every $x$.

.footnote[Credits: [Papamakarios and Murray](https://arxiv.org/abs/1605.06376), 2016.]

---

class: middle

.center[
<video poster="figures/lec10/npe-pipeline.png" muted loop autoplay playsinline class="anim" style="width: 100%;">
<source src="figures/lec10/videos/npe-pipeline.mp4" type="video/mp4">
</video>
]

The flow maps $\theta$ to a Gaussian in three steps $t\_1, t\_2, t\_3$, conditioned on features $h(x)$ of the spectrum,
$$\log q\_\phi(\theta \mid x) = \log \mathcal{N}(t\_3 \circ t\_2 \circ t\_1(\theta) \mid 0, I) + \sum\_{k=1}^{3} \log \left| \det J\_{t\_k} \right|.$$

---

class: middle

## Embedding network

The .bold[embedding network] compresses the spectrum into a few features $h(x)$, which condition the flow. For 94 wavelengths, a multilayer perceptron suffices, a stack of layers $h\_{l+1} = \sigma(W\_l h\_l + b\_l)$ with a nonlinear $\sigma$.

.center[
<video poster="figures/lec10/toy-embedding-arch.png" muted loop autoplay playsinline class="anim" style="width: 100%;">
<source src="figures/lec10/videos/toy-embedding.mp4" type="video/mp4">
</video>
]

The embedding is trained jointly with the flow, by the same loss.

---

class: middle

## Training

We simulate $N$ pairs $(\theta\_i, x\_i) \sim p(\theta, x)$ and minimize the empirical loss
$$\frac{1}{N} \sum\_{i=1}^{N} -\log q\_\phi(\theta\_i \mid x\_i)$$
by stochastic gradient descent. The simulations run once, in parallel, and the noise is drawn anew at each epoch.

.center[
<video poster="figures/lec10/toy-training.png" muted loop autoplay playsinline class="anim">
<source src="figures/lec10/videos/toy-training.mp4" type="video/mp4">
</video>
]

---

class: middle

## Amortization

Once trained, the network gives the posterior of any new spectrum in a fraction of a second.

.center[
<video poster="figures/lec10/toy-gallery.png" muted loop autoplay playsinline class="anim">
<source src="figures/lec10/videos/toy-gallery.mp4" type="video/mp4">
</video>
]

---

class: middle

## Results on the toy problem

We observe a spectrum $x\_\text{obs}$, simulated from parameters $\theta^\star$ hidden from the methods.

.center.width-100[![](figures/lec10/toy-xobs.png)]

---

class: middle

.center.width-65[![](figures/lec10/toy-corner.png)]

.center[NPE and MCMC agree, and both contain $\theta^\star$.]

---

class: middle

# Neural ratio estimation

---

class: middle

## Neural ratio estimation

The posterior is the prior times a ratio,
$$p(\theta \mid x) = p(\theta) \, r(x \mid \theta), \qquad r(x \mid \theta) = \frac{p(x \mid \theta)}{p(x)}.$$

.bold[Neural ratio estimation] (NRE) learns the likelihood-to-evidence ratio $r(x \mid \theta)$, then samples $p(\theta) \, r(x \mid \theta)$ by MCMC.

A classifier $d(\theta, x) \in (0, 1)$ learns to tell
- dependent pairs $(\theta, x) \sim p(\theta, x)$, simulated together (label 1),
- from independent pairs $\theta \sim p(\theta)$, $x \sim p(x)$, obtained by shuffling the $\theta$ of the simulated pairs (label 0).

---

class: middle

The classifier minimizes the binary cross-entropy,
$$\begin{aligned}
\ell(d) &= -\mathbb{E}\_{p(\theta, x)}\left[\log d(\theta, x)\right] - \mathbb{E}\_{p(\theta) p(x)}\left[\log (1 - d(\theta, x))\right] \\\\
&= -\int \left[ p(\theta, x) \log d(\theta, x) + p(\theta) p(x) \log (1 - d(\theta, x)) \right] d\theta \, dx.
\end{aligned}$$
For each $(\theta, x)$, the integrand has the form $a \log d + b \log(1 - d)$, maximal at $d = a / (a + b)$, so
$$d^\*(\theta, x) = \frac{p(\theta, x)}{p(\theta, x) + p(\theta) p(x)}.$$
The ratio of the classes recovers $r$,
$$\frac{d^\*(\theta, x)}{1 - d^\*(\theta, x)} = \frac{p(\theta, x)}{p(\theta) p(x)} = \frac{p(x \mid \theta)}{p(x)} = r(x \mid \theta).$$

.footnote[Credits: [Hermans et al](https://arxiv.org/abs/1903.04057), 2020.]

---

class: middle

.center.width-65[![](figures/lec10/toy-nre-corner.png)]

.center[NRE, sampled with emcee, against NPE and MCMC.]

---

class: middle

## Simulation-based inference

Each method learns one of the terms of Bayes' rule from simulated pairs $(\theta, x)$.

- .bold[NPE] learns the posterior $p(\theta \mid x)$, sampled directly.
- .bold[NRE] learns the ratio $p(x \mid \theta) / p(x)$, sampled by MCMC.
- .bold[NLE], neural likelihood estimation, learns the likelihood $p(x \mid \theta)$, sampled by MCMC.
- .bold[NSE], neural score estimation, learns the score $\nabla\_\theta \log p(\theta \mid x)$ of the posterior, sampled as in diffusion models.

.footnote[Credits: [Cranmer, Brehmer and Louppe](https://arxiv.org/abs/1911.01429), 2020.]

---

class: middle

# Checking the posterior

---

class: middle

## Calibration

We showed that the exact posterior is .bold[calibrated]. Its credible regions of level $\alpha$ contain the parameters of simulated experiments with probability $\alpha$.

.center[
<video poster="figures/lec10/toy-coverage.png" muted loop autoplay playsinline class="anim">
<source src="figures/lec10/videos/toy-coverage.mp4" type="video/mp4">
</video>
]

Each NPE posterior costs one pass, so the check on 1000 simulated spectra takes a minute.

---

class: middle

.avatars[![](figures/lec10/faces/arnaud.jpg)![](figures/lec10/faces/joeri.png)![](figures/lec10/faces/frozet.jpg)![](figures/lec10/faces/gilles.jpg)]

Neural posteriors can be .bold[overconfident], even when trained as recommended. Balancing the classifier, or the training of NPE, makes them conservative, which is safer for science.

.grid[
.kol-1-2[.center.width-100[![](figures/lec10/coverage-crisis.png)]]
.kol-1-2[.center.width-100[![](figures/lec10/balancing.png)]]
]
.grid[
.kol-1-2[.center[Coverage of common algorithms]]
.kol-1-2[.center[Balanced NPE (last column)]]
]

.footnote[Credits: [Hermans et al](https://arxiv.org/abs/2110.06581), 2022. [Delaunoy et al](https://arxiv.org/abs/2304.10978), 2023.]

---

class: middle

## Posterior predictive check

Calibration tests the inference. To test the model, we draw $\theta \sim q\_\phi(\theta \mid x\_\text{obs})$, simulate, and compare with the observation.

.center[
<video poster="figures/lec10/toy-ppc.png" muted loop autoplay playsinline class="anim">
<source src="figures/lec10/videos/toy-ppc.mp4" type="video/mp4">
</video>
]

---

class: middle

## When the model is wrong

.center.width-100[![](figures/lec10/toy-misspec-obs.png)]

A new observation of the same planet has an absorption band at 1.52 μm, which the simulator does not have.

---

class: middle

.center.width-100[![](figures/lec10/toy-misspec.png)]

.center[NPE and MCMC agree, confidently, away from $\theta^\star$. <br>The residuals of the posterior predictive check point at the missing band.]

---

class: middle

## Beyond normalizing flows

A continuous flow replaces the chain of invertible functions by a vector field, given by an unconstrained network. It is more flexible, and scales better to many parameters.

.grid[
.kol-1-2[.center.width-100[![](figures/lec10/gebhard-dnf.png)]]
.kol-1-2[.center.width-100[![](figures/lec10/gebhard-cnf.png)]]
]
.grid[
.kol-1-2[.center[Discrete flow (NPE)]]
.kol-1-2[.center[Continuous flow (FMPE)]]
]

.footnote[Credits: [Gebhard et al](https://arxiv.org/abs/2410.21477), 2025.]

---

class: middle

## Flow matching posterior estimation

.center[
<video poster="figures/lec10/fm-flow.png" muted loop autoplay playsinline class="anim" style="width: 80%;">
<source src="figures/lec10/videos/fm-flow.mp4" type="video/mp4">
</video>
]

<br>

.center[

Noise $\theta\_0 \sim \mathcal{N}(0, I)$ flows along a vector field $v\_\phi(\theta\_t, t; x)$, from $t = 0$ to $t = 1$, <br>where it follows the posterior $q\_\phi(\theta \mid x)$.

]

---

class: middle

As for discrete flows, the density is exact,
$$\log q\_\phi(\theta \mid x) = \log \mathcal{N}(\theta\_0 \mid 0, I) - \int\_0^1 \nabla \cdot v\_\phi(\theta\_t, t; x) \, dt,$$
where $\theta\_0$ is the noise that $\theta$ flows back to at $t = 0$. The divergence $\nabla \cdot v\_\phi$, the trace of the Jacobian of $v\_\phi$, plays the role of the log-determinants.

The vector field is trained by regression along straight paths $\theta\_t = (1 - t) \theta\_0 + t \theta$,
$$\min\_\phi \mathbb{E}\_{t \sim \mathcal{U}(0, 1), \, \theta\_0 \sim \mathcal{N}(0, I), \, (\theta, x) \sim p(\theta, x)}\left[\left\Vert v\_\phi(\theta\_t, t; x) - (\theta - \theta\_0) \right\Vert^2\right],$$
which requires no integration of the flow.

.footnote[Credits: [Dax et al](https://arxiv.org/abs/2305.17161), 2023.]

---

class: middle

# Applications

---

class: middle

.avatars[![](figures/lec10/faces/malavika.jpg)![](figures/lec10/faces/frozet.jpg)![](figures/lec10/faces/absil.jpg)![](figures/lec10/faces/molliere.jpg)![](figures/lec10/faces/nasedkin.jpg)![](figures/lec10/faces/gilles.jpg)]

<br>

.center.width-85[![](figures/lec10/vasist23-header.png)]

.grid[
.kol-3-5[.center.width-90[![](figures/lec10/vasist23-corner.png)]]
.kol-2-5[
.center.width-65[![](figures/lec10/vasist23-ppc.png)]
.center.width-65[![](figures/lec10/vasist23-coverage.png)]
]
]

.footnote[Credits: [Vasist et al](https://arxiv.org/abs/2301.06575), 2023. Simulated benchmark spectrum.]

---

class: middle

.avatars[![](figures/lec10/faces/malavika.jpg)![](figures/lec10/faces/molliere.jpg)![](figures/lec10/faces/absil.jpg)![](figures/lec10/faces/gilles.jpg)![](figures/lec10/faces/more.png)]

.center.width-90[![](figures/lec10/wise-header.png)]

.grid[
.kol-3-5[<br>.center.width-100[![](figures/lec10/wise-spectra.png)]]
.kol-2-5[.center.width-100[![](figures/lec10/wise-posterior.png)]]
]

.footnote[Credits: [Vasist et al](https://arxiv.org/abs/2507.12264), 2025. Observations from JWST, Hubble and Gemini.]

---

class: middle

.avatars[![](figures/lec10/faces/gebhard.jpg)![](figures/lec10/faces/wildberger.jpg)![](figures/lec10/faces/maxdax.jpg)![](figures/lec10/faces/kofler.jpg)![](figures/lec10/faces/more.png)]

<br>

.center.width-85[![](figures/lec10/gebhard-header.png)]

.grid[
.kol-1-2[.center.width-90[![](figures/lec10/gebhard-corner.png)]]
.kol-1-2[.center.width-90[![](figures/lec10/gebhard-efficiency.png)]]
]

.footnote[Credits: [Gebhard et al](https://arxiv.org/abs/2410.21477), 2025. Simulated benchmark of Vasist et al.]

---

class: middle

# Importance sampling and model comparison

---

class: middle

## Importance sampling

When the likelihood can be evaluated, the network becomes a .bold[proposal]. For any function $h$,
$$\mathbb{E}\_{p(\theta \mid x)}\left[h(\theta)\right] = \mathbb{E}\_{q\_\phi(\theta \mid x)}\left[\frac{p(\theta \mid x)}{q\_\phi(\theta \mid x)} h(\theta)\right],$$
so samples $\theta\_i \sim q\_\phi(\theta \mid x)$, weighted by $w\_i = p(x \mid \theta\_i) \, p(\theta\_i) / q\_\phi(\theta\_i \mid x)$ and normalized, follow the exact posterior.

.center[
<video poster="figures/lec10/toy-is.png" muted loop autoplay playsinline class="anim">
<source src="figures/lec10/videos/toy-is.mp4" type="video/mp4">
</video>
]

---

class: middle

.center.width-65[![](figures/lec10/toy-is-corner.png)]

.center[With importance sampling (blue), NPE matches MCMC (grey).]

---

class: middle

## Model comparison

We compare two simulators, with and without a cloud deck. Both fit the data by eye.

.center.width-100[![](figures/lec10/mc-ppc.png)]

---

class: middle

.center.width-45[![](figures/lec10/mc-bayes.png)]

We showed that the .bold[Bayes factor] $B = p(x \mid \text{cloudy}) / p(x \mid \text{clear})$ compares two models by their evidence. It has two simulation-based estimates.

<div class="evidence-rows">
<div><span>Importance sampling</span>$$p(x \mid M) = \mathbb{E}_{q_\phi(\theta \mid x)}\left[w\right] \approx \frac{1}{n} \sum_i \frac{p(x \mid \theta_i, M) \, p(\theta_i \mid M)}{q_\phi(\theta_i \mid x)}$$</div>
<div><span>Classifier</span>$$\log B \approx \log \frac{d(x)}{1 - d(x)}, \quad d(x) \approx p(\text{cloudy} \mid x)$$</div>
</div>

.footnote[Classifier: [Radev et al](https://arxiv.org/abs/2004.10629), 2020. Error bars: one standard deviation over 6 runs.]

---

class: black-slide, middle

.bg-video[<video autoplay muted loop playsinline poster="figures/lec10/exo-x-poster.jpg" src="figures/lec10/videos/exo-x.mp4" style="filter: brightness(0.55);"></video>]

.punch[
.punch-title[Summary]

Inference requires a simulator, not a likelihood, so the simulator can be as realistic as needed.

A neural posterior estimator is trained once. It then gives the posterior of any observation in a fraction of a second, which makes validation affordable.

Calibration tests the inference, posterior predictive checks test the model.

An overdispersed posterior is safer than an overconfident one.

With a likelihood, importance sampling corrects the network and gives the evidence, for model comparison.
]

---

class: middle

## Box's loop

.center.width-100[![](figures/lec10/box-loop.png)]

.center[The lectures of the course, placed on Box's loop.]

---

class: end-slide, center
count: false

The end.
