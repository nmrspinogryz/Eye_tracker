# Theory of the gaze tracker

This document defines every quantity the code computes. Section numbers match the modules
of the `gazetrack` package and the equation references in their docstrings.

| § | Module | Question it answers |
|---|---|---|
| 1 | `representation.py` | How is a camera frame turned into a vector? |
| 2 | `mapping.py` | How is that vector mapped to a screen position? |
| 3 | `filtering.py` | How is the estimate smoothed? |
| 4 | `events.py` | Which samples form fixations, saccades, blinks, away periods? |
| 5 | `reading.py` | Where will the next fixation land? |
| 6 | `focus.py` | Is focus drifting, and is it about to? |
| 7 | `recording.py` | What is stored for offline analysis? |
| 8 | `analysis/` | Do the assumptions of §1–§6 hold on real data? |
| 9 | `overlay.py` | What is drawn? |

**Notation.** The screen is $W\times H$ pixels with diagonal $L=\sqrt{W^2+H^2}$. Pixel thresholds
tuned on a 1080p screen are multiplied by the pixel scale $\kappa = L/\sqrt{1920^2+1080^2}$. Camera
frames arrive at times $t$ (about 30 per second). $\lVert\cdot\rVert$ is the Euclidean norm;
$[z]_+=\max(0,z)$. All constants are in `gazetrack/config.py`.

---

## 1. Representation: eye images as vectors

### 1.1 Alignment

FaceMesh gives the two corners $\mathbf a,\mathbf b$ of each eye in frame pixels. Let

$$
\mathbf c=\tfrac12(\mathbf a+\mathbf b),\qquad w=\lVert\mathbf b-\mathbf a\rVert,\qquad
\theta=\operatorname{atan2}(b_y-a_y,\;b_x-a_x).
$$

The similarity transform

$$
T_e(\mathbf p)=k\,R(-\theta)\,(\mathbf p-\mathbf c)+\left(\tfrac{W'}2,\tfrac{H'}2\right),\qquad k=\frac{W'}{1.6\,w}
\tag{1.1}
$$

maps the eye to a $W'\times H'=64\times32$ image spanning 1.6 eye widths. Averaging $2\times2$ blocks
gives the patch $P_e\in\mathbb R^{H_p\times W_p}$, $W_p\times H_p=32\times16$.

> **Proposition 1.0 (geometric invariance).** Head roll, distance to the camera and position in
> the frame act on the eye region as a similarity transform $S$. Then $T_e\circ S^{-1}$ is the same
> map, because the corners move with $S$. The patch is therefore invariant to these, up to
> interpolation error and landmark noise. Yaw and pitch of the head are *not* similarities and are
> not removed.

### 1.2 Weight map

$$
m(u,v)=\exp\!\Big(-\tfrac12\Big[\big(\tfrac{u}{0.22\,W_p}\big)^2+\big(\tfrac{v}{0.30\,H_p}\big)^2\Big]\Big)
\tag{1.2}
$$

Here $(u,v)$ is measured from the patch centre, the midpoint of the eye corners. The map is fixed to
the eye opening, **not** to the iris. A weight that moved with the iris would make the weighted image
nearly the same for every gaze direction and remove the signal.

### 1.3 Normalisation

$$
\mu=\frac{\sum m\,P}{\sum m},\qquad
\sigma^2=\frac{\sum m\,(P-\mu)^2}{\sum m},\qquad
\mathbf x_e=\sqrt m\odot\frac{P_e-\mu}{\sigma},\qquad
\mathbf x=\begin{bmatrix}\mathbf x_{\text{left}}\\ \mathbf x_{\text{right}}\end{bmatrix}\in\mathbb R^{D},\ D=1024.
\tag{1.3}
$$

> **Proposition 1.1 (constant norm).** $\lVert\mathbf x_e\rVert^2=\sum m=:E_e$ for every patch, so
> $\lVert\mathbf x\rVert^2=2E_e=:E$. Consequently, for any two frames,
> $$\lVert\mathbf a-\mathbf b\rVert^2 = 2E\,\big(1-\cos(\mathbf a,\mathbf b)\big),\qquad \langle\mathbf a,\mathbf b\rangle=E\cos(\mathbf a,\mathbf b),$$
> so Euclidean distance, cosine similarity and dot product order pairs identically.
>
> *Proof.* $\lVert\mathbf x_e\rVert^2=\sum m\,(P-\mu)^2/\sigma^2=\sigma^2\sum m/\sigma^2$.
> Then expand $\lVert\mathbf a-\mathbf b\rVert^2=\lVert\mathbf a\rVert^2+\lVert\mathbf b\rVert^2-2\langle\mathbf a,\mathbf b\rangle$. ∎

> **Proposition 1.2 (photometric invariance).** $P\mapsto\alpha P+\beta$ with $\alpha>0$ leaves
> $\mathbf x_e$ unchanged: $\mu\mapsto\alpha\mu+\beta$ and $\sigma\mapsto\alpha\sigma$.

The squared distance is the weighted pixel distance
$\lVert\mathbf x_1-\mathbf x_2\rVert^2=\sum_{u,v} m(u,v)\,\big(\tilde P_1-\tilde P_2\big)^2$, where $\tilde P=(P-\mu)/\sigma$.

### 1.4 The metric is local (hypothesis H1)

Write $\mathbf x_t=\varphi(\mathbf g_t)+\boldsymbol\varepsilon_t$, where $\mathbf g$ is the gaze point and
$\boldsymbol\varepsilon$ is sensor noise. Model the iris as a blob of width $s$ that moves linearly with
gaze. For a Gaussian profile the overlap of two shifted copies decays as $e^{-\delta^2/4s^2}$, which
gives

$$
\mathbb E\,\lVert\mathbf x_i-\mathbf x_j\rVert^2\approx c_0 + A\Big(1-e^{-\delta_{ij}^2/4\ell^2}\Big),\qquad \delta_{ij}=\lVert\mathbf g_i-\mathbf g_j\rVert.
\tag{1.4}
$$

- $c_0=2\operatorname{tr}\operatorname{Cov}(\boldsymbol\varepsilon)$ is the noise floor.
- $\ell$ is the gaze scale, in screen pixels, over which distance still grows.

For $\delta\ll\ell$ the distance is $\propto\delta^2$, so it is meaningful. For $\delta\gtrsim2\ell$ it
saturates: all large shifts look equally far. Frames therefore lie on a curved, low-dimensional
manifold (about 2 gaze dimensions plus eyelid, head pose and lighting), and straight-line distance
follows it only locally. This is why §2 uses a local (RBF) kernel. Tested in §8.1.

### 1.5 Temporal continuity (hypothesis H2)

$\mathbb E\lVert\mathbf x_{t+1}-\mathbf x_t\rVert^2\ll\mathbb E\lVert\mathbf x_t-\mathbf x_{t'}\rVert^2$
for random $t,t'$. Gaze is held for hundreds of milliseconds and the camera samples every 33 ms.
Tested in §8.1.

### 1.6 Slow features (hypothesis H3)

If gaze is the slowest structured cause of image change, the solutions of Slow Feature Analysis
(§8.2) recover gaze coordinates without any labels, up to an invertible map. Lighting and posture
drift are also slow, so H3 can fail. §8.2 measures it.

### 1.7 Eye openness

$$
o_t=\frac12\sum_{e}\frac{\lVert\text{upper lid}_e-\text{lower lid}_e\rVert}{w_e}.
\tag{1.7}
$$

If $o_t<0.14$ for either eye, $\mathbf x_t$ is undefined: the eye is closed.

---

## 2. Mapping: kernel ridge regression from $\mathbf x$ to the screen

### 2.1 Training pairs from clicks

At a left click at time $\tau_i$ and cursor position $\mathbf s_i$:

$$
\mathbf x_i=\operatorname{median}\{\mathbf x_t:\ \tau_i-0.35\,\mathrm s\le t\le\tau_i\}\ \ \text{(per coordinate, at least 2 frames)},\qquad
w_i=2^{-a_i/40},
\tag{2.1}
$$

where $a_i$ is the click's age in clicks (0 = newest). At most 200 clicks are kept. Fitting starts at
12 clicks covering at least 40% of $W$ and 30% of $H$.

### 2.2 Model

$$
\hat{\mathbf s}(\mathbf x)=\mathbf b+\sum_{i=1}^n\boldsymbol\alpha_i\,K(\mathbf x,\mathbf x_i),\qquad
K(\mathbf x,\mathbf y)=\exp\!\Big(-\frac{\lVert\mathbf x-\mathbf y\rVert^2}{2h^2}\Big)=\langle\psi(\mathbf x),\psi(\mathbf y)\rangle_{\mathcal H}.
\tag{2.2}
$$

$\psi$ is the (infinite-dimensional) feature map of the RBF kernel. This is the embedding that is
"learned on the fly": it is never computed explicitly. Only kernel values are.

### 2.3 Weighted ridge objective

With $\mathbf b=\sum_i w_i\mathbf s_i/\sum_i w_i$ (centring), each output coordinate solves

$$
\min_{f\in\mathcal H}\ \sum_i w_i\,\big(s_i-b-f(\mathbf x_i)\big)^2+\lambda\,w_{\max}\lVert f\rVert_{\mathcal H}^2 .
$$

By the representer theorem $f=\sum_i\alpha_iK(\cdot,\mathbf x_i)$. Setting the gradient to zero gives
$W(\mathbf s-b-K\boldsymbol\alpha)=\lambda w_{\max}\boldsymbol\alpha$, that is

$$
\boldsymbol\alpha=(K+\lambda D)^{-1}(S-\mathbf 1\mathbf b^\top),\qquad D=\operatorname{diag}(w_{\max}/w_i).
\tag{2.3}
$$

Older clicks get a larger diagonal penalty and may lie further from the fit.

### 2.4 Computation

Let $r_i=\sqrt{w_i/w_{\max}}$ and $R=\operatorname{diag}(r)$, so $D=R^{-2}$. Then

$$
A:=K+\lambda D=R^{-1}(RKR+\lambda I)R^{-1},\quad RKR=Q\Lambda Q^\top\ \Rightarrow\
A^{-1}=RQ(\Lambda+\lambda I)^{-1}Q^\top R,\quad (A^{-1})_{ii}=r_i^2\sum_k\frac{Q_{ik}^2}{\Lambda_k+\lambda}.
\tag{2.4}
$$

This costs one $O(n^3)$ eigendecomposition per bandwidth $h$, then $O(n^2)$ per $\lambda$.

### 2.5 Model selection by exact leave-one-out

> **Proposition 2.1.** For $A=K+\Delta$ with any positive diagonal $\Delta$ and fixed $\mathbf b$, the
> prediction for click $i$ from the fit without click $i$ satisfies
> $$\mathbf e_i:=\hat{\mathbf s}_{-i}(\mathbf x_i)-\mathbf s_i=-\frac{\boldsymbol\alpha_i}{(A^{-1})_{ii}}.\tag{2.5}$$
>
> This is the standard identity for ridge-type smoothers. `tests/test_mapping.py` checks it against
> brute-force refitting to $10^{-6}$.

$(h,\lambda)$ is chosen from $h\in\{0.5,0.75,1,1.5\}\times\operatorname{median}_{i\neq j}\lVert\mathbf x_i-\mathbf x_j\rVert$ and
$\lambda\in\{0.003,0.01,0.03,0.1\}$ by minimising $\operatorname{median}_i\lVert\mathbf e_i\rVert$. The median
keeps a few bad clicks from steering the choice.

### 2.6 Rejecting clicks made without looking

This is repeated up to 3 times. Compute each click's held-out error $e_i$: (2.5) for kept clicks, plain
prediction for dropped ones. Then keep

$$
\mathcal K=\{i:\ e_i\le\max(4\operatorname{median}_{\mathcal K}e,\ 150\kappa)\},
\tag{2.6}
$$

and stop when $\mathcal K$ is unchanged or fewer than 6 clicks remain. $(h,\lambda)$ is then
reselected on $\mathcal K$. The reported accuracy is
$\hat e=\max\!\big(35\kappa,\ 1.5\operatorname{median}_{i\in\mathcal K}\lVert\mathbf e_i\rVert\big)$, which is
honest because every click is judged by a fit that did not see it.

### 2.7 Novelty

$$
\min_i\lVert\mathbf x-\mathbf x_i\rVert^2>10\cdot\operatorname{median}_i\min_{j\neq i}\lVert\mathbf x_i-\mathbf x_j\rVert^2
\ \Rightarrow\ \hat{\mathbf s}(\mathbf x)\ \text{undefined}.
\tag{2.7}
$$

The frame resembles nothing seen while clicking (for example, looking away) and is treated as missing.

---

## 3. Filtering: One Euro filter

For each estimate $\mathbf s_t$ with step $\Delta t$ (Casiez, Roussel & Vogel, 2012):

$$
a(f)=\Big(1+\frac{1}{2\pi f\Delta t}\Big)^{-1},\qquad
\mathbf v_t=a(f_d)\frac{\mathbf s_t-\mathbf y_{t-1}}{\Delta t}+(1-a(f_d))\mathbf v_{t-1},
$$
$$
f_c=f_{\min}+\beta\lVert\mathbf v_t\rVert,\qquad
\mathbf y_t=a(f_c)\,\mathbf s_t+(1-a(f_c))\,\mathbf y_{t-1},
\tag{3.1}
$$

with $f_{\min}=0.6$ Hz, $\beta=0.004$ s/px and $f_d=1$ Hz. The filter restarts after gaps longer than
0.5 s. When gaze is still, $f_c\approx f_{\min}$ (strong smoothing). During a saccade $f_c$ exceeds 10 Hz
(little lag).

---

## 4. Events

### 4.1 Fixations

The fixation radius is

$$
\rho=\max(2.5\,\hat e,\ 0.035\,L),
\tag{4.1}
$$

or the radius frozen by the baseline (§6.2). The online algorithm, for each on-screen estimate
$\mathbf y_t$:

1. If $\lVert\mathbf y_t-\mathbf c\rVert\le\rho$, then $n\leftarrow n+1$ and $\mathbf c\leftarrow(1-\gamma_n)\mathbf c+\gamma_n\mathbf y_t$, with $\gamma_n=\max(1/n,0.1)$.
2. Otherwise, if the previous sample was also outside and $\lVert\mathbf y_t-\mathbf y_{\text{prev}}\rVert\le\rho$, close the fixation and start a new one at their mean. One outlying frame never ends a fixation.
3. Otherwise, remember $\mathbf y_t$ as pending.

Fixations shorter than 100 ms are discarded, and the saccade spans them.

**Resolution.** With $\hat e\approx40$–$90$ px, $\rho\approx100$–$230$ px. That is larger than a
word-to-word saccade (7–9 characters). A "fixation" here is therefore a cluster of word fixations, a
*gaze dwell*, and dwell durations are longer than true fixations.

### 4.2 Saccade classification

For $\mathbf v=\mathbf c_{k+1}-\mathbf c_k$:

$$
\text{kind}(\mathbf v)=
\begin{cases}
\text{return} & |v_y|<0.08H\ \wedge\ v_x<-0.15W\\
\text{large} & \text{otherwise, if } \lVert\mathbf v\rVert>0.25L\\
\text{forward / regression} & \text{otherwise, if } |v_y|<0.08H \ (\operatorname{sign} v_x)\\
\text{other} & \text{otherwise.}
\end{cases}
\tag{4.2}
$$

### 4.3 Blinks and away periods

- **Blink:** $o_t<0.14$ for 50–600 ms while the face stays visible.
- **Away:** the estimate is missing (no face, closed eyes, novel frame, or $\mathbf y_t\notin[-0.1W,1.1W]\times[-0.1H,1.1H]$) for longer than 0.6 s.

Shorter gaps are bridged. An away period ends the fixation and breaks the saccade chain.

---

## 5. Reading model: the next fixation

### 5.1 Transition statistics

Over the last 40 saccades, with a Dirichlet(1) prior over the five kinds:

$$
\pi_m=\frac{n_m+1}{N+5}.
\tag{5.1}
$$

The reading index is the share of along-line moves,
$R=\dfrac{n_{\text{forward}}+n_{\text{regression}}+n_{\text{return}}}{N}$.

### 5.2 Prediction

Define:

- $\boldsymbol\mu_f$: the median forward vector.
- $x_L$, $x_R$: the median landing and launch $x$ of return sweeps. Before any return sweep, the 10th and 90th percentiles of recent fixation $x$ are used.
- $\Delta y$: the median vertical step of a return sweep.

With at least 6 transitions:

$$
\hat{\mathbf c}_{k+1}=
\begin{cases}
\mathbf c_k & \pi_{\text{forward}}+\pi_{\text{return}}<\tfrac12\quad\text{(not reading: persistence)}\\
\mathbf c_k+\boldsymbol\mu_f & c_{k,x}+\mu_{f,x}\le x_R\\
(x_L,\ c_{k,y}+\Delta y) & \text{otherwise (return sweep).}
\end{cases}
\tag{5.2}
$$

### 5.3 Evaluation

The benchmark is persistence, $\hat{\mathbf c}_{k+1}=\mathbf c_k$:

$$
\text{skill}=1-\frac{\sum_k\lVert\hat{\mathbf c}_{k+1}-\mathbf c_{k+1}\rVert^2}{\sum_k\lVert\mathbf c_k-\mathbf c_{k+1}\rVert^2},
\tag{5.3}
$$

summed over the predictions made in reading mode. Persistence predictions add zero skill by
construction and are excluded.

### 5.4 Why not extrapolate frame by frame (Newton)

The order-$k$ backward-difference extrapolation is

$$
\hat{\mathbf s}_{t+1}=\sum_{j=0}^{k}\nabla^j\mathbf s_t=\sum_{i=0}^{k}(-1)^i\binom{k+1}{i+1}\mathbf s_{t-i}.
\tag{5.4}
$$

> **Proposition 5.1 (noise amplification).** If $\mathbf s_t=\mathbf g_t+\boldsymbol\varepsilon_t$ with
> white noise of variance $\sigma^2$ per coordinate and $\mathbf g$ a polynomial of degree $\le k$,
> then, per coordinate,
> $$\operatorname{Var}(\hat s_{t+1}-g_{t+1})=\Big[\tbinom{2k+2}{k+1}-1\Big]\sigma^2,\qquad
> \operatorname{Var}(\hat s_{t+1}-s_{t+1})=\tbinom{2k+2}{k+1}\sigma^2 .$$
> For $k=0,1,2,3$ the second factor is $2,6,20,70$.
>
> *Proof.* The coefficients are $\binom{k+1}{i}$, $i=1..k+1$, up to sign. By Vandermonde's identity
> $\sum_{i=0}^{k+1}\binom{k+1}{i}^2=\binom{2k+2}{k+1}$; subtract the $i=0$ term. The next sample adds one
> more $\sigma^2$. ∎

With webcam noise of tens of pixels, frame-level extrapolation of order $k\ge1$ is dominated by noise,
and saccades (20–80 ms, one or two frames) are over before they can be extrapolated. Prediction is
therefore made at the level of fixations (§5.2) and of the slowly varying risk (§6.4), where a
least-squares line is the noise-robust form of first-order Newton extrapolation.

The noise is estimated without labels from second differences. Each coordinate of $\nabla^2\mathbf s$ is
$\mathcal N(0,6\sigma^2)$, so $\lVert\nabla^2\mathbf s\rVert^2/6\sigma^2\sim\chi^2_2$, whose median is $2\ln2$:

$$
\hat\sigma^2=\frac{\operatorname{median}\lVert\nabla^2\mathbf s_t\rVert^2}{12\ln 2}.
\tag{5.5}
$$

The median ignores the few differences that contain saccades.

---

## 6. Focus: features, baseline, risk, prediction

### 6.1 Features

Over the last $T=\min(30\,\mathrm s,\ t-t_{\text{start}})\ge10$ s:

| $j$ | feature $f_j$ | sign $s_j$ | rationale |
|---|---|---|---|
| jumps | $60\,N_{\text{large}}/T$ (per min) | $+1$ | scanning around the screen |
| away | $\lvert\text{away}\cap\text{window}\rvert/T$ | $+1$ | looking off screen or closing eyes |
| fixation | $\log\operatorname{median}$ dwell duration (≥3 dwells) | $+1$ | mind-wandering lengthens fixations (Reichle et al., 2010) |
| blinks | $60\,N_{\text{blink}}/T$ (per min) | $+1$ | blink rate rises with mind-wandering (Smilek et al., 2010) |
| reading | $R$ over the window's saccades (≥3) | $-1$ | fewer line-following moves |

### 6.2 Personal baseline

While the user studies normally for 120 s, $\mathbf f$ is sampled each second. Then

$$
\mu_j=\operatorname{median}f_j,\qquad \sigma_j=\max\big(1.4826\operatorname{MAD}f_j,\ \sigma_j^{\min}\big),
\tag{6.2}
$$

with default priors used until then (`focus.py`: `DEFAULT_MEAN`, `DEFAULT_SCALE`, `MIN_SCALE`).

**The fixation radius is frozen with the baseline.** Every feature depends on how §4 segments the
signal, and the segmentation depends on $\rho$. Standardising against a baseline is only valid at the
same $\rho$, so $\rho_b/L$ is stored with the baseline and used while it is in force. Without this,
a model whose error estimate grows as clicks concentrate in one area widens $\rho$, lengthens dwells,
and raises the risk with no change in behaviour. The simulation showed exactly this; freezing $\rho$
halved the risk outside lapses.

### 6.3 Risk

$$
z_j=\frac{f_j-\mu_j}{\sigma_j},\qquad
r=\sqrt{\frac1{|\mathcal J|}\sum_{j\in\mathcal J}[s_jz_j]_+^2},
\tag{6.3}
$$

over the features $\mathcal J$ available now.

- $r=0$ exactly when every feature is at or better than baseline.
- With 5 independent standard-normal $z_j$, $\mathbb E[r^2]=\tfrac12$.
- One feature alone reaches $r=z/\sqrt5$, so the threshold $\theta=1.4$ is crossed by one feature at $3.1\sigma$, or two at $2.2\sigma$.

### 6.4 Trend and early cue

Fit by least squares over the last 20 s: $r(t)\approx a+b\,(t-t_{\text{now}})$, with
$\operatorname{SE}(b)=\sqrt{\hat\sigma_{\text{res}}^2/\sum(t-\bar t)^2}$. If $b>0$ and $a<\theta$, the
predicted time to cross is

$$
\hat\tau=\frac{\theta-a}{b}.
\tag{6.4}
$$

A gentle cue (a soft ring where you were last reading, no sound) is shown when
$\theta/2\le r<\theta$, $\hat\tau\le10$ s and $b/\operatorname{SE}(b)\ge2$, at most once a minute.

### 6.5 Reminder

The reminder fires when $r\ge\theta$ continuously for 15 s, at most every 120 s. After a reminder the
window restarts, so refocusing is credited at once. No cues or reminders are given while the
baseline is being learned.

---

## 7. Recording

A session folder (`%APPDATA%\GazeTracker\sessions\<date-time>`) contains:

- `frames.bin`: per frame $(t, o_t, \text{row}, \mathbf s_t, \mathbf y_t)$, as float64.
- `features.f16`: $\mathbf x_t$ for each frame that has one, as float16.
- `clicks.f16`: the click vectors $\mathbf x_i$.
- `events.jsonl`: clicks, model fits, events, focus states, cues, reminders, baselines and self-reports ("I drifted", Ctrl+Alt+M).

Recordings contain small, normalised eye images and never leave the computer.

## 8. Validation (offline, `analyse.bat`)

| § | Test | Output |
|---|---|---|
| 8.1 | Prop. 1.1; H2 (consecutive vs random $d^2$); H1: fit (1.4) to all pairs of genuine clicks (§2.6 filter), Spearman $\rho(\delta,d^2)$ | `geometry.png` |
| 8.2 | H3: SFA. Whiten with PCA ($p=40$): $\mathbf z=\Lambda^{-1/2}U^\top(\mathbf x-\bar{\mathbf x})$. Slow directions are the eigenvectors of $\operatorname{Cov}(\mathbf z_{t+1}-\mathbf z_t)$ with the smallest eigenvalues $\Delta_j$ (slowness). Compare the cross-validated $R^2$ of $\hat{\mathbf s}$ from the first $k$ slow features against the first $k$ PCs | `sfa.png` |
| 8.3 | Prop. 5.1: Newton error by order, over all frames and within fixations, against $\sqrt2\,\hat\sigma\sqrt{\binom{2k+2}{k+1}}$; replay of §4–§5 with skill (5.3) | `newton.png`, `events.png` |
| 8.4 | Does $r$ anticipate self-reports? Event-triggered average of $r$ over $[-60,+10]$ s, and AUC of $r_t$ for "a report follows within 30 s" (Mann–Whitney) | `focus.png` |

**Synthetic check** (`gazetrack/simulation.py`: cartoon eyes, a simulated reader with two lapses;
these are *not* results on people):

| Check | Result |
|---|---|
| Prop. 1.1 | $\lVert\mathbf x\rVert^2$ exact |
| Geometry | Spearman 0.88; fit $R^2=0.82$, $\ell\approx650$ px |
| Newton within fixations | 28/47/86/160 px vs theory 26/46/84/157 px for $k=0..3$ |
| Reading skill | +70% |
| Lapse anticipation | AUC 0.96; reminders only inside lapses |

On real data each hypothesis can fail; the report says which.

## 9. Display

- **Heatmap:** samples with weight $e^{-\text{age}/2.2\,\mathrm s}$ are binned into 8 px cells and Gaussian-blurred with $\sigma=r_h/16$, where $r_h=\operatorname{clip}(2.2\hat e,55\kappa,160\kappa)$. Then $\text{level}=\operatorname{clip}(D/(15/2\pi\sigma^2),0,1)^{0.7}$ and opacity $=0.25\cdot\text{level}$.
- **Arrows:** a Nadaraya–Watson average of recent steps on a $12\times7$ grid, $\mathbf v(\mathbf g)=\sum K_i\Delta_i/\sum K_i$ with $K_i=e^{-\lVert\mathbf g-\mathbf m_i\rVert^2/2h^2}e^{-\text{age}_i/2.5\,\mathrm s}$. Arrows appear only where $\sum K_i$ is at least 15% of its maximum.

## 10. What this does not claim

- The risk score measures gaze *patterns*, not attention. Its feature signs come from reading research and are hypotheses until §8.4 supports them on your own data.
- Webcam accuracy (§2) limits everything downstream. Word-level reading behaviour is below resolution (§4.1).
- The display is never moved to "compensate" for eye movements. Images stabilised on the retina fade, and a loop with about 100 ms latency oscillates for corrections faster than about 2 Hz (stability of $\dot e=-g\,e(t-\tau)$ requires $g\tau<\pi/2$).

### References

- Casiez, Roussel & Vogel (2012). 1€ filter. *CHI*.
- Reichle, Reineberg & Schooler (2010). Eye movements during mindless reading. *Psychological Science*.
- Smilek, Carriere & Cheyne (2010). Out of mind, out of sight: eye blinking as indicator and embodiment of mind wandering. *Psychological Science*.
- Wiskott & Sejnowski (2002). Slow feature analysis. *Neural Computation*.
- Rayner (1998). Eye movements in reading and information processing. *Psychological Bulletin*.
