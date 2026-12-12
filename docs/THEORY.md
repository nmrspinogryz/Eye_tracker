# Theory of the gaze tracker

This document defines every quantity the code computes. Section numbers match the modules
of the `gazetrack` package and the equation references in their docstrings.

| § | Module | Question it answers |
|---|---|---|
| 1 | `core/representation.py` | How is a camera frame turned into a vector? |
| 2 | `core/mapping.py`, `ui/calibration.py` | How is that vector mapped to a screen position? |
| 3 | `core/filtering.py` | How is the estimate smoothed? |
| 4 | `core/events.py` | Which samples form fixations, saccades, blinks, away periods? |
| 5 | `core/focus.py` | Is focus drifting? |
| 6 | `ui/overlay.py` | What is drawn? |

**Notation.** The screen is $W\times H$ pixels with diagonal $L=\sqrt{W^2+H^2}$. Pixel thresholds
tuned on a 1080p screen are multiplied by the pixel scale $\kappa = L/\sqrt{1920^2+1080^2}$. Camera
frames arrive at times $t$ (about 30 per second). $\lVert\cdot\rVert$ is the Euclidean norm;
$[z]_+=\max(0,z)$. All constants are in `gazetrack/config.py`.

---

## 1. Representation: eye images as vectors

### 1.1 Alignment

FaceMesh gives the two corners $\mathbf a,\mathbf b$ of each eye in frame pixels, ordered so that
$a_x\le b_x$ (the patch is then upright). Let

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

**Smoothing the corners.** Landmark noise in $\mathbf a,\mathbf b$ shifts the whole patch, which changes
every component of $\mathbf x$ at once. The corners move with the head, whereas gaze moves the iris
*inside* the patch, so the corners (and only they) are passed through the One Euro filter (3.1) before
(1.1). The filter runs on the stacked vector of all eight corner coordinates, so $\lVert\mathbf v\rVert$ in
(3.1) is the combined speed of the four corners, in camera pixels per second; $f_{\min}=0.4$ Hz,
$\beta=0.06$ s/px, $f_d=1$ Hz, restarting after gaps over 0.3 s. To the extent that the corner landmarks
do not follow the iris, gaze is not delayed by this. Head movement is followed with a small lag, which
is why the filter is kept gentle. On one recording with the head moving it halved corner wobble
(1.6 → 0.9 px per frame) but reduced the frame-to-frame change of $\mathbf x$ by only about 5%, so
landmark wobble is a minor share of the noise in $\mathbf x$. Stronger smoothing made $\mathbf x$ less
stable by misaligning the patch during head movement.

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

> **Proposition 1.1 (constant norm, zero mean).** $\langle\mathbf x_e,\sqrt m\rangle=0$ and
> $\lVert\mathbf x_e\rVert^2=\sum m=:E_e$ for every patch (exactly, up to the $10^{-6}$ the code adds to
> $\sigma$ to avoid division by zero), so
> $\lVert\mathbf x\rVert^2=2E_e=:E$. Consequently, for any two frames,
> $$\lVert\mathbf a-\mathbf b\rVert^2 = 2E\,\big(1-\cos(\mathbf a,\mathbf b)\big),\qquad \langle\mathbf a,\mathbf b\rangle=E\cos(\mathbf a,\mathbf b),$$
> so Euclidean distance, cosine similarity and dot product order pairs identically.
>
> *Proof.* $\langle\mathbf x_e,\sqrt m\rangle=\sum m\,(P-\mu)/\sigma=0$ by the definition of $\mu$, and
> $\lVert\mathbf x_e\rVert^2=\sum m\,(P-\mu)^2/\sigma^2=\sigma^2\sum m/\sigma^2$.
> Then expand $\lVert\mathbf a-\mathbf b\rVert^2=\lVert\mathbf a\rVert^2+\lVert\mathbf b\rVert^2-2\langle\mathbf a,\mathbf b\rangle$. ∎

> **Proposition 1.2 (photometric invariance).** $P\mapsto\alpha P+\beta$ with $\alpha>0$ leaves
> $\mathbf x_e$ unchanged: $\mu\mapsto\alpha\mu+\beta$ and $\sigma\mapsto\alpha\sigma$.

> **Proposition 1.3 (combining frames).** Every valid eye vector lies on
> $\mathcal S_e=\{\mathbf y:\langle\mathbf y,\sqrt m\rangle=0,\ \lVert\mathbf y\rVert^2=E_e\}$, a sphere of radius
> $\sqrt{E_e}$ in a hyperplane. A coordinate-wise median of several frames is robust to a stray frame but
> lies off $\mathcal S_e$ (shorter, and not exactly zero-mean). Its nearest point on $\mathcal S_e$ is
> $$\operatorname{cons}(\mathbf y)=\sqrt{E_e}\,\frac{\mathbf y-\langle\mathbf y,\mathbf u\rangle\mathbf u}{\lVert\mathbf y-\langle\mathbf y,\mathbf u\rangle\mathbf u\rVert},\qquad \mathbf u=\frac{\sqrt m}{\sqrt{E_e}},\tag{1.5}$$
> applied to each eye half of the median. Training vectors (§2.1) are formed this way, so they lie on
> the same set as live frames.
>
> *Proof.* For $\mathbf z\in\mathcal S_e$, $\lVert\mathbf z-\mathbf y\rVert^2=\lVert\mathbf z-\mathbf y_\perp\rVert^2+\langle\mathbf y,\mathbf u\rangle^2$, where $\mathbf y_\perp$
> is the projection onto the hyperplane, because $\mathbf z\perp\mathbf u$. On a sphere about the origin of that
> hyperplane, the point nearest to $\mathbf y_\perp\neq\mathbf 0$ is $\sqrt{E_e}\,\mathbf y_\perp/\lVert\mathbf y_\perp\rVert$. ∎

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
follows it only locally. This is why §2 uses a local (RBF) kernel.

### 1.5 Temporal continuity (hypothesis H2)

$\mathbb E\lVert\mathbf x_{t+1}-\mathbf x_t\rVert^2\ll\mathbb E\lVert\mathbf x_t-\mathbf x_{t'}\rVert^2$
for random $t,t'$. Gaze is held for hundreds of milliseconds and the camera samples every 33 ms.

### 1.6 Eye openness

$$
o_t=\frac12\sum_{e}\frac{\lVert\text{upper lid}_e-\text{lower lid}_e\rVert}{w_e}.
\tag{1.6}
$$

If $o_t<0.14$ for either eye, $\mathbf x_t$ is undefined: the eye is closed. If either eye is narrower
than 8 camera pixels (too far away), the frame is treated as having no face.

---

## 2. Mapping: kernel ridge regression from $\mathbf x$ to the screen

### 2.1 Training pairs from clicks

At a left click at time $\tau_i$ and cursor position $\mathbf s_i$:

$$
\mathbf x_i=\operatorname{cons}\big(\operatorname{median}\{\mathbf x_t:\ \tau_i-0.35\,\mathrm s\le t\le\tau_i\}\big)\ \ \text{(per coordinate, at least 2 frames)},\qquad
w_i=2^{-a_i/40},
\tag{2.1}
$$

with cons from (1.5). The age $a_i$ counts *training events* since pair $i$ arrived (0 = newest). A click
is one event; a whole quick calibration (§2.1b) is one event, so its pairs share one age and one weight.
(Counting each calibration pair as its own event would weight the last row of targets about 9× more than
the first, for no reason but the order they were shown in.)

At most 200 pairs are kept. Over that, a pair of the oldest event is dropped: the one in the most
crowded part of the screen, maximising $c_i=\sum_{j\ne i}e^{-\lVert\mathbf s_i-\mathbf s_j\rVert^2/2\sigma^2}$ with
$\sigma=0.08L$. This keeps calibration points where clicks are sparse (typically the screen edges) and
drops them where clicks already cover the screen. Fitting starts at 12 pairs covering at least 40% of
$W$ and 30% of $H$.

### 2.1b Training pairs from quick calibration

Quick calibration is optional: at start-up the user is asked once, and it can be run at any time.
A target steps through the points $\mathbf q_m$ of a $14\times9$ grid covering the screen minus 4–5% margins
($M=126$ targets), in snake order: left to right along the first row, right to left along the next,
and so on. Every step is one cell to a place the user can predict, so the eyes move almost without the
~200 ms reaction delay of an unexpected target, and short steps land precisely. A faint ring marks the
next target, which matters at row ends. Each target fades in over 80 ms and then holds still; nothing
moves while it is sampled.

The grid is denser in the centre, where most reading happens. Along each axis, with $t_k$ evenly spaced
in $[-1,1]$,

$$
g(t)=(1-a)\,t+a\,t^3,\qquad x_k=x_{\min}+\tfrac12\big(g(t_k)+1\big)(x_{\max}-x_{\min}),\qquad a=0.3,
\tag{2.1c}
$$

and likewise for $y$. Since $g'(t)=(1-a)+3at^2>0$, the points stay in order, and the local spacing is
proportional to $g'$: $1-a=0.7$ at the centre and $1+2a=1.6$ at the edges, about $2\times$ denser in the
centre for the 14 columns used ($96$ against $199$ px on a 1920 px screen). The edge rows and columns
stay at the margins, so the whole screen is still covered. In simulation this lowered the centre error
by about 8% with no change at the edges.

Target $m$ appears at $t_m$ and is held for a settle time $\tau_m$ ($0.15$ s; $0.50$ s for the first target
of a row) plus a sampling window of $0.25$ s. Frames are time-stamped when read, about $\ell=0.08$ s
after capture, so the window is shifted by $\ell$:

$$
\mathbf x_m=\operatorname{cons}\big(\operatorname{median}\{\mathbf x_t:\ t_m+\tau_m+\ell\le t\le t_m+\tau_m+0.25\,\mathrm s+\ell\}\big),\qquad \text{pair }(\mathbf x_m,\mathbf q_m)\ \text{if at least 3 frames}.
\tag{2.1b}
$$

At 30 frames/s this is about 7 frames per target, and the whole sequence takes about 55 s. Reversing
direction on every row means any lag of the eyes behind the target pulls left on half the rows and
right on the other half. Neighbouring rows have opposite biases, and the kernel of §2.2 averages over
several rows, so the bias largely cancels locally rather than shifting the whole map.

These pairs join the click pairs of (2.1) as one training event and are otherwise treated like clicks.
A missed target is rejected by (2.6) like a click made without looking. As clicks accumulate, the
recency weights $w_i$ let them gradually take over from the calibration.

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
> Here "the fit without click $i$" keeps $\mathbf b$ and the other diagonal entries $\Delta_{jj}$ unchanged.
> This is the standard leave-one-out identity for Gaussian-process and kernel ridge predictors
> (Rasmussen & Williams, 2006, eq. 5.12). It was checked against brute-force refitting, with recency
> weights, to $10^{-12}$.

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
$\hat e=\max\!\big(35\kappa,\ 1.5\operatorname{median}_{i\in\mathcal K}\lVert\mathbf e_i\rVert\big)$. Each click is
judged by a fit that did not see it, so $\mathbf e_i$ is a genuine held-out error. The median is still
somewhat optimistic: $(h,\lambda)$ was chosen to minimise it among 16 candidates, and the worst clicks
were removed by (2.6). The factor 1.5 is a deliberate margin for this, not a derived correction.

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
0.5 s. When gaze is still, $f_c\approx f_{\min}$ (strong smoothing). After a jump of $J$ pixels between
two frames, $\lVert\mathbf v\rVert\approx a(f_d)\,J/\Delta t$, so at 30 frames/s $f_c\approx0.6+0.021\,J$ Hz:
about 5 Hz for $J=200$, 10 Hz for $J=450$ and 17 Hz for $J=800$. Large jumps are followed within a few
frames; small ones are smoothed more.

---

## 4. Events

### 4.1 Fixations

The fixation radius is

$$
\rho=\max(2.5\,\hat e,\ 0.035\,L),
\tag{4.1}
$$

or the radius frozen once the baseline exists (§5.2). The online algorithm, for each on-screen estimate
$\mathbf y_t$:

1. If $\lVert\mathbf y_t-\mathbf c\rVert\le\rho$, then $n\leftarrow n+1$ and $\mathbf c\leftarrow(1-\gamma_n)\mathbf c+\gamma_n\mathbf y_t$, with $\gamma_n=\max(1/n,0.1)$.
2. Otherwise, if the previous sample was also outside and $\lVert\mathbf y_t-\mathbf y_{\text{prev}}\rVert\le\rho$, close the fixation and start a new one at their mean. One outlying frame never ends a fixation.
3. Otherwise, remember $\mathbf y_t$ as pending.

Fixations shorter than 100 ms are discarded, and the saccade spans them.

**Resolution.** With $\hat e\approx40$–$90$ px, $\rho\approx100$–$225$ px. That is larger than a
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

## 5. Focus: features, baseline, risk

### 5.1 Features

Over the last $T=\min(30\,\mathrm s,\ t-t_{\text{start}})\ge10$ s:

| $j$ | feature $f_j$ | sign $s_j$ | rationale |
|---|---|---|---|
| jumps | $60\,N_{\text{large}}/T$ (per min) | $+1$ | scanning around the screen |
| away | $\lvert\text{away}\cap\text{window}\rvert/T$ | $+1$ | looking off screen or closing eyes |
| fixation | $\log\operatorname{median}$ dwell duration (≥3 dwells) | $+1$ | mind-wandering lengthens fixations (Reichle et al., 2010) |
| blinks | $60\,N_{\text{blink}}/T$ (per min) | $+1$ | blink rate rises with mind-wandering (Smilek et al., 2010) |
| reading | share of along-line saccades (forward, regression, return; ≥3) | $-1$ | fewer line-following moves |

### 5.2 Automatic baseline

$\mathbf f$ is sampled once a second. The baseline is the robust location and spread of the
samples from the last 10 minutes:

$$
\mu_j=\operatorname{median}f_j,\qquad \sigma_j=\max\big(1.4826\operatorname{MAD}f_j,\ \sigma_j^{\min}\big).
\tag{5.2}
$$

Each feature needs at least 10 values; otherwise its prior is kept. The median has a 50% breakdown
point, so the baseline describes your usual pattern as long as you drift for less than half of the
window. Until 2 minutes of samples exist, priors are used and no reminders are given. Consecutive
samples share most of their 30 s window, so they are strongly correlated; the median and MAD remain
valid descriptions of the samples, but 600 samples carry far less information than 600 independent
ones.

**The fixation radius is frozen when the baseline first exists.** Every feature depends on how §4
segments the signal, and the segmentation depends on $\rho$. Standardising against a baseline is
only valid at the same $\rho$. Without this, a model whose error estimate grows as clicks concentrate
in one area widens $\rho$, lengthens dwells, and raises the risk with no change in behaviour. (The
first 2 minutes of samples are computed with whatever $\rho$ held at the time; after that it is fixed.)

### 5.3 Risk

$$
z_j=\frac{f_j-\mu_j}{\sigma_j},\qquad
r=\sqrt{\frac1{|\mathcal J|}\sum_{j\in\mathcal J}[s_jz_j]_+^2},
\tag{5.3}
$$

over the features $\mathcal J$ available now.

- $r=0$ exactly when every feature is at or better than baseline.
- If the $z_j$ are independent standard normal, $\mathbb E[r^2]=\tfrac12$, since $\mathbb E[z]_+^2=\tfrac12$.
- With all five features available, one feature alone gives $r=z/\sqrt5$, so the threshold $\theta=1.4$ is crossed by one feature at $z=3.1$, or by two equal ones at $z=2.2$. With fewer features available (dwell and reading need at least 3 events) the same $z$ gives a larger $r$.

### 5.4 Reminder

The reminder fires when $r\ge\theta$ continuously for 15 s, at most every 120 s. After a reminder the
30 s window restarts, so refocusing is credited at once.

## 6. Display

The marker is chosen in the control panel: **soft area** (default), **heatmap** or **none**; arrows
can be switched on or off separately. Both markers start from the same gaze density. The smoothed
estimates $\mathbf y_i$ of the last 5 s are binned into 8 px cells with weight $e^{-\text{age}_i/\tau}$ and
Gaussian-blurred with $\sigma=\max(1,r_h/16)$ cells ($=r_h/2$ px), where $r_h=\operatorname{clip}(2.2\hat e,55\kappa,160\kappa)$:

$$
D(\mathbf c)=\sum_i e^{-\text{age}_i/\tau}\,G_\sigma(\mathbf c-\mathbf y_i).
\tag{6.1}
$$

The blur grows with the error estimate $\hat e$, so a less accurate tracker draws a wider marker.

- **Soft area** ($\tau=0.3$ s): one contour of $D$, drawn in a single pale colour with no outline. With $u=D/\max D$ and $s(u)$ the smoothstep from $u=0.35$ to $0.65$, the opacity is
  $$\alpha=\alpha_{\max}\cdot s(u)\cdot\min\!\Big(1,\ \frac{2\pi\sigma^2\max D}{8}\Big),\tag{6.2}$$
  where the peak opacity $\alpha_{\max}$ is set with the control panel's Opacity slider (default 0.22, range 0.05–0.60).
  The first factor gives the shape: transparent where the density is below about a third of its peak, full colour above two thirds, and a soft edge between. The second makes the whole area fade in as gaze accumulates (about 8 frames, 0.3 s, of weight at one spot gives full colour) and fade out once gaze is lost and the weights decay. Because $D$ averages the last fraction of a second, the area is far steadier than a marker at the latest estimate: in simulation, while holding still, its centre moved about 1.7 px per frame against 9 px for a marker at $\mathbf y_t$, and after a jump it moves over within about 0.3 s, fading at the old spot while it grows at the new one. A longer $\tau$ is steadier but slower to follow a jump (0.6 s: 1.0 px per frame, 0.55 s).
- **Heatmap** ($\tau=2.2$ s): $\text{level}=\operatorname{clip}(D/(15/2\pi\sigma^2),0,1)^{0.7}$, coloured teal → sage → sand by level, with opacity $=\alpha_{\max}\cdot\text{level}$ ($\alpha_{\max}$ from the slider, default 0.25): about 0.5 s of gaze at one spot reaches full colour.
- **Control panel:** the camera preview with the sampled eye regions, corners, lids and irises drawn on, and the two eye patches $\mathbf x_e$ as images (what §2 compares).
- **Arrows:** a Nadaraya–Watson average of the frame-to-frame steps $\Delta_i$ (midpoints $\mathbf m_i$) of the last 5 s on a $12\times7$ grid, $\mathbf v(\mathbf g)=\sum K_i\Delta_i/\sum K_i$ with $K_i=e^{-\lVert\mathbf g-\mathbf m_i\rVert^2/2h^2}e^{-\text{age}_i/2.5\,\mathrm s}$ and $h=\max(90\kappa,\ 0.11\min(W,H))$. Visibility rises linearly from 0 where $\sum K_i$ is 15% of its maximum to full at 50%; steps averaging under 2.5 px are not drawn, and arrows are capped at $30\kappa$ px.

## 7. What this does not claim

- The risk score measures gaze *patterns*, not attention. Its feature signs come from reading research and are hypotheses, not facts about any one person.
- Webcam accuracy (§2) limits everything downstream. Word-level reading behaviour is below resolution (§4.1).
- The display is never moved to "compensate" for eye movements. Images stabilised on the retina fade, and a loop with about 100 ms latency oscillates for corrections faster than about 2 Hz (stability of $\dot e=-g\,e(t-\tau)$ requires $g\tau<\pi/2$).

### References

- Casiez, Roussel & Vogel (2012). 1€ filter. *CHI*.
- Rasmussen & Williams (2006). *Gaussian Processes for Machine Learning*. MIT Press.
- Reichle, Reineberg & Schooler (2010). Eye movements during mindless reading. *Psychological Science*.
- Smilek, Carriere & Cheyne (2010). Out of mind, out of sight: eye blinking as indicator and embodiment of mind wandering. *Psychological Science*.
