# Manoify — A Unified MANO Fitting and Hand Annotation Framework

*Manoify project · 30 December 2026 · Technical report · Research snapshot 0.9.0.dev1 · [Project source](../../README.md)*

[Typeset PDF](Manoify.pdf) · [Interactive figures](../visualizations/README.md) · [References](references.bib)

## Abstract

Manoify converts keypoints, surfaces and hand parameters into editable MANO annotations. We measure how well each fit preserves its input and matches a reference. On 3,960 FreiHAND images, fitting vertices preserved the source mesh better than fitting 21 derived joints in every case. Yet the joint fit was closer to the reference on 39.6% of images after similarity alignment. On 200 DexYCB sequences, fusing synchronized views reduced wrist-aligned joint error from 10.814 to 6.877 mm. Sharing shape and adding weak temporal regularization brought it to 6.712 mm.

## 1   Introduction

An annotator may receive image landmarks, a mesh without joint rotations, or a pose in a predictor’s own coordinate frame. Bringing them into one editor can change wrist orientation or fingertip position even when a benchmark score barely moves.

Manoify uses a common MANO record for every observation type. We call its local pose **MANO45** because it stores 15 three-component axis-angle offsets from the mean hand pose. Each record also stores shape, global rotation, translation, hand side and coordinate frame. Compatible parameters pass directly to the editor.

![Five observation types, fitting across cameras and frames, and direct MANO replay](framework.png)

*Figure 1. Examples show FreiHAND landmarks and meshes, A2J+ joints on HO3D, a HOT3D surface, a DexYCB rig and a grasp sequence. The grid encodes local pose. Available observations determine the fitting mode.*

We evaluate three sources of change separately. First we measure adapter drift against frozen predictions. We then hold the upstream surface fixed to compare fitting routes. Finally, we measure how much synchronized views help and what sequence fitting adds after fusion.

<!-- page -->

## 2   Related work

MANO [1] represents hand shape and pose. SMPLify [2] fits a body to image landmarks with priors, while Zhou et al. [3] learn a mapping from hand joints to rotations. We study how much geometry survives transfer from an existing predictor into an editable MANO record.

HaMeR [4] and WiLoR [5] provide rotations and shape, MobRecon [6] and Mesh Graphormer [7] provide registered meshes, and A2J-Transformer+ (A2J+) [8] predicts joints. We compare each prediction with its own conversion.

## 3   Method

### 3.1   A common record and route-specific objectives

Let $q$ be the active pose coordinates, $B$ the identity or a PCA synthesis matrix, and $\mu$ the MANO pose mean. The local rotations use axis-angle vectors in radians. The decoder returns wrist-centered joints and vertices, with 21 landmarks in a specified convention and 778 vertices in MANO order. In column notation,

```math
\theta=\mu+Bq,\quad (J,V)=\mathcal{M}(\theta,\beta),\qquad X_i=R P_i+t,\quad P\in\{J,V\}.\qquad\text{(1)}
```

Here $\beta$ contains 10 shape coefficients, $R$ is a proper rotation and $t$ is the wrist translation in metres. Export stores $Bq$ in 45 coordinates. For native rotations $Q_j$, the exported offsets are $q_j=\mathrm{Log}(Q_j)-\mu_j$ in rotation-vector notation. Shape and global rotation pass through unchanged. The native image adapters set the wrist at the origin.

A custom joint regressor can place the wrist at a different point. Let $w_c$ and $w_m$ be the custom and native wrist on the same uncentered hand. Export applies $t_m=t_c+R(w_m-w_c)$ so switching the wrist convention preserves the transformed vertices.

At stage $s$ the route selects free variables $x_s$, observations $O_s$, fixed quantities $F_s$ and active terms $\mathcal{I}_s$. The solver minimizes the active terms using the following objective and robust penalty,

```math
E_s(x_s)=\sum_{k\in\mathcal{I}_s}\lambda_{sk}\,E_{sk}(x_s;O_s,F_s),\qquad \rho_d(r)=2d^2\left(\sqrt{1+\left(\frac{r}{d}\right)^2}-1\right).\qquad\text{(2)}
```

Metric fitting estimates translation inside each evaluation. Image fitting optimizes it. Replay skips the solve. Point weights $w_i$ are confidences normalized to sum to 1, with zero weight for masked points.

### 3.2   Image landmarks

Let $a$ be the maximum wrist-to-knuckle distance over visible non-thumb knuckles, floored at 2 pixels. Given pixels $u_i$, focal lengths $f$ and principal point $o$, we minimize

```math
\pi(X)=f\odot(X_{xy}/X_z)+o,\qquad E_{\rm img}=\sum_i w_i\,\rho_{0.08}\left(\frac{\|\pi(X_i)-u_i\|}{a}\right)+0.00012\|q\|^2+0.0003\|\beta\|^2.\qquad\text{(3)}
```

With a visible wrist and at least 3 observed knuckles, a weak-perspective fit to the palm plane gives two depth signs. Adam optimizes both seeds for 180 steps by default, varying pose, shape, orientation, wrist ray and log depth. We keep the lower-cost solution with all joints in front of the camera.

An optional 3D guide $G$ instead seeds orientation by palm alignment and translation by a ray fit. Let $N$ center a skeleton and divide by its RMS radius, both using normalized guide weights $h_i$. We add

```math
E_{\rm guide}=\gamma\sum_i h_i\|N(X)_i-N(G)_i\|^2.\qquad\text{(4)}
```

The guide weight $\gamma$ is 1 for the first third of the steps and 0.15 thereafter by default. A later weight of zero still retains the initial guide term.

<!-- page -->

### 3.3   Metric joints and registered vertices

We initialize $R$ by SVD of the palm cross-covariance, flipping the last singular direction when needed to exclude a reflection. For metric joints, at least 3 observed non-collinear anchors are required. Given observations $Y_i$ and rotated points $R P_i$, form offsets $b_i$ in millimetres. Translation starts at their weighted mean and is reweighted once per objective evaluation.

```math
b_i=1000(Y_i-RP_i),\quad \bar b=\sum_i w_i b_i,\quad \alpha_i=\frac{w_i}{\sqrt{1+\|b_i-\bar b\|^2/10^2}},\quad \tau=\frac{\sum_i\alpha_i b_i}{\sum_i\alpha_i}.\qquad\text{(5)}
```

We recover $t=\tau/1000$ in metres. The reweighted mean approximates a robust translation. The original confidence weights still appear in the objective,

```math
E_{\rm met}(P,Y;\lambda)=\sum_i w_i\,\rho_{10}(\|b_i-\tau\|)+\lambda\left(0.02\|q\|^2+0.03\|\beta\|^2\right).\qquad\text{(6)}
```

**Joints.** The default prior multiplier is 1. Automatic dispatch uses 15 Levenberg–Marquardt (LM) steps. The low-level 3D routine also supports Adam with a default of 180 steps. The controlled joint experiment uses a 30-component PCA pose, 30 LM steps and $\lambda=10$. Its regressor uses 16 MANO rows and 5 fingertip vertices, reordered wrist first, then thumb through little finger.

**Registered vertices.** Vertex fitting sets $\lambda=0$. In the 20-step full-pose configuration we first take 10 PCA steps and then 10 full steps. If any skinning-weighted segment has a mean residual vector longer than 1 mm, we also run 20 full steps from the neutral seed and retain the lower objective. These routes differ in regularization and solver budget as well as observation density.

### 3.4   Numerical solution

We orthonormalize two learned 3-vectors to form $R$. For LM, let $e$ stack the signed point residual vectors scaled to reproduce the weighted robust costs, followed by the prior residuals. With Jacobian $D$ from central differences of step 0.001 and $H=D^\top D$, each sample solves

```math
\left(H+\eta\,\mathrm{diag}\left(\max(H_{kk},0.01)\right)\right)\delta=-D^\top e.\qquad\text{(7)}
```

For a point difference $u$ in mm, the residual block is $u\sqrt{2w_i/(\sqrt{1+\|u\|^2/100}+1)}$. This form avoids subtracting nearly equal values for small errors. The damping starts at 0.01. A successful Cholesky solve and a strict decrease in squared residual norm accept the trial and multiply damping by 0.4. Otherwise we keep the current state and multiply damping by 5. The pose-step and shape bounds available for independent mesh fits are disabled in this comparison. We clip damping to $[10^{-5},10^6]$ and run a fixed step budget.

### 3.5   Surfaces with unknown correspondence

A 21-anchor fit initializes an unregistered surface $U$. At each step we recompute nearest vertices in both directions and freeze matches and normals during differentiation. Let $y$ be the nearest vertex on $U$ to $x$, with normal $n_y$ and displacement $d=x-y$ in mm. With unit weights by default,

```math
D(V,U)=\frac{1}{|V|}\sum_{x\in V}w_x\,\rho_{10}\left(\sqrt{0.2\|d\|^2+0.8(n_y^\top d)^2}\right).\qquad\text{(8)}
```

The default objective adds $2[D(V,U)+D(U,V)]$ to the joint and prior terms with $\lambda=1$. Here translation is optimized explicitly. Adam runs 100 refinement steps after 180 initialization steps. Missing normals use Euclidean distance. Optional wrist weighting uses the axis from the wrist to the mean visible knuckle. We apply a sigmoid to signed axial distance divided by 4% of this axis length and normalize weights to mean 1 in each direction.

<!-- page -->

### 3.6   Shared shape across metric skeletons

A sequence of the same hand can share shape while retaining independent articulation and global pose. To accommodate systematic differences in joint definitions, an optional local offset $o_i$ in mm travels with the parent bone frame $F_{si}$ of landmark $i$ at time $s$. We fit

```math
\widetilde J_{si}=J_{si}+F_{si}o_i/1000,\qquad E_{\rm track}=\sum_s\left[E_{\rm met}(\widetilde J_s,Y_s;10)+\frac{0.25}{21}\sum_i\|o_i\|^2\right].\qquad\text{(9)}
```

Shape-only sharing fixes offsets to zero. Offset fitting requires the native MANO skeleton and changes the observation model while preserving the decoded mesh. By default 15 independent LM steps initialize poses and the mean shape. The next 15 use a Schur complement to eliminate per-frame blocks. Each frame can keep its previous pose at the proposed shared state. The total cost must decrease for the shared update to pass.

### 3.7   Synchronized mesh observations

We group by hand identity and time. Let $Y_{sc}$ be a camera mesh after wrist subtraction and rotation into world axes. With $L=778$, define whole-mesh RMS distance in mm as $d(A,B)=\|A-B\|_F/\sqrt{L}$ for meshes expressed in mm. Each camera has one confidence $a_{sc}$ normalized within its instant. Starting at the weighted mean, we apply 12 stabilized Weiszfeld updates,

```math
b_{sc}^{(k)}=\frac{a_{sc}}{\max(1,d(Y_{sc},M_s^{(k)}))},\qquad M_s^{(k+1)}=\frac{\sum_c b_{sc}^{(k)}Y_{sc}}{\sum_c b_{sc}^{(k)}}.\qquad\text{(10)}
```

We fit a registered mesh to each fused target. For shared shape, the per-frame poses and mean shape initialize a second solve against every participating view. Its predictions $W_s$ are rotated and centered on the regressed wrist. Each instant carries equal total weight.

```math
E_{\rm views}=\sum_{s,c}a_{sc}\,\rho_1\left(d(W_s,Y_{sc})\right).\qquad\text{(11)}
```

This robust penalty acts on one RMS distance per view. A camera whose prediction disagrees with the rest consequently has limited influence across the entire hand. Wrist subtraction discards global translation, so this experiment cannot measure wrist trajectories in world space.

### 3.8   Weak temporal regularization of fused meshes

Let $h_s$ be the time interval from frame $s-1$ to $s$ divided by the median interval. Set $v_s=(W_s-W_{s-1})/h_s$. The smooth configuration optimizes

```math
E_{\rm smooth}=E_{\rm views}+\frac{0.00953348}{L}\sum_{s,i}\rho_6(\|v_{si}-v_{s-1,i}\|)+0.04\sum_s\|A_s\|^2.\qquad\text{(12)}
```

The motion term compares successive velocities at each vertex. We use the supplied timestamps or numeric synchronization IDs, which must increase in group order. The vector $A_s$ measures positive angular excess in degrees for the 4 non-thumb fingers in shaped bone frames. At the MCP, PIP and DIP joints the effective flexion intervals are [−43, 108], [−28, 133] and [−33, 93] degrees. Absolute lateral limits are 33, 18 and 18 degrees. These are screening thresholds.

We optimize increments around the initial pose and first two rotation rows, scaling them by 0.25 and 0.04 respectively. For $T$ frames we scale the shared shape increment by $0.5/\sqrt{T}$. Both shared variants use L-BFGS with strong Wolfe line search, history size 10 and at most 40 iterations. They start from the same per-frame solution. Their difference includes both temporal and angular penalties.

<!-- page -->

### 3.9   Single-camera video

The workbench starts from independent image fits and initializes one shape vector with the coordinate-wise median. The image objective in Eq. (3) is summed over the track, retaining its shape penalty once per frame. The wrist trajectory remains in camera coordinates. Let $h_s$ now denote the source-frame gap divided by the sampling stride and $D_sP=(P_s-P_{s-1})/h_s$. For a path of $K$ points in metres we define

```math
C(P,\sigma)=\sum_s\frac{m_s}{K}\sum_i\left(\sqrt{1+\frac{\|(D_sP)_i-(D_{s-1}P)_i\|^2}{\sigma^2}}-1\right).\qquad\text{(13)}
```

The sum starts at the third sampled frame. The mask $m_s$ is 1 only if both adjacent gaps are at most 2 strides. Let $p_s$ be the camera-space wrist and $X_s$ the 21 joints. With the wrist broadcast across joints, the temporal option minimizes

```math
E_{\rm video}=\sum_s E_{{\rm img},s}+0.006\,C(X-p,0.006)+0.003\,C(p,0.025).\qquad\text{(14)}
```

The larger wrist scale reduces the penalty for a given change in wrist velocity. Adam updates pose, global rotation, wrist ray and depth per frame together with the shared shape for 80 steps. Long gaps break the motion term while retaining shape sharing.

### 3.10   Optional pose refinement for self-intersection

This pass runs only on hands with detected crossings. Starting from the incoming 45D pose $q_0$, it holds shape, rotation and wrist fixed. For a pair of surface witnesses, signed barycentric coefficients $b_{ki}$ encode their difference and $n_k$ gives the local separation direction. Within a trial both are fixed. In millimetres,

```math
g_k(q)=n_k^\top\sum_i b_{ki}V_i(q),\qquad E_{\rm gap}=\sum_{k\in\mathcal{A}}[0.25-g_k(q)]_+^2.\qquad\text{(15)}
```

Here $V_i(q)$ denotes a transformed vertex in mm and $\mathcal{A}$ retains the latest supporting planes for active region pairs. The one-sided margin stops penalizing a separated pair. Let $\Delta V$ be displacement from the input mesh and $r_i$ a 3D landmark residual in mm. The local solver minimizes the sum of displacement, pose, joint, prior and separation costs,

```math
E_{\rm local}=\frac{\|\Delta V\|_F^2}{778}+100\|q-q_0\|^2+2\sum_i w_i\|r_i\|^2+\|P(q)\|^2+\kappa E_{\rm gap}.\qquad\text{(16)}
```

Joint inputs supply the landmark targets. Mesh inputs use the incoming decoded joints. The optional prior uses swing and twist features $u$ for 12 non-thumb joints in neutral bone frames. Let $z$ be median-centered features divided by spread $s$ (1.4826 times median absolute deviation, floored at 5°). We concatenate

```math
P(q)=\alpha\left[z_{\rm twist},\ z_{\rm side}^{\rm PIP,DIP},\ \frac{u-\mathrm{clip}(u,Q_{.01},Q_{.99})}{s},\ \frac{f_{\rm DIP}-a f_{\rm PIP}-b}{s_{\rm link}}\right].\qquad\text{(17)}
```

Training poses determine the quantiles $Q$, per-finger linear flexion coefficients $a,b$ and residual spread $s_{\rm link}$. The caller sets scale $\alpha$. The contact routine recommends 0.8, while the prior constructor defaults to 0.45.

**Acceptance.** Five damped updates, each capped at 0.22 in pose-vector norm, use $\kappa=10$ initially and 100 thereafter. We measure displacement against the original mesh, with a 1 mm bound on the mean over vertices. We reject candidates that introduce a new crossing pair or increase total intersection length. Among eligible candidates the score is $10^5$ times the number of intersecting pairs plus total length and mean displacement in mm.

Standard mode uses local penetration depth. Annotation mode retries unresolved frames from the original pose with a local signed-distance query and takes that alternative only if all detected crossings clear. This optional pass is separate from the comparisons in Tables 1–3.

<!-- page -->

## 4   Experimental design and inference fidelity

### 4.1   From independent predictions to observations

**Lifting relative depth.** For A2J+ with HO3D v2 [9] weights, we invert the right-hand crop and reorder the predicted joints from wrist to fingertips. A depth-channel difference from the wrist converts to metres by a factor of 0.4/256. Let $l_i$ be the viewing ray with unit last component and $z_i$ the relative depth. We estimate wrist depth $z$ on a 1 mm grid from 0.1 to 2.0 m using neutral MANO lengths $L_{ij}$,

```math
Y_i(z)=(z+z_i)l_i,\qquad z^*=\arg\min_z\sum_{(i,j)\in\mathcal{P}}\left(\|Y_i(z)-Y_j(z)\|-L_{ij}\right)^2.\qquad\text{(18)}
```

The 5 edges connect the wrist to the 4 non-thumb knuckles and the index knuckle to the little finger knuckle. This introduces an average-size prior. The resulting metric joints enter Eq. (6) without a reference wrist or an upstream mesh.

**Independent 2D refinement.** For the WiLoR experiment on FreiHAND [10], the UA-Fit [11] network supplies pixels and precision matrices $C_i$. We hold shape fixed and take 15 LM steps from the native pose $q_0$ and orientation. With initial 3D joints $Y^0$ and pixel residuals $e_i$, the local objective is

```math
E_{\rm edit}=E_{\rm met}(J,Y^0;0)+100\|q-q_0\|^2+\frac{1}{21}\sum_i a_i\,\rho_{10}(2\|e_i\|),\qquad a_i=\frac{\sqrt{\det C_i}}{\sqrt{\det C_i}+0.04}.\qquad\text{(19)}
```

The 3D anchor uses uniform weights and its own translation estimate. For projection we independently solve weighted translation from the viewing rays at each trial pose. Wrist depth is capped at 2 m with lower bounds of 0.1 m at the wrist and 0.05 m at the nearest joint. The exported surface remains wrist-relative. This experiment uses our solver with external observations.

### 4.2   Paired measurements

For meshes in mm, let $C$ subtract the regressed wrist, $U$ denote the upstream surface and $G$ the reference. We compare source shift $S$ with reference error $E$ (PA-MPVPE). The latter uses the least-squares similarity transform $T^*$ with proper rotation and positive scale, estimated separately per image.

```math
S(V,U)=\frac{1}{778}\sum_i\|C(V)_i-C(U)_i\|,\qquad E(V,G)=\frac{1}{778}\sum_i\|T^*(V_i)-G_i\|.\qquad\text{(20)}
```

### 4.3   Adapter check

We reran 4 predictors on the same 48 evenly spaced FreiHAND images. All 192 runs returned annotations. WiLoR reused detections, HaMeR used square crops and Graphormer ran a single pass.

| Predictor | Frozen $E$ | Rerun $E$ | MANO $E$ | Adapter $S$ | Fit $S$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| HaMeR | 5.5209 | 5.5209 | 5.5209 | <0.0001 | 0.0000 |
| WiLoR | 5.0881 | 5.0882 | 5.0882 | 0.0036 | 0.0000 |
| MobRecon | 6.9807 | 6.9809 | 6.7601 | 0.0192 | 1.7057 |
| Mesh Graphormer | 5.8520 | 5.8519 | 5.7773 | 0.0128 | 0.9465 |

*Table 1. Mean distances in mm over 48 images per predictor. Adapter $S$ compares the rerun with frozen vertices. Fit $S$ compares the standardized output with the rerun. Native routes already decode MANO at inference.*

A generic square crop gave Graphormer a slightly lower $E$ than the frozen pipeline (5.825 vs. 5.852 mm) while moving the surface by 1.068 mm. Matching JPEG processing and integer crop boundaries reduced that shift to 0.013 mm. We retained the matched preprocessing for this dataset.

<!-- page -->

## 5   Results with fixed predictions

We paired 3,960 cached FreiHAND predictions per source by image ID. For Mesh Graphormer we combined the default prediction with 95 aligned scale and rotation views, including the identity view. Both fitting routes start from that fused surface. One uses every vertex and the other uses only the 21 joints derived from it.

For FreiHAND, the fingertip indices are 744, 320, 443, 555 and 672 (zero-based, thumb first). For WiLoR we separate native replay from the optional edit in Section 4.1. No predictor was rerun for Table 2.

| Transition | $E$ before | $E$ after | Shift $S$ | P95 | Worse |
| --- | ---: | ---: | ---: | ---: | ---: |
| WiLoR to native replay | 5.1081 | 5.1081 | <0.0001 | <0.0001 | 0 |
| Native replay to 2D refinement | 5.1081 | 5.1116 | 2.3480 | 0.6031 | 23 |
| Graphormer to mesh fit | 6.0375 | 5.9723 | 0.9601 | 0.1523 | 0 |
| Graphormer to joint fit | 6.0375 | 6.0092 | 1.8452 | 0.3987 | 3 |

*Table 2. Paired transitions on 3,960 images each. Distances are in mm. P95 is the 95th percentile of the absolute per-image change in $E$. Worse counts increases in $E$ above 1 mm. The second row starts from native replay. Values are rounded after aggregation.*

![FreiHAND examples A and B with derived joints, the source mesh and two displacement maps](qualitative.png)

*Figure 2. Color shows each vertex’s distance from the source after wrist centering, capped at 4 mm for display. All meshes in a row share a viewpoint and scale. The labels give mean source shift $S$ and reference error $E$ in mm. A and B mark the same observations in Figure 3.*

In A the joint fit moves the surface nearly twice as far, especially across the palm, yet the two reference errors differ by only 0.003 mm. In B the joint fit moves the surface by 2.036 mm and reaches the lower reference error. The colors measure fidelity to the input. Only the values of $E$ compare the fit to the reference.

<!-- page -->

### Source fidelity and reference accuracy

For each image we subtract the mesh fit’s score from the joint fit’s score. A positive difference favors the mesh fit. The mean differences are +0.885 mm for source shift and +0.037 mm for reference error. The corresponding medians are +0.818 and +0.040 mm.

![Paired source shift and reference error differences for all 3,960 FreiHAND images](paired.png)

*Figure 3. Each point is one image. All points lie to the right of zero. Above the horizontal line, the mesh fit has lower PA-MPVPE. Below it, the joint fit does. Both axes use inverse hyperbolic sine spacing to show small changes and outliers together. Tick labels give distances in mm.*

The mesh fit preserved the source better on every image, with a minimum advantage of 0.189 mm. It also had lower reference error on 2,393 images (60.4%), while the joint fit had lower reference error on the other 1,567 (39.6%). Against the reference, 1,731 pairs (43.7%) were within 0.1 mm of each other. The mesh fit led by at least 0.1 mm in 1,420 cases and the joint fit in 809. We chose this tolerance after inspection to describe the distribution. It has no established anatomical significance.

**Case selection.** We selected A near the median shift difference and zero reference difference. B targets the upper quartile of the shift difference and the 5th percentile of the reference difference. Both selections favor typical source error and mesh-fit shift. These examples illustrate two outcomes. The percentages in Figure 3 use the full set.

### Sensitivity to alignment

Removing only wrist translation retains differences in scale and orientation. Under this alignment, mean reference error was 13.040 mm for mesh fitting and 12.966 mm for joint fitting. The joint route led on 2,232 images, including 1,026 where it also led under similarity alignment. Changing alignment switched the preferred route for 1,747 images (44.1%). As a control, similarity-aligning each fit to the source still favored mesh fitting on all 3,960 images.

### Refinement with independent 2D observations

Native WiLoR replay moved the decoded surface by less than 0.001 mm on average. Adding 2D observations moved it by 2.348 mm. The mean change in $E$ was +0.0036 mm before rounding the table entries. For 23 images the error increased by over 1 mm and for 7 it decreased by over 1 mm. Keeping the original record lets an annotator inspect and reverse individual edits.

<!-- page -->

## 6   Multi-view and temporal results

Synchronized cameras observe one pose from different directions. A video follows a hand through different poses. We separate the effect of fusing views at one instant from the effect of constraining successive fits.

**Synchronized views.** We used cached HaMeR predictions from the DexYCB [12] S1 test split, covering 2 subjects, 200 sequences and 13,016 synchronized instants across 8 cameras. Given hand identity, side and camera rotations, we subtract each wrist position and rotate the meshes into common axes. A geometric median provides a target for each frame. The resulting pose retains world orientation and is wrist-relative.

**Sequence constraints.** We initialize both sequence variants from independent 20-step mesh fits. Sharing shape uses the original views again under the view-level objective in Section 3.7. Rows 2 and 3 thus use different objectives. The final row jointly adds motion and angle penalties.

| HaMeR input and fitting configuration | MPJPE | MPVPE |
| --- | ---: | ---: |
| Participating views, scored individually | 10.814 | 10.462 |
| Per-frame multi-view fusion | 6.877 | 6.677 |
| Fusion with shared shape | 6.847 | 6.648 |
| Fusion with shared shape and weak temporal regularization | 6.712 | 6.521 |

*Table 3. Wrist-aligned mean joint and vertex errors in mm. The first row averages individual errors over the views used for fusion at each instant. Every row weights all instants equally. View selection uses detections.*

![Eight calibrated cameras and full framewise error curves for DexYCB sequence 20201002_110108](multiview.png)

*Figure 4. Camera positions and orientations come from calibration. Frustum sizes are illustrative. The plot includes all 63 evaluated frames of a sequence near the median error across the 4 configurations. Each step on the vertical axis doubles the error. The green curve includes shared shape and both additional penalties.*

Fusion accounts for most of the reduction in mean joint error. At frame 50 in Figure 4, the single-view mean is 10.49 mm, fusion reaches 8.53 mm and the full sequence fit reaches 5.63 mm. The large errors at the start persist across configurations.

Across the full split, adding the weak temporal configuration to shared shape reduced mean vertex error in 195 of 200 sequences. At 13 instants the error increased by more than 5 mm. We retained all 289 instants with fewer than 2 detections by using all 8 predictions. Elsewhere we used the detected views.

<!-- page -->

## 7   Discussion and limitations

**Annotation transfer.** A low aligned error can hide a change in orientation. For editing an existing annotation, the source shift reveals that change. For a single-camera grasp tracked with RTMPose [13], we instead retain the wrist path and fit the image sequence as in Section 3.9. Table 3 evaluates wrist-relative multi-view fusion.

**Replay and reuse.** Decoded vertices differed from the pre-export vertices by less than 0.001 mm for 5 predictors on one photo, A2J+ on another photo and 19 left-hand fits sampled every third frame in a 57-frame video. This checks serialization. The 5 adapters for 3D predictions share a runtime after separate graph export and require a licensed MANO model. Native and A2J+ image adapters currently handle right hands.

**Independent joint predictions.** A2J+ returned 21 joints for 64 HO3D v2 training images from 16 sequences. Stored detections included 13 full-frame fallbacks. With estimated wrist depth, wrist-aligned joint error rose from 14.30 to 14.84 mm after 15 LM steps, scoring mesh-regressed joints in HO3D order. All 64 fits replayed within 0.001 mm. Training overlap is possible.

**Scope.** We inspected the evaluation data during development. The 48-image check overlaps with the larger FreiHAND cache and holds WiLoR detections fixed. The derived joints in Section 5 isolate conversion of a common surface, so their results cannot establish accuracy for an independent joint predictor. Neither axis of Figure 3 measures absolute wrist translation. These experiments do not evaluate hand–object contact.

## 8   Conclusion

Manoify preserves compatible parameters and turns sparse or dense observations into editable hand annotations. In our paired study the mesh fit consistently retained more of the input geometry, while the preferred fit against a reference depended on alignment. Across sequences, synchronized views supplied most of the measured gain. For annotation transfer, we recommend keeping the original prediction alongside the editable record and reporting source shift, reference error and alignment together.

## References

[1] Javier Romero, Dimitrios Tzionas, Michael J. Black. [Embodied Hands: Modeling and Capturing Hands and Bodies Together](https://mano.is.tue.mpg.de/). ACM Transactions on Graphics, 36(6), 2017.

[2] Federica Bogo et al. [Keep it SMPL: Automatic Estimation of 3D Human Pose and Shape from a Single Image](https://smplify.is.tue.mpg.de/). ECCV, 2016.

[3] Yuxiao Zhou et al. [Monocular Real-time Hand Shape and Motion Capture using Multi-modal Data](https://arxiv.org/abs/2003.09572). CVPR, 2020.

[4] Georgios Pavlakos et al. [Reconstructing Hands in 3D with Transformers](https://arxiv.org/abs/2312.05251). CVPR, 2024.

[5] Rolandos Alexandros Potamias et al. [WiLoR: End-to-end 3D Hand Localization and Reconstruction in-the-wild](https://arxiv.org/abs/2409.12259). CVPR, 2025.

[6] Xingyu Chen et al. [MobRecon: Mobile-Friendly Hand Mesh Reconstruction from Monocular Image](https://arxiv.org/abs/2112.02753). CVPR, 2022.

[7] Kevin Lin, Lijuan Wang, Zicheng Liu. [Mesh Graphormer](https://arxiv.org/abs/2104.00272). ICCV, 2021.

[8] Changlong Jiang et al. [3D Hand Pose Estimation via Articulated Anchor-to-Joint 3D Local Regressors](https://doi.org/10.1109/TPAMI.2025.3609907). IEEE TPAMI, 2026.

[9] Shreyas Hampali et al. [HOnnotate: A Method for 3D Annotation of Hand and Object Poses](https://arxiv.org/abs/1907.01481). CVPR, 2020.

[10] Christian Zimmermann et al. [FreiHAND: A Dataset for Markerless Capture of Hand Pose and Shape from Single RGB Images](https://openaccess.thecvf.com/content_ICCV_2019/papers/Zimmermann_FreiHAND_A_Dataset_for_Markerless_Capture_of_Hand_Pose_and_ICCV_2019_paper.pdf). ICCV, 2019.

[11] Marsil Zakour et al. [Learn 2D, Solve 3D: UA-Fit, an Uncertainty-Weighted Analytical Solver for Multi-view Hand Mesh Recovery](https://github.com/MarsilZakour/ua-fit-code). ECCV HANDS Workshop, 2026.

[12] Yu-Wei Chao et al. [DexYCB: A Benchmark for Capturing Hand Grasping of Objects](https://arxiv.org/abs/2104.04631). CVPR, 2021.

[13] Tao Jiang et al. [RTMPose: Real-Time Multi-Person Pose Estimation based on MMPose](https://arxiv.org/abs/2303.07399). arXiv:2303.07399, 2023.
