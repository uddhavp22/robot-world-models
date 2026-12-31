# Cheat sheet

The formulas and terms from the series, each with the lecture where it is built.

## Formulas

| what | formula | lecture |
|---|---|---|
| PD control | $u = k_p(x^* - x) - k_d v$ | 01 |
| critical damping | $k_d = 2\sqrt{m k_p}$ | 01 |
| planning | $\min_{a_{1:H}} \sum_t c(s_{t+1}, a_t)$ with $s_{t+1} = f(s_t, a_t)$ | 02 |
| CEM round | sample $x_i\sim\mathcal N(\mu,\sigma^2)$, keep the best $k$, refit $\mu,\sigma$ | 02 |
| LQR gain (scalar case) | $k = \dfrac{pab}{r + pb^2}$ | 02 |
| rollout error | $e_H \le \varepsilon\,\dfrac{L^H-1}{L-1}$ | 03 |
| JEPA loss | $\lVert \text{pred}(\text{enc}(o_t), a_t) - \text{enc}(o_{t+1})\rVert^2$ | 04 |
| empirical characteristic function | $\varphi(t) = \frac1N\sum_n e^{ith_n}$, and $e^{-t^2/2}$ for a standard Gaussian | 05 |
| Epps–Pulley | $T = N\int e^{-t^2/2}\,\lvert\varphi(t)-e^{-t^2/2}\rvert^2 dt$ | 05 |
| SIGReg | $\frac1M\sum_m T(Zu_m)$, random unit $u_m$ | 05 |
| LeWM loss | $\lVert\hat z_{t+1}-z_{t+1}\rVert^2 + \lambda\,\text{SIGReg}(Z)$, $\lambda\approx0.09$ | 06 |
| AdaLN block | $x \leftarrow x + g(a)\,\text{layer}(x(1+\gamma(a))+\beta(a))$ | 06 |
| latent planning cost | $\lVert\hat z_H - \text{enc}(o_{\text{goal}})\rVert^2$ | 07 |
| behavior cloning | $\min_\theta \mathbb E\lVert\pi_\theta(s)-a\rVert^2$ | 09 |
| temporal ensembling | $w_i = e^{-mi}$, $i=0$ is the oldest | 09 |
| flow matching | $x_\tau=(1-\tau)\varepsilon+\tau a$, learn $v(x_\tau,\tau)\approx a-\varepsilon$ | 10 |
| sampling a flow | $x \leftarrow x + \delta\,v(x,\tau)$, ten steps from noise | 10 |

## Terms

**Action chunk.** Several future actions predicted in one forward pass (09).

**AdaLN-zero.** Conditioning in which the action sets the scale and shift of a layer's normalization, initialized so that it has no effect (06).

**Behavior cloning.** Fitting a policy to an expert's state-action pairs with squared error (09).

**CEM.** The cross-entropy method: sample plans, keep the elites, refit the sampling distribution to them, repeat (02).

**Closed loop / open loop.** Computing each action from the latest observation, versus executing a sequence fixed in advance (00, 01).

**Collapse.** The latents lose their variance, to a point or to a few directions (dimensional collapse), and the prediction loss goes to zero without a predictor that beats the persistence baseline (04, 05).

**Compounding error.** Small policy errors lead to states the policy never saw, where its errors are bigger (09).

**DAgger.** Dataset aggregation: the learner's policy is executed and the expert labels the states it reaches (09).

**Dynamics model.** A function that gives the next state from the current state and action (01, 03).

**Encoder.** The network that maps an image to a latent (04, 06).

**Horizon.** How far ahead a planner looks (02, 07).

**JEPA.** Predict the latent of the next observation instead of its pixels (04).

**Latent.** The vector $z$ the encoder outputs for an image (04).

**LeWM.** A JEPA world model trained from pixels with two loss terms (06).

**Model exploitation.** The planner finds plans that only look good because the model is wrong about them (03, 08).

**MPC.** Model predictive control: plan, execute the start of the plan, observe, plan again (02).

**Null expectation.** The value of the SIGReg statistic for a batch drawn from the target, about 1.06 (05).

**Oracle.** A planner given the true physics and the true positions, used as a reference (07).

**Persistence baseline.** The forecast $\hat z_{t+1} = z_t$ that nothing changes, which a predictor has to beat. The code and plots label it "no change" (04, 06).

**Policy.** A map from observations to actions (00).

**Probe.** A small readout, usually linear, trained to check whether some information is in $z$ (04, 08).

**Proprioception.** The robot's measurement of its own configuration, which is the `body` token in the VLA (11).

**Reranking.** Sampling several chunks from the policy and executing the one whose rollout scores best (12).

**Rollout.** Running a model forward on its own predictions (03).

**SIGReg.** A scalar that measures how far a batch of latents is from an isotropic Gaussian (05).

**Temporal straightening.** After training, the path of $z$ along an episode turns less from step to step (08).

**Transition.** One record of state, action and next state (03).

**Value function.** The cost still to come from a state: the best achievable one in LQR (02), the expert's in 12.

**VLA.** Vision-language-action model: an image and a sentence go in and actions come out (11).

**World model.** A model that predicts what happens if you act (00, 03, 06).
