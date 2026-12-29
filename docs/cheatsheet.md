# Cheat sheet

Every formula and term from the series on one page, with the notebook where it gets built. The point of this page is that you don't have to scroll back through the notebooks in order to find something.

## The formulas

| what | formula | notebook |
|---|---|---|
| PD control | $u = k_p(x^* - x) - k_d v$ | 01 |
| critical damping | $k_d = 2\sqrt{m k_p}$ | 01 |
| planning | $\min_{a_{1:H}} \sum_t c(s_{t+1}, a_t)$ with $s_{t+1} = f(s_t, a_t)$ | 02 |
| CEM round | sample $x_i\sim\mathcal N(\mu,\sigma^2)$, keep the best $k$, refit $\mu,\sigma$ | 02 |
| LQR gain (one number) | $k = \dfrac{pab}{r + pb^2}$ | 02 |
| rollout error | $e_H \le \varepsilon\,\dfrac{L^H-1}{L-1}$ | 03 |
| JEPA loss | $\lVert \text{pred}(\text{enc}(o_t), a_t) - \text{enc}(o_{t+1})\rVert^2$ | 04 |
| average arrow | $\varphi(t) = \frac1N\sum_n e^{ith_n}$, and $e^{-t^2/2}$ for a bell curve | 05 |
| Epps–Pulley | $T = N\int e^{-t^2/2}\,\lvert\varphi(t)-e^{-t^2/2}\rvert^2 dt$ | 05 |
| SIGReg | $\frac1M\sum_m T(Zu_m)$, random unit $u_m$ | 05 |
| LeWM loss | $\lVert\hat z_{t+1}-z_{t+1}\rVert^2 + \lambda\,\text{SIGReg}(Z)$, $\lambda\approx0.09$ | 06 |
| AdaLN block | $x \leftarrow x + g(a)\,\text{layer}(x(1+\gamma(a))+\beta(a))$ | 06 |
| latent planning cost | $\lVert\hat z_H - \text{enc}(o_{\text{goal}})\rVert^2$ | 07 |
| behavior cloning | $\min_\theta \mathbb E\lVert\pi_\theta(s)-a\rVert^2$ | 09 |
| temporal ensembling | $w_i = e^{-mi}$, $i=0$ is the oldest | 09 |
| flow matching | $x_\tau=(1-\tau)\varepsilon+\tau a$, learn $v(x_\tau,\tau)\approx a-\varepsilon$ | 10 |
| sampling a flow | $x \leftarrow x + \delta\,v(x,\tau)$, ten steps from noise | 10 |

## The words

**Action chunk.** A bunch of future actions predicted at once (09).
**AdaLN-zero.** The action gets to turn the knobs of a network layer, and it starts out at "no effect" (06).
**Closed loop / open loop.** Acting while you keep looking, versus playing out a fixed plan (00, 01).
**Collapse.** The encoder says the same thing about every picture, which makes the prediction perfect but useless (04).
**CEM.** Guess a lot, keep the best guesses, then guess again near those (02).
**Drift.** Small policy errors put you in states the policy never saw, and the errors there are bigger (09).
**Encoder.** Picture in, short list of numbers out (04, 06).
**Horizon.** How far ahead a planner looks (02, 07).
**JEPA.** Predict the description of the future instead of its pixels (04).
**Latent.** Another name for the description $z$.
**LeWM.** A JEPA world model trained from pixels with two loss terms (06).
**Model exploitation.** The planner finds plans that only look good because the model is wrong about them (03, 08).
**MPC.** Plan, play a little bit of the plan, look, then plan again (02).
**Policy.** Anything that maps what you see to what you do (00).
**Probe.** A small readout you train to check whether some information is in $z$ (04, 08).
**Proprioception.** The robot's sense of its own joints, which is the "body" token in the VLA (11).
**Rollout.** Running a model forward on its own predictions, over and over (03).
**SIGReg.** One number for how far a batch is from a round Gaussian cloud (05).
**VLA.** Vision-language-action model, where a picture and a sentence go in and actions come out (11).
**World model.** Predicts what happens if you act (00, 03, 06).
