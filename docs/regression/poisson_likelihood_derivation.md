# Poisson GLM: gradient and Hessian for a general inverse link

This note derives the gradient and Hessian of the Poisson log-likelihood for a GLM
with rate \(\lambda = f(\eta)\) and linear predictor \(\eta = Xw\).

## Model

- \(y_i \sim \mathrm{Poisson}(\lambda_i)\)
- \(\eta_i = x_i^\top w\)
- \(\lambda_i = f(\eta_i)\) (inverse link)

## Log-likelihood (up to constants)

\[
L(w) = \sum_{i=1}^n \left[y_i\log(\lambda_i) - \lambda_i\right]
\]

## Gradient

Define \(\dot{\lambda}_i = \frac{d\lambda_i}{d\eta_i}\). Then

\[
\nabla_w L(w) = X^\top \left(\left(\frac{y}{\lambda} - 1\right) \odot \dot{\lambda}\right)
\]

where division and \(\odot\) are elementwise.

## Hessian

Define \(\ddot{\lambda}_i = \frac{d^2\lambda_i}{d\eta_i^2}\). The Hessian can be written as

\[
\nabla_w^2 L(w) = X^\top \mathrm{diag}(h)\,X
\]

with per-observation diagonal terms

\[
h_i = \left(\frac{y_i}{\lambda_i} - 1\right)\ddot{\lambda}_i - y_i\frac{\dot{\lambda}_i^2}{\lambda_i^2}.
\]

This matches the implementation in `pyneuroglm.regression.likelihood`.

## Canonical exponential link

For \(\lambda_i = \exp(\eta_i)\), we have \(\dot{\lambda}_i = \ddot{\lambda}_i = \lambda_i\), so

\[
h_i = -\lambda_i
\]

and therefore

\[
\nabla_w^2 L(w) = -X^\top \mathrm{diag}(\lambda)\,X,
\]

which is negative semidefinite (concave log-likelihood).

## Gaussian prior

A zero-mean Gaussian prior with symmetric positive definite precision (inverse
covariance) matrix \(C^{-1}\) has log-density

\[
P(w) = -\tfrac{1}{2}\,w^\top C^{-1} w + \tfrac{1}{2}\log\left|C^{-1}\right| - \tfrac{d}{2}\log(2\pi),
\qquad
\nabla_w P = -C^{-1} w,
\qquad
\nabla_w^2 P = -C^{-1}.
\]

For a ridge prior, \(C^{-1} = \alpha I\). The intercept is typically excluded from
penalisation by setting the corresponding diagonal entry to zero, corresponding to an
improper flat prior on the intercept. In that partially improper case, the
hyperparameter-dependent normalising term is the pseudo-log-determinant over the
penalised (strictly positive eigenvalue) subspace:

\[
\tfrac{1}{2}\log\left|C^{-1}\right|_+ = \tfrac{1}{2}\sum_{\lambda_i(C^{-1}) > 0} \log \lambda_i.
\]

For a ridge prior with an unpenalised intercept and \(p\) penalised features,
\(\tfrac{1}{2}\log|C^{-1}|_+ = \tfrac{p}{2}\log\alpha\).

This matches the implementation in `pyneuroglm.regression.prior` (which omits only the
hyperparameter-independent \(-\tfrac{k}{2}\log(2\pi)\) constant).

## MAP objective

The log-posterior is the sum of log-likelihood and log-prior:

\[
\log p(w \mid y) \propto L(w) + P(w).
\]

The MAP estimate \(\hat{w}\) maximises this, or equivalently minimises the negative
log-posterior \(-L(w) - P(w)\). At the optimum the gradient vanishes:

\[
\nabla_w L(\hat{w}) + \nabla_w P(\hat{w}) = 0.
\]

Note that \(\tfrac{1}{2}\log|C^{-1}|_+\) does not depend on \(w\), so it does not affect
\(\hat{w}\), \(\nabla_w P\), or \(\nabla_w^2 P\), but it **is** essential when comparing
hyperparameters via the marginal likelihood.

## Laplace approximation

The posterior covariance is approximated by the inverse of the negative Hessian of the
log-posterior evaluated at the MAP estimate \(\hat{w}\):

\[
\Sigma_{\mathrm{post}} \approx \left[-\nabla_w^2 L(\hat{w}) - \nabla_w^2 P(\hat{w})\right]^{-1}.
\]

Marginal standard deviations are \(\sqrt{\mathrm{diag}(\Sigma_{\mathrm{post}})}\).

Expanding \(L(w) + \log p(w \mid \alpha)\) to second order around the training-data MAP
estimate \(\hat{w}\) yields the Laplace approximation to the log marginal likelihood
(log evidence):

\[
\log p(y \mid \alpha)
\approx L(\hat{w}) - \tfrac{1}{2}\,\hat{w}^\top C^{-1}\hat{w}
+ \tfrac{1}{2}\log\left|C^{-1}\right|_+
- \tfrac{1}{2}\log\left|\Sigma_{\mathrm{post}}^{-1}\right|
\]

(up to constants independent of \(\alpha\), such as \(\tfrac{d - k}{2}\log(2\pi)\) when
\(k\) of \(d\) parameters are penalised). For a fully proper prior (\(k = d\)), the
\(-\tfrac{d}{2}\log(2\pi)\) from the prior cancels with the \(+\tfrac{d}{2}\log(2\pi)\)
from the Gaussian integral; for an unpenalised intercept (\(k = d - 1\)), this yields the
restricted (REML-style) Laplace log-evidence.

Because the expansion drops the first-order term using
\(\nabla_w L(\hat{w}) + \nabla_w P(\hat{w}) = 0\), this approximation is valid only when
evaluated on the **same training data** used to compute \(\hat{w}\).

This is used for hyperparameter selection (e.g., choosing \(\alpha\)).

These match the implementations in `pyneuroglm.regression.posterior` and
`pyneuroglm.regression.empirical_bayes`.
