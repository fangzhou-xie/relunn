# Estimated treatment effects from a fitted X-learner

Evaluates the CATE estimate of a fit returned by
[`xlearner()`](https://fangzhou-xie.github.io/relunn/reference/xlearner.md)
at new covariate values: \$\$\hat\tau(x) = \omega(x) \hat\tau_0(x) +
(1 - \omega(x)) \hat\tau_1(x),\$\$ where \\\hat\tau_0\\ and
\\\hat\tau_1\\ are the networks `tau0` and `tau1` of the fit and
\\\omega\\ is the `omega` given to
[`xlearner()`](https://fangzhou-xie.github.io/relunn/reference/xlearner.md).
If the fit rescaled the covariates, `newdata` is first rescaled with the
stored minima and ranges of the data used for fitting (both groups
together), not with its own.

## Usage

``` r
# S3 method for class 'xlearner'
predict(object, newdata, ...)
```

## Arguments

- object:

  A fit returned by
  [`xlearner()`](https://fangzhou-xie.github.io/relunn/reference/xlearner.md).

- newdata:

  Covariates at which to predict. What it must be depends on how the fit
  was made.

  For a fit made with the matrix interface: one of the forms that
  [`xlearner()`](https://fangzhou-xie.github.io/relunn/reference/xlearner.md)
  accepts for `x`, with the same number of columns as the data used for
  fitting and in the same order. Columns are matched by position, not by
  name. A numeric vector is always read as a single covariate; to
  predict at one point of several covariates, pass a matrix with one
  row, for example `x[1, , drop = FALSE]`.

  **For a fit made with a formula: a data frame** that holds the
  variables of the covariates, found by name; neither the outcome nor
  the treatment is needed. The covariates are built from it as when
  fitting: transformations are computed again, and a factor or character
  column gets the columns and the coding of the fit, whichever of its
  levels occur in `newdata`. **Each variable must be of the type it had
  when fitting**: a number stays a number, and a factor is given as a
  factor or as text. These are errors: a level that no row used for
  fitting had, a variable of another type, a variable that is absent,
  and a missing value (no row is dropped at prediction). A factor in
  `newdata` that carries contrasts of its own gets R's warning
  "contrasts dropped"; the coding of the fit is used. Whatever the
  formula uses that is not a column of `newdata` is looked for from the
  global environment, **which can give wrong predictions without an
  error**; see the section on the formula interface in
  [`xlearner()`](https://fangzhou-xie.github.io/relunn/reference/xlearner.md).

- ...:

  Not used. It is there because the generic
  [`stats::predict()`](https://rdrr.io/r/stats/predict.html) has it.

## Value

A numeric vector with one estimated treatment effect per row of
`newdata`.

## Details

If one of the two treatment groups was empty when fitting, the estimate
is zero at every point.

## Examples

``` r
if (FALSE) { # torch::torch_is_installed()
set.seed(1)
n <- 400
x <- matrix(runif(n * 2), n, 2)
w <- rbinom(n, 1, 0.5)
y <- sin(2 * pi * x[, 1]) + w * (2 * x[, 2] - 1) + rnorm(n, sd = 0.25)
fit <- xlearner(x, y, w, steps = 50, seed = 1)
x_new <- matrix(runif(10 * 2), 10, 2)
predict(fit, x_new)
}
```
