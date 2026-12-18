# Predictions from a fitted ReLU network

Evaluates a network fitted by
[`relunn()`](https://fangzhou-xie.github.io/relunn/reference/relunn.md)
at new covariate values. If the fit rescaled the covariates, `newdata`
is first rescaled with the minima and ranges of the data used for
fitting (not with its own). The predictions are truncated to
`[-bound, bound]`, with the `bound` given to
[`relunn()`](https://fangzhou-xie.github.io/relunn/reference/relunn.md).

## Usage

``` r
# S3 method for class 'relunn'
predict(object, newdata, ...)
```

## Arguments

- object:

  A fit returned by
  [`relunn()`](https://fangzhou-xie.github.io/relunn/reference/relunn.md).

- newdata:

  Covariates at which to predict. What it must be depends on how the fit
  was made.

  For a fit made with the matrix interface: one of the forms that
  [`relunn()`](https://fangzhou-xie.github.io/relunn/reference/relunn.md)
  accepts for `x`, with the same number of columns as the data used for
  fitting and in the same order. Columns are matched by position, not by
  name. A numeric vector is always read as a single covariate; to
  predict at one point of several covariates, pass a matrix with one
  row, for example `x[1, , drop = FALSE]`.

  **For a fit made with a formula: a data frame** that holds the
  variables of the covariates, found by name; the outcome is not needed.
  The covariates are built from it as when fitting: transformations are
  computed again, and a factor or character column gets the columns and
  the coding of the fit, whichever of its levels occur in `newdata`.
  **Each variable must be of the type it had when fitting**: a number
  stays a number, and a factor is given as a factor or as text. These
  are errors: a level that no row used for fitting had, a variable of
  another type, a variable that is absent, and a missing value (no row
  is dropped at prediction). A factor in `newdata` that carries
  contrasts of its own gets R's warning "contrasts dropped"; the coding
  of the fit is used. Whatever the formula uses that is not a column of
  `newdata` is looked for from the global environment, **which can give
  wrong predictions without an error**; see the section on the formula
  interface in
  [`relunn()`](https://fangzhou-xie.github.io/relunn/reference/relunn.md).

- ...:

  Not used. It is there because the generic
  [`stats::predict()`](https://rdrr.io/r/stats/predict.html) has it.

## Value

A numeric vector with one prediction per row of `newdata`.

## Details

A value of `newdata` outside the range seen when fitting is not an
error: it is mapped outside \\\[0, 1\]\\ and the network is evaluated
there.

## Examples

``` r
if (FALSE) { # torch::torch_is_installed()
set.seed(1)
x <- matrix(runif(200 * 2), 200, 2)
y <- sin(2 * pi * x[, 1]) + x[, 2]^2 + rnorm(200, sd = 0.5)
fit <- relunn(x, y, bound = 2, steps = 50, seed = 1)
x_new <- matrix(runif(10 * 2), 10, 2)
predict(fit, x_new)
}
```
