# Fit a deep ReLU network by least squares

Fits a fully connected (dense) ReLU network to the outcomes `y` given
the covariates `x`, by minimising the mean squared error with Adam on
random batches. The depth and the width follow the sample size through
[`relunn_architecture()`](https://fangzhou-xie.github.io/relunn/reference/relunn_architecture.md)
unless they are set by hand.

## Usage

``` r
relunn(x, ...)

# Default S3 method
relunn(
  x,
  y,
  depth = NULL,
  width = NULL,
  a = 0.4,
  dropout = 0.05,
  bound = Inf,
  rescale = TRUE,
  steps = 4000,
  batch_size = 256,
  lr = 0.001,
  device = "cpu",
  seed = NULL,
  ...
)

# S3 method for class 'formula'
relunn(formula, data, subset, na.action, ...)
```

## Arguments

- x:

  Covariates: a numeric matrix with one row per observation, a numeric
  vector (read as a single covariate), or a data frame whose columns are
  all numeric. Missing and infinite values are an error. When the first
  argument of the call is a formula, the formula interface is used
  instead; see `formula`.

- ...:

  In the formula interface: the arguments of the matrix interface other
  than `x` and `y`, that is `depth`, `width`, `a`, `dropout`, `bound`,
  `rescale`, `steps`, `batch_size`, `lr`, `device` and `seed`. In the
  matrix interface: not used, and **any argument that arrives here is an
  error**, for example one with a misspelt name.

- y:

  Outcomes: a numeric vector with one value per row of `x`. Missing and
  infinite values are an error. See the section on the scale of the
  outcomes.

- depth, width:

  Number of hidden layers, and number of units in each hidden layer.
  `NULL` (the default) uses the rule of
  [`relunn_architecture()`](https://fangzhou-xie.github.io/relunn/reference/relunn_architecture.md)
  at the sample size `nrow(x)`; otherwise a single whole number, at
  least 1.

- a:

  Exponent of the width rule, passed to
  [`relunn_architecture()`](https://fangzhou-xie.github.io/relunn/reference/relunn_architecture.md):
  a single number strictly between 0 and 1. The paper's condition on the
  number of parameters holds when `a` is below 1/2; a larger value is
  accepted and gives a wider network that the paper's result does not
  cover.

- dropout:

  Dropout rate: a single number, at least 0 and below 1. During training
  only, each hidden unit is switched off (set to zero after its ReLU)
  with this probability at every step, independently of the others, and
  the units that stay on are multiplied by `1 / (1 - dropout)`, so
  nothing is rescaled at prediction. The fitted network that
  [`predict()`](https://fangzhou-xie.github.io/relunn/reference/predict.relunn.md)
  evaluates has all its units on. `0` turns dropout off.

- bound:

  Bound on the predictions, in the role of the paper's bound \\F\\: a
  single positive number.
  [`predict()`](https://fangzhou-xie.github.io/relunn/reference/predict.relunn.md)
  truncates its values to `[-bound, bound]`. The truncation is applied
  to predictions only and plays no part in training; see the section on
  the fitted network. The default `Inf` imposes no bound (no
  truncation).

- rescale:

  If `TRUE` (the default), each covariate is mapped to \\\[0, 1\]\\
  before fitting, by subtracting its minimum in `x` and dividing by its
  range in `x`. The minima and ranges are stored and
  [`predict()`](https://fangzhou-xie.github.io/relunn/reference/predict.relunn.md)
  applies the same map to new data. A covariate that is constant in `x`
  is only shifted (to zero), not divided. Use `FALSE` when the
  covariates already lie in \\\[0, 1\]\\.

- steps:

  Number of training (Adam) steps: a single whole number, at least 1.
  Training length is a number of steps and not of passes through the
  data, so a small sample gets as many updates as a large one.

- batch_size:

  Number of observations drawn at random for each step: a single whole
  number, at least 1. When the sample is smaller, all observations are
  used at every step.

- lr:

  Learning rate (step size) of Adam: a single finite number greater than
  0.

- device:

  Where the computation runs: `"cpu"` (the default), or for example
  `"cuda"` for a GPU.

- seed:

  `NULL` (the default) or a single whole number, at least 1, that makes
  the fit reproducible. **It sets torch's global random seed** (with
  [`torch::torch_manual_seed()`](https://torch.mlverse.org/docs/reference/torch_manual_seed.html)),
  from which the initial parameters, the batches and the units that
  dropout switches off are drawn; that seed stays set after `relunn()`
  returns. R's own random number generator is neither used nor changed,
  so [`set.seed()`](https://rdrr.io/r/base/Random.html) does not make a
  fit reproducible.

- formula:

  A formula of the form `outcome ~ covariates`, for example
  `y ~ x1 + x2`. See the section on the formula interface for what the
  right-hand side may contain. **The formula interface is selected when
  the first argument of the call is a formula**, given by position or as
  `formula =`. `relunn(data = df, formula = y ~ x1)`, with `data` first,
  does not work.

- data:

  A data frame that holds the variables of `formula`. A variable that is
  not a column of `data` is looked for in the place where the formula
  was written; `data` may be omitted, and all variables are then looked
  for there.

- subset:

  Optional. The rows of `data` to use, as an expression that is
  evaluated in `data`, for example `x1 > 0`; as in
  [`stats::lm()`](https://rdrr.io/r/stats/lm.html).

- na.action:

  Optional. A function that says what is done with the rows that have a
  missing value in a variable of `formula`, as in
  [`stats::lm()`](https://rdrr.io/r/stats/lm.html). When it is not
  given, the `na.action` setting of
  [`options()`](https://rdrr.io/r/base/options.html) is used, which is
  [`stats::na.omit()`](https://rdrr.io/r/stats/na.fail.html) unless it
  was changed: **such rows are dropped**. `na.action = na.fail` makes
  them an error.

## Value

An object of class `"relunn"`: a list with the elements

- `engine`: the fitted parameters, as ordinary R matrices and vectors
  (the object holds no torch object, so it can be saved with
  [`saveRDS()`](https://rdrr.io/r/base/readRDS.html));

- `depth`, `width`: the architecture used, as integers;

- `dropout`, `bound`: the values given in the call;

- `scaling`: a list with the minimum (`min`) and the range (`range`) of
  each covariate in `x`, or `NULL` when `rescale = FALSE`;

- `n`, `d`: the number of observations and of covariates, as integers.

A fit made with a formula has four more elements, from which
[`predict()`](https://fangzhou-xie.github.io/relunn/reference/predict.relunn.md)
builds the covariates of new data:

- `terms`: the terms of the formula without the outcome, with the global
  environment as their environment (see the section on the formula
  interface);

- `xlevels`: the levels of each factor covariate in the rows used for
  fitting, or `NULL` when no covariate is a factor;

- `contrasts`: the coding of each factor covariate, as
  [`stats::model.matrix()`](https://rdrr.io/r/stats/model.matrix.html)
  reports it, or `NULL` when no covariate is a factor;

- `na.action`: the rows that were dropped for a missing value, or `NULL`
  when none was.

## Details

There are **two ways to call `relunn()`**:

- the matrix interface, `relunn(x, y, ...)`, with a numeric matrix of
  covariates and a vector of outcomes;

- the formula interface, `relunn(y ~ x1 + x2, data = df, ...)`, with a
  formula and a data frame, as in
  [`stats::lm()`](https://rdrr.io/r/stats/lm.html).

The formula interface builds a numeric matrix and a vector from the
formula and passes them to the matrix interface, so the two give the
same fit for the same numbers. They differ in one respect: **with a
formula, rows with a missing value are dropped by default, while the
matrix interface stops with an error**.

## The formula interface

In `relunn(y ~ x1 + x2, data = df)` the outcome is on the left of `~`
and the covariates are on the right. The variables are looked for in
`data` and, when they are not found there, in the place where the
formula was written. The right-hand side is read as by
[`stats::lm()`](https://rdrr.io/r/stats/lm.html):

- `y ~ .` uses every column of `data` other than `y` as a covariate;

- a transformation such as `log(x1 + 1)` is computed when fitting and
  computed again by
  [`predict()`](https://fangzhou-xie.github.io/relunn/reference/predict.relunn.md)
  on new data;

- **a factor or character covariate becomes several numeric columns**.
  Under R's default contrasts, an unordered factor or a character
  variable becomes 0/1 dummy columns, one for each of its levels except
  the first. An ordered factor, or a factor that carries contrasts of
  its own, is coded as
  [`stats::model.matrix()`](https://rdrr.io/r/stats/model.matrix.html)
  codes it. The coding of the fit is stored, and
  [`predict()`](https://fangzhou-xie.github.io/relunn/reference/predict.relunn.md)
  codes new data in the same way, whatever the `contrasts` setting of
  [`options()`](https://rdrr.io/r/base/options.html) is by then. A level
  that no row used for fitting has (after `subset` and the removal of
  missing values) gets no column, and is unknown at prediction;

- **the intercept is dropped**: the column of ones that
  [`lm()`](https://rdrr.io/r/stats/lm.html) would add is removed,
  because the network needs no constant column;

- [`offset()`](https://rdrr.io/r/stats/offset.html) is an error: a
  network has no term that is added to its predictions unchanged.

The covariates built in this way form a numeric matrix. What this page
says about `x` holds for that matrix: `rescale` maps each of its columns
(the columns of a factor included) to \\\[0, 1\]\\, and the element `d`
of the fit is its number of columns.

`subset` and `na.action` work as in
[`lm()`](https://rdrr.io/r/stats/lm.html). **Rows with a missing value
in the outcome or in a covariate are dropped by default**; the fit
records them in its element `na.action`. With `na.action = na.fail` such
a row is an error.

**The fit does not keep the environment in which the formula was
written.** An R formula remembers the place where it was written, and a
fit that stored it would take every object of that place along when it
is saved with [`saveRDS()`](https://rdrr.io/r/base/readRDS.html) or
returned from a parallel worker. The fit stores the global environment
in its place. **The cost is at prediction**: whatever the formula uses
that is not a column of `newdata` is then looked for from the global
environment, and no longer in the place where the fit was made. For a
fit made inside a function, this has two consequences.

- A variable or a function that is local to that function is not found.
  After `y ~ poly(x1, k)` with a local variable `k`, or `y ~ sq(x1)`
  with a function `sq` defined inside the function, the fit works but
  [`predict()`](https://rdrr.io/r/stats/predict.html) stops with an
  error.

- **If the global environment holds another object of the same name,
  that one is used, without an error or a warning, and the predictions
  are silently different.** After `y ~ I(x1 * k)` with a local `k = 2`,
  [`predict()`](https://rdrr.io/r/stats/predict.html) multiplies by a
  global `k = 10` if there is one.

**A formula should therefore use only columns of `data` and functions
that are available from the global environment or an attached package.**
A constant is best written into the formula (`poly(x1, 2)`) or made a
column of `data`.

## The fitted network

The fitted network is in the class of networks of the paper this package
accompanies, which is the class of Schmidt-Hieber (2020): \$\$f(x) = W_L
\sigma(W\_{L-1} \cdots \sigma(W_0 x - v_1) \cdots - v_L),\$\$ where
\\\sigma\\ is the ReLU function, \\L\\ is the depth, and each hidden
layer has the same width. Two restrictions of that class hold for every
fit:

- **every parameter lies in \\\[-1, 1\]\\**: after each training step,
  all entries of the matrices \\W_j\\ and of the shift vectors \\v_j\\
  are put back into that interval;

- **there is no output shift**: nothing is added after the last matrix
  \\W_L\\.

The paper's class has one more restriction, which is treated
differently: a bound \\F\\ on the function itself, \\\|f(x)\| \le F\\
for every \\x\\ in \\\[0, 1\]^d\\. The argument `bound` plays the role
of \\F\\, but **the bound is not a constraint during training**. The
network is trained without it, and
[`predict()`](https://fangzhou-xie.github.io/relunn/reference/predict.relunn.md)
then truncates the network's values to `[-bound, bound]`. The truncated
function respects the bound, but it is in general not itself a network
of the same architecture, and so in general not a member of the paper's
class with the bound \\F\\; what the statements above describe is the
network before truncation. With the default `bound = Inf`, no bound is
imposed.

The network is dense: no parameter is forced to zero, so the number of
nonzero parameters is the total number of parameters. See
[`relunn_architecture()`](https://fangzhou-xie.github.io/relunn/reference/relunn_architecture.md)
for what this means for the exponent `a`.

## Scale of the outcomes

Because every parameter is bounded by 1 and there is no output shift,
the network cannot easily produce large values or a large constant
level. `relunn()` uses `y` as it is: it never centres or rescales the
outcomes. **Outcomes on a large scale should therefore be rescaled by
the user before fitting**, for example by subtracting a constant and
dividing by another so that they are of order 1; the predictions are
then transformed back by hand.

## Defaults

The defaults (`steps`, `batch_size`, `lr`, and the architecture rule
with `a = 0.4`) were checked for sample sizes of about 500 and above: on
simulated data, at the default dropout rate, with samples of 500 and of
2,000 observations. They are starting values and were not tuned. For a
much smaller sample, expect a weaker fit.

## References

Schmidt-Hieber, J. (2020). Nonparametric regression using deep neural
networks with ReLU activation function. *The Annals of Statistics*,
48(4), 1875–1897.
[doi:10.1214/19-AOS1875](https://doi.org/10.1214/19-AOS1875)

## See also

[`predict.relunn()`](https://fangzhou-xie.github.io/relunn/reference/predict.relunn.md)
for predictions,
[`relunn_architecture()`](https://fangzhou-xie.github.io/relunn/reference/relunn_architecture.md)
for the rule behind the default depth and width.

## Examples

``` r
if (FALSE) { # torch::torch_is_installed()
set.seed(1)
x <- matrix(runif(200 * 2), 200, 2)
y <- sin(2 * pi * x[, 1]) + x[, 2]^2 + rnorm(200, sd = 0.5)
# 50 steps keep the example fast; the default is 4000.
fit <- relunn(x, y, steps = 50, seed = 1)
fit
predict(fit, x[1:5, ])

# The formula interface. The factor `g` (four levels) becomes three dummy
# columns, so the network has five covariates.
df <- data.frame(y = y, x1 = x[, 1], x2 = x[, 2], g = gl(4, 50))
fit <- relunn(y ~ x1 + x2 + g, data = df, steps = 50, seed = 1)
fit
# New data need the covariates only, not the outcome.
predict(fit, df[1:5, c("x1", "x2", "g")])
}
```
