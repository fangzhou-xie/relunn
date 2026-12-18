# X-learner with ReLU networks

Estimates the conditional average treatment effect (CATE), \\\tau(x) =
E\[Y(1) - Y(0) \mid X = x\]\\, with the X-learner of Künzel et al.
(2019), using a ReLU network fitted by
[`relunn()`](https://fangzhou-xie.github.io/relunn/reference/relunn.md)
for each of its four regressions. This is Algorithm 1 of the paper this
package accompanies. The algorithm's bound \\F\\ corresponds to `bound`:
the two response networks use `bound` and the two CATE networks
`2 * bound`, each imposed by truncating the predictions and not as a
constraint during training, as described in the section on the fitted
network in
[`relunn()`](https://fangzhou-xie.github.io/relunn/reference/relunn.md).

## Usage

``` r
xlearner(x, ...)

# Default S3 method
xlearner(x, y, w, omega = 0.5, bound = Inf, rescale = TRUE, seed = NULL, ...)

# S3 method for class 'formula'
xlearner(formula, data, subset, na.action, ...)
```

## Arguments

- x:

  Covariates of all observations, treated and control: a numeric matrix
  with one row per observation, a numeric vector (read as a single
  covariate), or a data frame whose columns are all numeric. Missing and
  infinite values are an error. When the first argument of the call is a
  formula, the formula interface is used instead; see `formula`.

- ...:

  Further arguments **passed to
  [`relunn()`](https://fangzhou-xie.github.io/relunn/reference/relunn.md)**
  for each of the four networks: `depth`, `width`, `a`, `dropout`,
  `steps`, `batch_size`, `lr` and `device`. A `depth` or `width` given
  here is used for all four networks, in place of the rule that follows
  the group sizes. An argument that
  [`relunn()`](https://fangzhou-xie.github.io/relunn/reference/relunn.md)
  does not have, for example one with a misspelt name, is an error. In
  the formula interface, `...` also takes the other arguments of the
  matrix interface: `omega`, `bound`, `rescale` and `seed`.

- y:

  Outcomes: a numeric vector with one value per row of `x`. Missing and
  infinite values are an error. The outcomes are used as they are; see
  the section on the scale of the outcomes in
  [`relunn()`](https://fangzhou-xie.github.io/relunn/reference/relunn.md).

- w:

  Treatment indicator, one value per row of `x`: a logical vector
  (`TRUE` = treated), or a numeric vector of 0s (control) and 1s
  (treated). Missing values are an error.

- omega:

  Weight \\\omega\\ of `tau0` in the estimate; `tau1` gets `1 - omega`.
  Either a single number in \\\[0, 1\]\\ (the default is 0.5), or a
  function. A function is called by
  [`predict()`](https://fangzhou-xie.github.io/relunn/reference/predict.xlearner.md)
  with the covariates at which to predict, as a numeric matrix with one
  row per point and on their original scale (before any rescaling), and
  must return one number in \\\[0, 1\]\\ per row. **For a fit made with
  a formula, that matrix is the one built from the formula**: its
  columns are the covariates after any transformation, with a factor as
  the columns it was coded into (its dummy columns under R's default
  contrasts), named as
  [`stats::model.matrix()`](https://rdrr.io/r/stats/model.matrix.html)
  names them (for example `x1`, `log(x1 + 1)` or `gb` for the level `b`
  of a factor `g`), again on their original scale. Künzel et al. (2019)
  recommend an estimate of the propensity score.

- bound:

  Bound on the response functions: a single positive number. `mu0` and
  `mu1` are fitted with `bound`, `tau0` and `tau1` with `2 * bound`; see
  [`relunn()`](https://fangzhou-xie.github.io/relunn/reference/relunn.md)
  for what the bound does. The default `Inf` means no truncation.

- rescale:

  If `TRUE` (the default), each covariate is mapped to \\\[0, 1\]\\ with
  its minimum and range over all rows of `x`, that is, over both groups
  together; see the section on rescaling. Use `FALSE` when the
  covariates already lie in \\\[0, 1\]\\.

- seed:

  `NULL` (the default) or a single whole number, at least 1, that makes
  the fit reproducible. **The four networks get four consecutive
  seeds**: `seed` for `mu0`, `seed + 1` for `mu1`, `seed + 2` for `tau0`
  and `seed + 3` for `tau1`. `xlearner(seed = s)` and
  `xlearner(seed = s + 1)` therefore share three of their four seeds, so
  replications that should be independent need seeds at least 4 apart.
  As in
  [`relunn()`](https://fangzhou-xie.github.io/relunn/reference/relunn.md),
  these set torch's global random seed, and
  [`set.seed()`](https://rdrr.io/r/base/Random.html) does not make a fit
  reproducible. With `NULL`, none of the four fits is seeded.

- formula:

  A formula of the form `outcome ~ covariates | treatment`, for example
  `y ~ x1 + x2 | treat`. See the section on the formula interface. **The
  formula interface is selected when the first argument of the call is a
  formula**, given by position or as `formula =`.
  `xlearner(data = df, formula = y ~ x1 | treat)`, with `data` first,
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
  missing value in the outcome, a covariate or the treatment, as in
  [`stats::lm()`](https://rdrr.io/r/stats/lm.html). When it is not
  given, the `na.action` setting of
  [`options()`](https://rdrr.io/r/base/options.html) is used, which is
  [`stats::na.omit()`](https://rdrr.io/r/stats/na.fail.html) unless it
  was changed: **such rows are dropped**. `na.action = na.fail` makes
  them an error.

## Value

An object of class `"xlearner"`: a list with the elements

- `mu0`, `mu1`, `tau0`, `tau1`: the four fitted networks, each an object
  of class `"relunn"`, or all four `NULL` when a group is empty;

- `omega`, `bound`: the values given in the call;

- `scaling`: a list with the minimum (`min`) and the range (`range`) of
  each covariate over all rows of `x`, or `NULL` when `rescale = FALSE`.
  The four networks themselves store no scaling: they were fitted on
  covariates that were already rescaled;

- `n0`, `n1`, `d`: the sizes of the control and treated groups and the
  number of covariates, as integers.

A fit made with a formula has four more elements, from which
[`predict()`](https://fangzhou-xie.github.io/relunn/reference/predict.xlearner.md)
builds the covariates of new data:

- `terms`: the terms of the covariates (neither the outcome nor the
  treatment is part of them), with the global environment as their
  environment;

- `xlevels`: the levels of each factor covariate in the rows used for
  fitting, or `NULL` when no covariate is a factor;

- `contrasts`: the coding of each factor covariate, as
  [`stats::model.matrix()`](https://rdrr.io/r/stats/model.matrix.html)
  reports it, or `NULL` when no covariate is a factor;

- `na.action`: the rows that were dropped for a missing value, or `NULL`
  when none was.

## Details

There are **two ways to call `xlearner()`**:

- the matrix interface, `xlearner(x, y, w, ...)`, with a numeric matrix
  of covariates, a vector of outcomes and a vector of treatment
  indicators;

- the formula interface,
  `xlearner(y ~ x1 + x2 | treat, data = df, ...)`, with a formula and a
  data frame.

The formula interface builds the matrix and the two vectors from the
formula and passes them to the matrix interface, so the two give the
same fit for the same numbers. They differ in one respect: **with a
formula, rows with a missing value are dropped by default, while the
matrix interface stops with an error**.

## The formula interface

The formula has the form **`outcome ~ covariates | treatment`**: the
outcome on the left of `~`; on the right the covariates, then a bar `|`,
then the treatment. A formula without a bar, with more than one bar, or
without an outcome is an error.

The covariates are read as in
[`relunn()`](https://fangzhou-xie.github.io/relunn/reference/relunn.md)
(see the section on the formula interface there): a transformation such
as `log(x1 + 1)` is allowed; **a factor or character covariate becomes
several numeric columns**, which are 0/1 dummy columns under R's default
contrasts, and the coding of the fit is used again at prediction; **the
intercept is dropped**;
[`offset()`](https://rdrr.io/r/stats/offset.html) is an error.

The treatment part is an expression that is evaluated in `data` like the
other variables. It may be the name of a column, such as `treat`, or a
comparison, such as `treat == 1` or `group == "treated"`. Its values
must be what the matrix interface accepts for `w`: logical (`TRUE` =
treated), or the numbers 0 (control) and 1 (treated).

**With a dot, the treatment is not a covariate**: in `y ~ . | treat` the
dot stands for every column of `data` other than `y` and `treat`. More
generally, every variable named in the treatment part is left out, for
example `group` in `y ~ . | group == "treated"`. **A formula with a dot
needs a data frame as `data`**: with a `data` of another kind, such as a
list, it is an error, and the covariates must be named.

`subset` and `na.action` work as in
[`stats::lm()`](https://rdrr.io/r/stats/lm.html). **A row with a missing
value in the outcome, in a covariate or in the treatment is dropped by
default**, from all three alike; the fit records the dropped rows in its
element `na.action`. With `na.action = na.fail` such a row is an error.

As in
[`relunn()`](https://fangzhou-xie.github.io/relunn/reference/relunn.md),
**the fit does not keep the environment in which the formula was
written**, so that saving the fit with
[`saveRDS()`](https://rdrr.io/r/base/readRDS.html), or returning it from
a parallel worker, does not take every object of that place along. The
fit stores the global environment in its place. **The cost is at
prediction**: whatever the formula uses that is not a column of
`newdata` is then looked for from the global environment, and no longer
in the place where the fit was made. For a fit made inside a function,
this has two consequences.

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

## The four networks

Write "control group" for the observations with `w = 0` (there are
\\n_0\\ of them) and "treated group" for those with `w = 1` (\\n_1\\).
The estimator is built in three steps.

1.  Two networks estimate the response functions:

    - `mu0` is fitted on the **control group**, outcomes on covariates;

    - `mu1` is fitted on the **treated group**, outcomes on covariates.

2.  Each observation gets an imputed treatment effect, the difference
    between its outcome and the response network of the *other* group:
    \$\$D_i = y_i - \hat\mu_0(x_i) \quad \text{if } w_i = 1, \qquad D_i
    = \hat\mu_1(x_i) - y_i \quad \text{if } w_i = 0.\$\$ Two more
    networks regress the imputed effects on the covariates:

    - `tau0` is fitted on the **control group**;

    - `tau1` is fitted on the **treated group**.

3.  The estimate is their weighted average, \$\$\hat\tau(x) = \omega(x)
    \hat\tau_0(x) + (1 - \omega(x)) \hat\tau_1(x).\$\$

**Each network follows the size of its own group**: the depth and the
width of `mu0` and `tau0` come from
[`relunn_architecture()`](https://fangzhou-xie.github.io/relunn/reference/relunn_architecture.md)
at \\n_0\\, and those of `mu1` and `tau1` at \\n_1\\. The predictions of
`mu0` and `mu1` are truncated to `[-bound, bound]`, and those of `tau0`
and `tau1` to `[-2 * bound, 2 * bound]`, because a difference of two
functions bounded by `bound` can be twice as large.

**If one of the two groups is empty, the estimator is zero**: no network
is fitted, a warning is given, and
[`predict()`](https://fangzhou-xie.github.io/relunn/reference/predict.xlearner.md)
returns zero everywhere.

## Rescaling and the paper's assumption

With `rescale = TRUE`, each covariate is mapped to \\\[0, 1\]\\ with its
minimum and its range over **both groups together**, and the four
networks are fitted on the rescaled covariates. Both groups must share
one map, since a network fitted on one group is evaluated at the
covariates of the other. This is the only place where the data of the
two groups are used together, and it **goes beyond the paper's
Assumption "Optimization"**, which requires `mu0` and `mu1` to depend on
the observations of their own group only: through the minima and ranges,
each network also depends on the covariates of the other group.

With `rescale = FALSE`, **no step uses data from both groups**: `mu0`
and `mu1` are each fitted on the observations of their own group only,
and `tau0` and `tau1` each on the observations of their own group and on
the fitted response network of the other group only. This is the
data-separation part of the paper's Assumption "Optimization". (The
other part of that assumption, that each network nearly minimises its
squared loss, concerns the training and is not something a setting can
ensure.) Use `rescale = FALSE` when the covariates already lie in \\\[0,
1\]\\.

## References

Künzel, S. R., Sekhon, J. S., Bickel, P. J. and Yu, B. (2019).
Metalearners for estimating heterogeneous treatment effects using
machine learning. *Proceedings of the National Academy of Sciences*,
116(10), 4156–4165.
[doi:10.1073/pnas.1804597116](https://doi.org/10.1073/pnas.1804597116)

## See also

[`predict.xlearner()`](https://fangzhou-xie.github.io/relunn/reference/predict.xlearner.md)
for the estimated CATE at new covariate values,
[`relunn()`](https://fangzhou-xie.github.io/relunn/reference/relunn.md)
for the networks.

## Examples

``` r
if (FALSE) { # torch::torch_is_installed()
set.seed(1)
n <- 400
x <- matrix(runif(n * 2), n, 2)
w <- rbinom(n, 1, 0.5)
# The treatment effect at x is 2 * x[2] - 1.
y <- sin(2 * pi * x[, 1]) + w * (2 * x[, 2] - 1) + rnorm(n, sd = 0.25)
# 50 steps keep the example fast; the default is 4000.
fit <- xlearner(x, y, w, steps = 50, seed = 1)
fit
predict(fit, x[1:5, ])

# The formula interface: outcome ~ covariates | treatment.
df <- data.frame(y = y, x1 = x[, 1], x2 = x[, 2], treat = w)
fit <- xlearner(y ~ x1 + x2 | treat, data = df, steps = 50, seed = 1)
fit
# New data need the covariates only, neither the outcome nor the treatment.
predict(fit, df[1:5, c("x1", "x2")])
}
```
