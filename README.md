
<!-- README.md is generated from README.Rmd. Please edit that file -->

# relunn

<!-- badges: start -->

[![](https://img.shields.io/badge/lifecycle-stable-brightgreen.svg)](https://lifecycle.r-lib.org/articles/stages.html#stable)
[![](https://www.r-pkg.org/badges/version/relunn?color=green)](https://cran.r-project.org/package=relunn)
[![](http://cranlogs.r-pkg.org/badges/grand-total/relunn?color=green)](https://cran.r-project.org/package=relunn)
[![CRAN
checks](https://badges.cranchecks.info/summary/relunn.svg)](https://cran.r-project.org/web/checks/check_results_relunn.html)
[![R build
status](https://github.com/fangzhou-xie/relunn/workflows/R-CMD-check/badge.svg)](https://github.com/fangzhou-xie/relunn/actions)
<!-- badges: end -->

The goal of relunn is to use ReLU neural networks to estimate unknown
regression function from observed data, and Conditional Average
Treatment Effects (CATE) from observed data using X-Learner with ReLU
neural networks.

## Installation

You can install the development version of relunn from
[GitHub](https://github.com/) with:

``` r
# install.packages("pak")
pak::pak("fangzhou-xie/relunn")
```

This package relies on the [torch](https://torch.mlverse.org/) package
for building and training neural networks. By default the `torch`
package will use CPU for computations. If you have a compatible GPU
(e.g. NVIDIA CUDA-enabled GPU), you can install the `cudatoolkit`
package before installing the `torch` package to enable GPU
acceleration. For example, as shown in the [torch installation
guide](https://torch.mlverse.org/docs/articles/installation.html?q=cuda12.8#cudatoolkit),
you can install the `cudatoolkit` package before installing the `torch`
package. After that, you can install the `relunn` package as shown
above.

## Example

The examples below use simulated data, so that the estimates can be
compared with the truth. With the default settings, fitting one network
takes about half a minute on a CPU.

### Regression with a ReLU network

`relunn()` fits a deep ReLU network by least squares. The depth and the
width of the network follow the sample size, and `predict()` evaluates
the fitted network at new covariate values.

``` r
library(relunn)

# Simulate 1000 observations with two covariates.
set.seed(1)
n <- 1000
x <- matrix(runif(n * 2), n, 2)
# The true regression function, which is nonlinear in both covariates.
f <- function(x) sin(2 * pi * x[, 1]) + x[, 2]^2
y <- f(x) + rnorm(n, sd = 0.5)

# Fit the network. `seed` makes the fit reproducible: it sets the random seed
# of torch, which set.seed() does not control.
fit <- relunn(x, y, seed = 1)
fit
#> ReLU network fitted by least squares
#>   observations (n):              1000
#>   covariates (d):                2
#>   depth (hidden layers):         10
#>   width (units per layer):       16
#>   parameters, each in [-1, 1]:   2512
#>   dropout rate (training only):  0.05
#>   bound on predictions:          Inf

# Predict at 500 new points and compare with the true regression function.
x_new <- matrix(runif(500 * 2), 500, 2)
y_hat <- predict(fit, x_new)
head(cbind(prediction = y_hat, truth = f(x_new)))
#>       prediction      truth
#> [1,]  0.03069413  0.2215640
#> [2,] -0.07631640  0.1117164
#> [3,] -0.47669925 -0.2581920
#> [4,]  1.03835642  1.1742837
#> [5,] -0.53031906 -0.7878056
#> [6,] -0.75807764 -0.8454475
# Root mean squared error of the predictions.
sqrt(mean((y_hat - f(x_new))^2))
#> [1] 0.2343614
```

### Formula interface

`relunn()` also takes a formula and a data frame, as `lm()` does. A
factor on the right-hand side becomes 0/1 dummy columns, and a
transformation such as `log(x1 + 1)` is computed again at prediction.

``` r
# The same data as a data frame, with a factor `g` that shifts the outcome:
# level "b" adds 0.5 and level "c" subtracts 0.5.
df <- data.frame(y = y, x1 = x[, 1], x2 = x[, 2])
df$g <- factor(sample(c("a", "b", "c"), n, replace = TRUE))
df$y <- df$y + 0.5 * (df$g == "b") - 0.5 * (df$g == "c")

# `g` has three levels and becomes two dummy columns, so the network has four
# covariates.
fit <- relunn(y ~ x1 + x2 + g, data = df, seed = 1)
fit
#> ReLU network fitted by least squares
#>   observations (n):              1000
#>   covariates (d):                4
#>   depth (hidden layers):         10
#>   width (units per layer):       16
#>   parameters, each in [-1, 1]:   2544
#>   dropout rate (training only):  0.05
#>   bound on predictions:          Inf

# New data are a data frame with the covariates only; the outcome is not
# needed. The true values at these three points are 1.25, 1.75 and -1.25.
new_df <- data.frame(x1 = c(0.25, 0.25, 0.75), x2 = 0.5, g = c("a", "b", "c"))
predict(fit, new_df)
#> [1]  1.020733  1.424248 -1.300510
```

### Conditional average treatment effects with the X-learner

`xlearner()` estimates the CATE with the X-learner of Künzel et
al. (2019), using one ReLU network for each of its four regressions. The
formula has the form `outcome ~ covariates | treatment`; the matrix
interface is `xlearner(x, y, w)`, with `w` the treatment indicator.

``` r
# Simulate a randomised experiment with 2000 units.
set.seed(2)
n <- 2000
df <- data.frame(x1 = runif(n), x2 = runif(n))
# Treatment indicator: 1 = treated, 0 = control.
df$treat <- rbinom(n, 1, 0.5)
# The true treatment effect depends on the second covariate only.
tau <- function(d) 2 * d$x2 - 1
df$y <- sin(2 * pi * df$x1) + df$treat * tau(df) + rnorm(n, sd = 0.25)

# Fit the four networks: two response functions (mu0, mu1) and two CATE
# networks (tau0, tau1).
cate <- xlearner(y ~ x1 + x2 | treat, data = df, seed = 1)
cate
#> X-learner with ReLU networks
#>   control group (n0):  975
#>   treated group (n1):  1025
#>   covariates (d):      2
#>   networks:
#>     mu0   fitted on the control group: depth 10, width 16, bound Inf
#>     mu1   fitted on the treated group: depth 11, width 17, bound Inf
#>     tau0  fitted on the control group: depth 10, width 16, bound Inf
#>     tau1  fitted on the treated group: depth 11, width 17, bound Inf
#>   omega (weight of tau0; tau1 gets 1 - omega):  0.5

# Estimated treatment effects at 500 new points, next to the true ones. New
# data need neither the outcome nor the treatment.
new_df <- data.frame(x1 = runif(500), x2 = runif(500))
tau_hat <- predict(cate, new_df)
head(cbind(estimate = tau_hat, truth = tau(new_df)))
#>        estimate      truth
#> [1,] -0.5968910 -0.6969108
#> [2,]  0.1570214  0.1452504
#> [3,] -0.6583382 -0.7971214
#> [4,] -0.5159352 -0.6774296
#> [5,]  0.2637977  0.2676231
#> [6,]  0.2850624  0.3096906
# Root mean squared error of the estimated treatment effects.
sqrt(mean((tau_hat - tau(new_df))^2))
#> [1] 0.152314
```

The estimate is the weighted average of the two CATE networks,
`omega * tau0 + (1 - omega) * tau1`. The weight `omega` is 0.5 by
default; it can also be a function of the covariates, for example an
estimate of the propensity score.

### Network architecture and training settings

By default, for a sample of size `n`, the depth is `ceiling(log2(n))`
and the width is `ceiling(n^a)` with `a = 0.4`. `relunn_architecture()`
returns the depth and the width for a given sample size:

``` r
# str() prints the two elements of the list on one line each.
str(relunn_architecture(1000))
#> List of 2
#>  $ depth: int 10
#>  $ width: int 16
# A smaller exponent gives a narrower network.
str(relunn_architecture(1000, a = 0.3))
#> List of 2
#>  $ depth: int 10
#>  $ width: int 8
```

The architecture and the training can be set by hand. `xlearner()`
passes these settings to each of its four networks.

``` r
# Three hidden layers of 32 units, trained for 1000 steps (the default is 4000).
fit <- relunn(x, y, depth = 3, width = 32, steps = 1000)

# Truncate the predictions to [-2, 2].
fit <- relunn(x, y, bound = 2)

# Train on a GPU (see the installation notes above).
fit <- relunn(x, y, device = "cuda")

# The same settings for the four networks of the X-learner.
cate <- xlearner(y ~ x1 + x2 | treat, data = df, steps = 1000, device = "cuda")
```

The networks have parameters in `[-1, 1]` and no output shift, so
outcomes on a large scale should be rescaled to be of order 1 before
fitting; see `?relunn` for the details.
