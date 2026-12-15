make_data <- function(n0 = 200, n1 = 100, d = 2) {
  set.seed(1)
  n <- n0 + n1
  list(x = matrix(runif(n * d), n, d), y = rnorm(n), w = rep(c(0, 1), c(n0, n1)))
}

test_that("four networks are fitted, each sized by its own group", {
  skip_if_no_torch()
  dat <- make_data()
  fit <- xlearner(dat$x, dat$y, dat$w, bound = 1, steps = 20, seed = 1)
  expect_s3_class(fit, "xlearner")
  expect_identical(c(fit$n0, fit$n1, fit$d), c(200L, 100L, 2L))
  for (part in c("mu0", "mu1", "tau0", "tau1")) expect_s3_class(fit[[part]], "relunn")
  expect_identical(c(fit$mu0$depth, fit$tau0$depth), c(8L, 8L))   # ceiling(log2(200))
  expect_identical(c(fit$mu1$depth, fit$tau1$depth), c(7L, 7L))   # ceiling(log2(100))
  expect_identical(c(fit$mu0$bound, fit$mu1$bound, fit$tau0$bound, fit$tau1$bound), c(1, 1, 2, 2))
  expect_length(predict(fit, dat$x[1:5, ]), 5)
  # One line per network, naming the group it was fitted on. The patterns include
  # "fitted on", so the omega line (which also contains "tau0" and "tau1") cannot match.
  expect_output(print(fit), "mu0 +fitted on the control group")
  expect_output(print(fit), "mu1 +fitted on the treated group")
  expect_output(print(fit), "tau0 +fitted on the control group")
  expect_output(print(fit), "tau1 +fitted on the treated group")
})

test_that("xlearner() equals four relunn() fits on the right data", {
  skip_if_no_torch()
  dat <- make_data()
  fit <- xlearner(dat$x, dat$y, dat$w, rescale = FALSE, bound = 1,
                  depth = 3, width = 5, steps = 20, seed = 1)
  # The same four networks built by hand. This pins down, exactly, which rows each
  # network is fitted on, which response network and which sign each imputed effect
  # uses, the bound of each network (bound for mu, 2 * bound for tau) and its seed
  # (seed, seed + 1, seed + 2, seed + 3).
  x0 <- dat$x[dat$w == 0, ]; y0 <- dat$y[dat$w == 0]   # control rows
  x1 <- dat$x[dat$w == 1, ]; y1 <- dat$y[dat$w == 1]   # treated rows
  fit_by_hand <- function(x, y, bound, seed) relunn(x, y, bound = bound, rescale = FALSE,
                                                    depth = 3, width = 5, steps = 20, seed = seed)
  mu0 <- fit_by_hand(x0, y0, bound = 1, seed = 1)
  mu1 <- fit_by_hand(x1, y1, bound = 1, seed = 2)
  # Imputed effects, "treated minus control" in both groups.
  tau0 <- fit_by_hand(x0, predict(mu1, x0) - y0, bound = 2, seed = 3)
  tau1 <- fit_by_hand(x1, y1 - predict(mu0, x1), bound = 2, seed = 4)
  expect_identical(fit$mu0, mu0)
  expect_identical(fit$mu1, mu1)
  expect_identical(fit$tau0, tau0)
  expect_identical(fit$tau1, tau1)
})

test_that("relunn() and xlearner() train without a seed", {
  skip_if_no_torch()
  # The default seed = NULL takes its own path (torch is not seeded, and xlearner()
  # passes NULL to each of its four fits); every other test that trains gives a seed.
  dat <- make_data()
  fit <- relunn(dat$x, dat$y, depth = 2, width = 3, steps = 5)
  expect_true(all(is.finite(predict(fit, dat$x))))
  fit <- xlearner(dat$x, dat$y, dat$w, depth = 2, width = 3, steps = 5)
  expect_true(all(is.finite(predict(fit, dat$x))))
})

test_that("omega weights tau0, and one minus omega weights tau1", {
  skip_if_no_torch()
  dat <- make_data()
  fit_with <- function(omega) xlearner(dat$x, dat$y, dat$w, omega = omega, rescale = FALSE,
                                       depth = 3, width = 5, steps = 20, seed = 1)
  fit <- fit_with(1)
  tau0 <- predict(fit$tau0, dat$x)
  tau1 <- predict(fit$tau1, dat$x)
  expect_equal(predict(fit, dat$x), tau0)
  expect_equal(predict(fit_with(0), dat$x), tau1)
  expect_equal(predict(fit_with(function(x) x[, 1]), dat$x),
               dat$x[, 1] * tau0 + (1 - dat$x[, 1]) * tau1)
})

test_that("rescaling uses the pooled covariate ranges", {
  skip_if_no_torch()
  dat <- make_data()
  x_wide <- 10 + 10 * dat$x
  # Put an extreme of each column in a treated row (rows 201 to 300), so that the
  # pooled ranges differ from the control group's ranges.
  x_wide[300, 1] <- 0
  x_wide[299, 2] <- 30
  fit <- xlearner(x_wide, dat$y, dat$w, depth = 3, width = 5, steps = 20, seed = 1)
  expect_equal(fit$scaling$min, apply(x_wide, 2, min))
  expect_equal(fit$scaling$range, apply(x_wide, 2, max) - apply(x_wide, 2, min))
  expect_null(fit$mu0$scaling)
  # predict() must rescale newdata with the stored pooled ranges before the networks see it.
  x_unit <- sweep(sweep(x_wide, 2, fit$scaling$min), 2, fit$scaling$range, "/")
  expect_equal(predict(fit, x_wide),
               0.5 * predict(fit$tau0, x_unit) + 0.5 * predict(fit$tau1, x_unit))
  expect_equal(predict(fit, x_wide[1:7, ]), predict(fit, x_wide)[1:7])
})

test_that("a function omega sees the covariates on their original scale", {
  skip_if_no_torch()
  dat <- make_data()
  x_wide <- 10 + 10 * dat$x
  fit <- xlearner(x_wide, dat$y, dat$w, omega = function(x) as.numeric(x[, 1] > 15),
                  depth = 3, width = 5, steps = 20, seed = 1)
  x_unit <- sweep(sweep(x_wide, 2, fit$scaling$min), 2, fit$scaling$range, "/")
  weight <- as.numeric(x_wide[, 1] > 15)
  expect_true(any(weight == 1) && any(weight == 0))
  expect_equal(predict(fit, x_wide),
               weight * predict(fit$tau0, x_unit) + (1 - weight) * predict(fit$tau1, x_unit))
})

test_that("a group of one observation and a one-row newdata work", {
  skip_if_no_torch()
  dat <- make_data(n0 = 29, n1 = 1)
  fit <- xlearner(dat$x, dat$y, dat$w, steps = 20, seed = 1)
  expect_identical(c(fit$n0, fit$n1), c(29L, 1L))
  expect_equal(predict(fit, dat$x[5, , drop = FALSE]), predict(fit, dat$x)[5])
  # The mirror case, a control group of one: without drop = FALSE in the control
  # subset of xlearner(), the single control row would become a plain vector.
  dat <- make_data(n0 = 1, n1 = 29)
  fit <- xlearner(dat$x, dat$y, dat$w, steps = 20, seed = 1)
  expect_identical(c(fit$n0, fit$n1), c(1L, 29L))
  expect_equal(predict(fit, dat$x[5, , drop = FALSE]), predict(fit, dat$x)[5])
})

test_that("treatment may be logical but must otherwise be 0 and 1", {
  skip_if_no_torch()
  dat <- make_data()
  fit_num <- xlearner(dat$x, dat$y, dat$w, depth = 3, width = 5, steps = 20, seed = 1)
  fit_lgl <- xlearner(dat$x, dat$y, dat$w == 1, depth = 3, width = 5, steps = 20, seed = 1)
  expect_identical(predict(fit_lgl, dat$x), predict(fit_num, dat$x))
  w_na <- dat$w; w_na[1] <- NA
  expect_error(xlearner(dat$x, dat$y, dat$w + 1, steps = 20), "`w` must be", fixed = TRUE)
  expect_error(xlearner(dat$x, dat$y, w_na, steps = 20), "`w` must be", fixed = TRUE)
  expect_error(xlearner(dat$x, dat$y, dat$w[-1], steps = 20), "`w` must be", fixed = TRUE)
})

test_that("an empty group gives the zero estimator with a warning", {
  dat <- make_data()
  expect_warning(fit <- xlearner(dat$x, dat$y, rep(0, 300), steps = 20),
                 "One of the two treatment groups is empty", fixed = TRUE)
  expect_identical(predict(fit, dat$x[1:4, ]), rep(0, 4))
})

test_that("omega outside [0, 1] is an error", {
  skip_if_no_torch()
  dat <- make_data()
  expect_error(xlearner(dat$x, dat$y, dat$w, omega = 1.5, steps = 20), "`omega` must be", fixed = TRUE)
  fit <- xlearner(dat$x, dat$y, dat$w, omega = function(x) rep(2, nrow(x)),
                  depth = 3, width = 5, steps = 20, seed = 1)
  expect_error(predict(fit, dat$x), "`omega` must", fixed = TRUE)
})

test_that("y, omega and seed are checked before any network is trained", {
  # Covers the checks that xlearner() makes itself, before its first fit. No network
  # is trained (the test needs no torch), so the errors must come from xlearner()
  # and not from one of its four fits.
  dat <- make_data()
  y_na <- dat$y; y_na[300] <- NA                     # a treated unit: mu0 would never see it
  expect_error(xlearner(dat$x, y_na, dat$w, steps = 20),
               "`y` must be numeric, without NA, NaN or infinite values", fixed = TRUE)
  expect_error(xlearner(dat$x, dat$y[-1], dat$w, steps = 20),
               "`y` must have one value per row of `x`", fixed = TRUE)
  expect_error(xlearner(dat$x, dat$y, as.character(dat$w), steps = 20), "`w` must be", fixed = TRUE)
  expect_error(xlearner(dat$x, dat$y, dat$w, omega = "a", steps = 20), "`omega` must be", fixed = TRUE)
  expect_error(xlearner(dat$x, dat$y, dat$w, seed = 1.5, steps = 20), "`seed` must be", fixed = TRUE)
})

test_that("a fit survives saveRDS", {
  skip_if_no_torch()
  dat <- make_data()
  fit <- xlearner(dat$x, dat$y, dat$w, depth = 3, width = 5, steps = 20, seed = 1)
  path <- tempfile(fileext = ".rds")
  saveRDS(fit, path)
  expect_identical(predict(readRDS(path), dat$x), predict(fit, dat$x))
})

test_that("the X-learner recovers a known CATE", {
  skip_if_no_torch()
  skip_on_cran()
  set.seed(1)
  n <- 1000
  tau <- function(x) 2 * x[, 2] - 1                  # variance 1/3
  x <- matrix(runif(n * 2), n, 2)
  w <- rbinom(n, 1, 0.5)
  y <- sin(2 * pi * x[, 1]) + w * tau(x) + rnorm(n, sd = 0.25)
  x_new <- matrix(runif(2000 * 2), 2000, 2)
  fit <- xlearner(x, y, w, steps = 1000, seed = 1)
  # Measured at the default dropout of 0.05 over four seeds: 0.016 to 0.023.
  # Measured with defects: one wrong sign in the imputed effects gives about 1/3, both
  # wrong about 4/3, and imputing a group with its own group's network about 0.12.
  expect_lt(mean((predict(fit, x_new) - tau(x_new))^2), 0.06)
})
