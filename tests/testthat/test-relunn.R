make_data <- function(n = 200, d = 3) {
  set.seed(1)
  list(x = matrix(runif(n * d), n, d), y = rnorm(n))
}

test_that("depth and width follow the sample size unless overridden", {
  skip_if_no_torch()
  dat <- make_data()
  fit <- relunn(dat$x, dat$y, steps = 20, seed = 1)
  expect_s3_class(fit, "relunn")
  expect_identical(c(fit$depth, fit$width, fit$n, fit$d), c(8L, 9L, 200L, 3L))
  fit <- relunn(dat$x, dat$y, depth = 3, width = 5, steps = 20, seed = 1)
  expect_identical(c(fit$depth, fit$width), c(3L, 5L))
  expect_output(print(fit), "depth")
})

test_that("predictions have the right length and respect the bound", {
  skip_if_no_torch()
  dat <- make_data()
  expect_length(predict(relunn(dat$x, dat$y, depth = 3, width = 5, steps = 20, seed = 1),
                        dat$x[1:7, ]), 7)
  # The same fit with and without a bound: the bound must bite, and the bounded
  # predictions must be the unbounded ones cut off at the bound.
  raw <- predict(relunn(dat$x, dat$y, depth = 3, width = 5, steps = 20, seed = 1), dat$x)
  cut <- predict(relunn(dat$x, dat$y, depth = 3, width = 5, bound = 0.005, steps = 20, seed = 1), dat$x)
  expect_true(any(abs(raw) > 0.005))
  expect_identical(cut, pmin(pmax(raw, -0.005), 0.005))
})

test_that("rescaling uses the training ranges and equals fitting on rescaled data", {
  skip_if_no_torch()
  dat <- make_data()
  x_wide <- 10 + 10 * dat$x                       # covariates on [10, 20]
  fit_a <- relunn(x_wide, dat$y, depth = 3, width = 5, steps = 20, seed = 1)
  expect_equal(fit_a$scaling$min, apply(x_wide, 2, min))
  x_unit <- sweep(sweep(x_wide, 2, fit_a$scaling$min), 2, fit_a$scaling$range, "/")
  fit_b <- relunn(x_unit, dat$y, depth = 3, width = 5, rescale = FALSE, steps = 20, seed = 1)
  expect_null(fit_b$scaling)
  expect_equal(predict(fit_a, x_wide), predict(fit_b, x_unit))
  # A subset must be rescaled with the training ranges, not with its own.
  expect_equal(predict(fit_a, x_wide[1:7, ]), predict(fit_a, x_wide)[1:7])
})

test_that("a constant covariate gives finite predictions", {
  skip_if_no_torch()
  dat <- make_data()
  dat$x[, 2] <- 3
  fit <- relunn(dat$x, dat$y, depth = 3, width = 5, steps = 20, seed = 1)
  expect_true(all(is.finite(predict(fit, dat$x))))
})

test_that("data frames and vectors are accepted as covariates", {
  skip_if_no_torch()
  dat <- make_data()
  fit_m <- relunn(dat$x, dat$y, depth = 3, width = 5, steps = 20, seed = 1)
  fit_d <- relunn(as.data.frame(dat$x), dat$y, depth = 3, width = 5, steps = 20, seed = 1)
  expect_equal(predict(fit_d, as.data.frame(dat$x)), predict(fit_m, dat$x))
  fit_v <- relunn(dat$x[, 1], dat$y, depth = 3, width = 5, steps = 20, seed = 1)
  expect_identical(fit_v$d, 1L)
})

test_that("bad inputs are errors before training", {
  dat <- make_data()
  x_na <- dat$x; x_na[3, 1] <- NA
  y_inf <- dat$y; y_inf[5] <- Inf
  expect_error(relunn(x_na, dat$y, steps = 20),
               "must not contain NA, NaN or infinite values", fixed = TRUE)
  expect_error(relunn(dat$x, y_inf, steps = 20),
               "`y` must be numeric, without NA, NaN or infinite values", fixed = TRUE)
  expect_error(relunn(dat$x, dat$y[-1], steps = 20),
               "`y` must have one value per row of `x`", fixed = TRUE)
  expect_error(relunn(data.frame(a = letters[1:3]), 1:3, steps = 20),
               "a column that is not numeric", fixed = TRUE)
})

test_that("steps, batch_size, bound, seed, lr and an empty x are checked before training", {
  # Covers the checks in relunn() of the arguments that the engine itself does not
  # check. Every call must stop at its check, so no network is trained (and the
  # test needs no torch).
  dat <- make_data()
  expect_error(relunn(dat$x, dat$y, steps = 0), "`steps` must be", fixed = TRUE)
  expect_error(relunn(dat$x, dat$y, batch_size = 2.5), "`batch_size` must be", fixed = TRUE)
  expect_error(relunn(dat$x, dat$y, bound = 0), "`bound` must be", fixed = TRUE)
  expect_error(relunn(dat$x[0, , drop = FALSE], numeric(0)), "at least one row", fixed = TRUE)
  expect_error(relunn(dat$x, dat$y, seed = 1.5, steps = 20), "`seed` must be", fixed = TRUE)
  # The learning rate: without a check, lr = Inf trains a network whose parameters
  # are all NaN, and no message is given.
  expect_error(relunn(dat$x, dat$y, lr = Inf, steps = 20), "`lr` must be", fixed = TRUE)
  expect_error(relunn(dat$x, dat$y, lr = NA_real_, steps = 20), "`lr` must be", fixed = TRUE)
  expect_error(relunn(dat$x, dat$y, lr = 0, steps = 20), "`lr` must be", fixed = TRUE)
  expect_error(relunn(dat$x, dat$y, lr = -1, steps = 20), "`lr` must be", fixed = TRUE)
  expect_error(relunn(dat$x, dat$y, lr = "a", steps = 20), "`lr` must be", fixed = TRUE)
})

test_that("newdata with the wrong number of columns is an error", {
  skip_if_no_torch()
  dat <- make_data()
  fit <- relunn(dat$x, dat$y, depth = 3, width = 5, steps = 20, seed = 1)
  expect_error(predict(fit, dat$x[, 1:2]), "columns")
})

test_that("the dropout rate is checked and stored", {
  skip_if_no_torch()
  dat <- make_data()
  fit <- relunn(dat$x, dat$y, depth = 3, width = 5, dropout = 0.2, steps = 20, seed = 1)
  expect_identical(fit$dropout, 0.2)
  expect_true(all(is.finite(predict(fit, dat$x))))
  expect_error(relunn(dat$x, dat$y, dropout = 1, steps = 20), "`dropout` must be", fixed = TRUE)
  expect_error(relunn(dat$x, dat$y, dropout = -0.1, steps = 20), "`dropout` must be", fixed = TRUE)
})

test_that("a fit survives saveRDS", {
  skip_if_no_torch()
  dat <- make_data()
  fit <- relunn(dat$x, dat$y, depth = 3, width = 5, steps = 20, seed = 1)
  path <- tempfile(fileext = ".rds")
  saveRDS(fit, path)
  expect_identical(predict(readRDS(path), dat$x), predict(fit, dat$x))
})

test_that("the network recovers a known regression function", {
  skip_if_no_torch()
  skip_on_cran()
  set.seed(1)
  f0 <- function(x) sin(2 * pi * x[, 1]) + x[, 2]^2   # variance about 0.60
  x <- matrix(runif(500 * 5), 500, 5)
  y <- f0(x) + rnorm(500, sd = 0.5)
  x_new <- matrix(runif(2000 * 5), 2000, 5)
  fit <- relunn(x, y, steps = 1000, seed = 1)
  # Measured with the engine at the default dropout of 0.05 over five seeds: 0.049 to 0.108.
  expect_lt(mean((predict(fit, x_new) - f0(x_new))^2), 0.2)
})
