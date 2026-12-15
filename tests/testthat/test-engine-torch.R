test_that("engine_predict computes the network from stored matrices", {
  # One hidden layer of width 2: f(x) = relu(x - 0.5) + relu(-x), no output shift.
  engine <- structure(
    list(weights = list(matrix(c(1, -1), 2, 1), matrix(c(1, 1), 1, 2)),
         biases  = list(c(-0.5, 0))),
    class = "relunn_engine")
  expect_equal(engine_predict(engine, matrix(c(-2, 0.25, 2), 3, 1)), c(2, 0, 1.5))
})

make_data <- function(n = 200, d = 3) {
  set.seed(1)
  list(x = matrix(runif(n * d), n, d), y = rnorm(n))
}

test_that("engine_fit returns plain matrices of the stated shapes", {
  skip_if_no_torch()
  dat <- make_data()
  engine <- engine_fit(dat$x, dat$y, depth = 4, width = 6, steps = 30, seed = 1)
  expect_s3_class(engine, "relunn_engine")
  expect_equal(lapply(engine$weights, dim),
               list(c(6L, 3L), c(6L, 6L), c(6L, 6L), c(6L, 6L), c(1L, 6L)))
  expect_equal(lengths(engine$biases), c(6L, 6L, 6L, 6L))
  expect_true(all(vapply(c(engine$weights, engine$biases), is.double, logical(1))))
  expect_length(engine_predict(engine, dat$x), 200)
})

test_that("parameters are clamped to [-1, 1]", {
  skip_if_no_torch()
  dat <- make_data()
  # A large learning rate pushes parameters past 1 unless the clamp works.
  engine <- engine_fit(dat$x, dat$y, depth = 4, width = 6, steps = 30, lr = 0.5, seed = 1)
  par <- unlist(c(engine$weights, engine$biases))
  expect_true(all(abs(par) <= 1))
  expect_true(any(abs(par) == 1))
})

test_that("dropout changes training but not the form of the fitted network", {
  skip_if_no_torch()
  dat <- make_data()
  fit_with <- function(rate) engine_fit(dat$x, dat$y, depth = 4, width = 6,
                                        dropout = rate, steps = 30, seed = 1)
  plain <- fit_with(0)
  dropped <- fit_with(0.2)
  expect_equal(lapply(dropped$weights, dim), lapply(plain$weights, dim))
  expect_true(all(abs(unlist(c(dropped$weights, dropped$biases))) <= 1))
  expect_false(identical(dropped$weights, plain$weights))
  expect_identical(fit_with(0.2), dropped)        # the seed reproduces a dropout fit too
})

test_that("a trained engine predicts better than a constant", {
  skip_if_no_torch()
  set.seed(1)
  x <- matrix(runif(300 * 2), 300, 2)
  y <- x[, 1] - x[, 2] + rnorm(300, sd = 0.1)
  engine <- engine_fit(x, y, depth = 3, width = 8, steps = 500, lr = 0.01, seed = 1)
  # Ties engine_predict() to the trained weights: a wrong layer order or bias sign cannot fit.
  expect_lt(mean((engine_predict(engine, x) - y)^2), 0.5 * var(y))
})

test_that("seed alone reproduces a fit", {
  skip_if_no_torch()
  dat <- make_data()
  fit_once <- function(seed) engine_predict(
    engine_fit(dat$x, dat$y, depth = 4, width = 6, steps = 30, seed = seed), dat$x)
  first <- fit_once(1)
  set.seed(99)   # R's own generator must not affect the fit
  expect_identical(fit_once(1), first)
  expect_false(identical(fit_once(2), first))
})

test_that("a seed is the same whole number as a double and as an integer", {
  skip_if_no_torch()
  dat <- make_data()
  fit_once <- function(seed) engine_fit(dat$x, dat$y, depth = 2, width = 3, steps = 5, seed = seed)
  # R writes the double 1e5 as "1e+05". If the seed reached torch in that form,
  # torch would read it as 1: the fit would equal the fit with seed 1 and differ
  # from the fit with the integer seed 100000L.
  large <- fit_once(1e5)
  expect_identical(large, fit_once(100000L))
  expect_false(identical(large, fit_once(1)))
})

test_that("a group smaller than the batch size can be fitted", {
  skip_if_no_torch()
  dat <- make_data(n = 10)
  expect_no_error(engine_fit(dat$x, dat$y, depth = 2, width = 3, steps = 5, seed = 1))
})
