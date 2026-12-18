# The formula interface: relunn(y ~ x1 + x2, data) and
# xlearner(y ~ x1 + x2 | w, data). Most tests compare a formula fit with the
# matrix fit on the same numbers: with the same seed the two must be the same
# network, so any difference comes from how the formula was turned into data.

# A small data frame: an outcome, two covariates on [0, 1] and a 0/1 treatment
# (80 control rows, then 40 treated rows).
make_frame <- function(n0 = 80, n1 = 40) {
  set.seed(1)
  n <- n0 + n1
  data.frame(y = rnorm(n), x1 = runif(n), x2 = runif(n), w = rep(c(0, 1), c(n0, n1)))
}

# The matrix-interface fits that the formula fits are compared with. Small
# settings, as everywhere in this file.
fit_relunn <- function(x, y) relunn(x, y, depth = 3, width = 5, steps = 20, seed = 1)
fit_xlearner <- function(x, y, w, ...) xlearner(x, y, w, depth = 3, width = 5, steps = 20, seed = 1, ...)

# ---- relunn() ----------------------------------------------------------------

test_that("relunn(): a formula fit equals the matrix fit", {
  skip_if_no_torch()
  df <- make_frame()
  fit_f <- relunn(y ~ x1 + x2, data = df, depth = 3, width = 5, steps = 20, seed = 1)
  fit_m <- fit_relunn(as.matrix(df[c("x1", "x2")]), df$y)
  expect_s3_class(fit_f, "relunn")
  expect_identical(fit_f$engine, fit_m$engine)
  expect_equal(fit_f$scaling, fit_m$scaling)
  expect_identical(c(fit_f$n, fit_f$d), c(120L, 2L))
  # New data without the outcome, and with its columns in another order: the
  # columns are found by name.
  set.seed(2)
  df_new <- data.frame(x2 = runif(9), x1 = runif(9))
  expect_equal(predict(fit_f, df_new), predict(fit_m, as.matrix(df_new[c("x1", "x2")])))
  # The formula may also be given by name.
  fit_named <- relunn(formula = y ~ x1 + x2, data = df, depth = 3, width = 5, steps = 20, seed = 1)
  expect_identical(fit_named$engine, fit_m$engine)
  # A matrix fit stores nothing of the formula interface.
  expect_null(fit_m$terms)
  expect_null(fit_m$xlevels)
  expect_null(fit_m$na.action)
})

test_that("relunn(): the dot stands for all other columns, and data may be omitted", {
  skip_if_no_torch()
  df <- make_frame()[c("y", "x1", "x2")]
  fit_m <- fit_relunn(as.matrix(df[c("x1", "x2")]), df$y)
  fit_dot <- relunn(y ~ ., data = df, depth = 3, width = 5, steps = 20, seed = 1)
  expect_identical(fit_dot$d, 2L)
  expect_identical(fit_dot$engine, fit_m$engine)
  # Without `data`, the variables are found where the formula was written.
  outcome <- df$y
  u1 <- df$x1
  u2 <- df$x2
  fit_env <- relunn(outcome ~ u1 + u2, depth = 3, width = 5, steps = 20, seed = 1)
  expect_identical(fit_env$engine, fit_m$engine)
})

test_that("relunn(): a factor covariate becomes dummy columns", {
  skip_if_no_torch()
  df <- make_frame()
  df$g <- rep(c("a", "b", "c"), 40)   # a character column with three levels
  fit_f <- relunn(y ~ x1 + g, data = df, depth = 3, width = 5, steps = 20, seed = 1)
  # x1, and one 0/1 column for each level but the first ("a").
  expect_identical(fit_f$d, 3L)
  expect_identical(fit_f$xlevels, list(g = c("a", "b", "c")))
  dummies <- function(d) cbind(d$x1, as.numeric(d$g == "b"), as.numeric(d$g == "c"))
  fit_m <- fit_relunn(dummies(df), df$y)
  expect_identical(fit_f$engine, fit_m$engine)
  # New data holding only two of the three levels, given as character: the
  # dummy columns must still be those of the fit.
  df_new <- data.frame(x1 = c(0.2, 0.7, 0.4), g = c("c", "a", "c"))
  expect_equal(predict(fit_f, df_new), predict(fit_m, dummies(df_new)))
  # A level that was not seen when fitting.
  expect_error(predict(fit_f, data.frame(x1 = 0.5, g = "z")), "new level")
})

test_that("relunn(): a transformation in the formula is applied again at prediction", {
  skip_if_no_torch()
  df <- make_frame()
  fit_f <- relunn(y ~ log(x1 + 1) + x2, data = df, depth = 3, width = 5, steps = 20, seed = 1)
  fit_m <- fit_relunn(cbind(log(df$x1 + 1), df$x2), df$y)
  expect_identical(fit_f$engine, fit_m$engine)
  df_new <- data.frame(x1 = c(0.1, 0.9), x2 = c(0.5, 0.3))
  expect_equal(predict(fit_f, df_new),
               predict(fit_m, cbind(log(df_new$x1 + 1), df_new$x2)))
})

test_that("relunn(): rows with missing values are dropped, na.action and subset work", {
  skip_if_no_torch()
  df <- make_frame()
  df_na <- df
  df_na$x1[3] <- NA    # a missing covariate
  df_na$y[10] <- NA    # a missing outcome
  fit <- relunn(y ~ x1 + x2, data = df_na, depth = 3, width = 5, steps = 20, seed = 1)
  expect_identical(fit$n, 118L)
  expect_false(is.null(fit$na.action))
  expect_identical(as.vector(fit$na.action), c(3L, 10L))
  # The fit is the matrix fit on the complete rows.
  kept <- df[-c(3, 10), ]
  expect_identical(fit$engine, fit_relunn(as.matrix(kept[c("x1", "x2")]), kept$y)$engine)
  # Without a missing value nothing is recorded.
  expect_null(relunn(y ~ x1 + x2, data = df, depth = 3, width = 5, steps = 20, seed = 1)$na.action)
  # na.fail turns a missing value into an error.
  expect_error(relunn(y ~ x1 + x2, data = df_na, na.action = na.fail, steps = 20),
               "missing values")
  # subset selects rows.
  fit_subset <- relunn(y ~ x1 + x2, data = df, subset = x2 > 0.5,
                       depth = 3, width = 5, steps = 20, seed = 1)
  expect_identical(fit_subset$n, sum(df$x2 > 0.5))
})

test_that("relunn(): newdata of a formula fit must be a data frame without missing values", {
  skip_if_no_torch()
  df <- make_frame()
  fit <- relunn(y ~ x1 + x2, data = df, depth = 3, width = 5, steps = 20, seed = 1)
  expect_error(predict(fit, as.matrix(df[c("x1", "x2")])),
               "`newdata` must be a data frame", fixed = TRUE)
  expect_error(predict(fit, data.frame(x1 = c(0.5, NA), x2 = c(0.5, 0.5))),
               "must not contain NA", fixed = TRUE)
  # A variable of the formula that newdata lacks is R's own error.
  expect_error(predict(fit, data.frame(x1 = 0.5)), "x2")
})

test_that("relunn(): a formula fit made inside a function survives saveRDS", {
  skip_if_no_torch()
  df <- make_frame()
  # The formula is written inside a function that also holds a large vector
  # (800 kB). A terms object keeps the environment its formula was written
  # in; if the fit stored that environment, saveRDS() would write `large` too.
  fit_inside <- function(data) {
    large <- runif(1e5)
    relunn(y ~ x1 + x2, data = data, depth = 3, width = 5, steps = 20, seed = 1)
  }
  fit <- fit_inside(df)
  expect_identical(environment(fit$terms), globalenv())
  path <- tempfile(fileext = ".rds")
  saveRDS(fit, path)
  fit_back <- readRDS(path)
  expect_identical(fit_back, fit)
  expect_identical(predict(fit_back, df), predict(fit, df))
  expect_lt(file.size(path), 1e5)   # far below the 800 kB of `large`
})

test_that("an unused argument and a one-sided formula are errors", {
  # No network is trained: every call must stop at its check.
  df <- make_frame()
  x <- as.matrix(df[c("x1", "x2")])
  # A misspelt argument of the matrix interface, directly and through the
  # `...` of xlearner().
  expect_error(relunn(x, df$y, epochs = 5), "unused argument(s): `epochs`", fixed = TRUE)
  expect_error(xlearner(x, df$y, df$w, epochs = 5), "unused argument(s): `epochs`", fixed = TRUE)
  # The same through the formula interface, whose `...` goes to the matrix one.
  expect_error(relunn(y ~ x1 + x2, data = df, epochs = 5),
               "unused argument(s): `epochs`", fixed = TRUE)
  expect_error(xlearner(y ~ x1 + x2 | w, data = df, epochs = 5),
               "unused argument(s): `epochs`", fixed = TRUE)
  # An extra argument without a name: all thirteen arguments of relunn() are
  # given by position, and a fourteenth follows.
  expect_error(relunn(x, df$y, NULL, NULL, 0.4, 0.05, Inf, TRUE, 20, 256, 1e-3, "cpu", NULL, 7),
               "unused argument(s)", fixed = TRUE)
  # A formula without an outcome.
  expect_error(relunn(~ x1 + x2, data = df), "`formula` must", fixed = TRUE)
})

# ---- xlearner() --------------------------------------------------------------

test_that("xlearner(): a formula fit equals the matrix fit", {
  skip_if_no_torch()
  df <- make_frame()
  fit_f <- xlearner(y ~ x1 + x2 | w, data = df, depth = 3, width = 5, steps = 20, seed = 1)
  fit_m <- fit_xlearner(as.matrix(df[c("x1", "x2")]), df$y, df$w)
  expect_s3_class(fit_f, "xlearner")
  for (part in c("mu0", "mu1", "tau0", "tau1")) expect_identical(fit_f[[part]], fit_m[[part]])
  expect_equal(fit_f$scaling, fit_m$scaling)
  expect_identical(c(fit_f$n0, fit_f$n1, fit_f$d), c(80L, 40L, 2L))
  set.seed(2)
  df_new <- data.frame(x2 = runif(9), x1 = runif(9))
  expect_equal(predict(fit_f, df_new), predict(fit_m, as.matrix(df_new[c("x1", "x2")])))
  expect_null(fit_m$terms)
})

test_that("xlearner(): with a dot, the treatment is not a covariate", {
  skip_if_no_torch()
  df <- make_frame()
  fit_dot <- xlearner(y ~ . | w, data = df, depth = 3, width = 5, steps = 20, seed = 1)
  fit_m <- fit_xlearner(as.matrix(df[c("x1", "x2")]), df$y, df$w)
  expect_identical(fit_dot$d, 2L)
  for (part in c("mu0", "mu1", "tau0", "tau1")) expect_identical(fit_dot[[part]], fit_m[[part]])
  # predict() must not ask for the treatment (or the outcome) in newdata.
  df_new <- data.frame(x1 = c(0.2, 0.7), x2 = c(0.5, 0.1))
  expect_equal(predict(fit_dot, df_new), predict(fit_m, as.matrix(df_new)))
})

test_that("xlearner(): the treatment may be an expression", {
  skip_if_no_torch()
  df <- make_frame()
  df$group <- ifelse(df$w == 1, "treated", "control")   # a character column
  fit_m <- fit_xlearner(as.matrix(df[c("x1", "x2")]), df$y, df$w)
  fit_e <- xlearner(y ~ x1 + x2 | group == "treated", data = df,
                    depth = 3, width = 5, steps = 20, seed = 1)
  for (part in c("mu0", "mu1", "tau0", "tau1")) expect_identical(fit_e[[part]], fit_m[[part]])
  expect_identical(c(fit_e$n0, fit_e$n1), c(80L, 40L))
  # With a dot, every variable of the treatment expression is left out of the
  # covariates: here `group`. (`w` is dropped from the data by hand.)
  fit_dot <- xlearner(y ~ . | group == "treated", data = df[c("y", "x1", "x2", "group")],
                      depth = 3, width = 5, steps = 20, seed = 1)
  expect_identical(fit_dot$d, 2L)
})

test_that("xlearner(): a formula of the wrong form and a wrong treatment are errors", {
  # No network is trained: every call must stop at its check.
  df <- make_frame()
  expect_error(xlearner(y ~ x1 + x2, data = df), "`formula` must", fixed = TRUE)        # no bar
  expect_error(xlearner(y ~ x1 | x2 | w, data = df), "`formula` must", fixed = TRUE)    # two bars
  expect_error(xlearner(~ x1 + x2 | w, data = df), "`formula` must", fixed = TRUE)      # no outcome
  # The message shows the expected form.
  expect_error(xlearner(y ~ x1 + x2, data = df), "outcome ~ covariates | treatment", fixed = TRUE)
  # A treatment coded 1 and 2 is rejected by the check of the matrix interface.
  df$arm <- df$w + 1
  expect_error(xlearner(y ~ x1 + x2 | arm, data = df, steps = 20), "`w` must be", fixed = TRUE)
})

test_that("xlearner(): a missing treatment drops the row, and newdata needs the covariates only", {
  skip_if_no_torch()
  df <- make_frame()
  df$w[5] <- NA      # a control row
  df$x1[100] <- NA   # a treated row
  fit <- xlearner(y ~ x1 + x2 | w, data = df, depth = 3, width = 5, steps = 20, seed = 1)
  expect_identical(c(fit$n0, fit$n1), c(79L, 39L))
  expect_identical(as.vector(fit$na.action), c(5L, 100L))
  # The fit is the matrix fit on the complete rows: the row is dropped from
  # the covariates, the outcome and the treatment alike.
  kept <- df[-c(5, 100), ]
  fit_m <- fit_xlearner(as.matrix(kept[c("x1", "x2")]), kept$y, kept$w)
  expect_identical(fit$tau1, fit_m$tau1)
  expect_error(xlearner(y ~ x1 + x2 | w, data = df, na.action = na.fail, steps = 20),
               "missing values")
  # New data with neither the outcome nor the treatment.
  expect_length(predict(fit, data.frame(x1 = c(0.2, 0.7, 0.4), x2 = c(0.5, 0.1, 0.9))), 3)
  expect_error(predict(fit, cbind(0.2, 0.5)), "`newdata` must be a data frame", fixed = TRUE)
})

test_that("xlearner(): a function omega sees the formula's covariates on their original scale", {
  skip_if_no_torch()
  df <- make_frame()
  df$x1 <- 10 + 10 * df$x1                # a covariate on [10, 20]
  df$g <- rep(c("a", "b", "c"), 40)       # and one that becomes two dummy columns
  received <- NULL                        # what omega was called with
  omega <- function(x) {
    received <<- x
    as.numeric(x[, "x1"] > 15)
  }
  fit <- xlearner(y ~ x1 + g | w, data = df, omega = omega,
                  depth = 3, width = 5, steps = 20, seed = 1)
  estimate <- predict(fit, df)
  # omega got a numeric matrix: x1 as in the data (not rescaled) and the dummies.
  x_wide <- cbind(x1 = df$x1, gb = as.numeric(df$g == "b"), gc = as.numeric(df$g == "c"))
  expect_true(is.matrix(received) && is.numeric(received))
  expect_identical(colnames(received), c("x1", "gb", "gc"))
  expect_equal(unname(received), unname(x_wide))
  # The estimate is the weighted average computed by hand.
  x_unit <- sweep(sweep(x_wide, 2, fit$scaling$min), 2, fit$scaling$range, "/")
  weight <- as.numeric(df$x1 > 15)
  expect_true(any(weight == 1) && any(weight == 0))
  expect_equal(estimate,
               weight * predict(fit$tau0, x_unit) + (1 - weight) * predict(fit$tau1, x_unit))
})

# ---- fix round 1 -------------------------------------------------------------

test_that("a factor level absent from the rows used for fitting is unknown at prediction", {
  skip_if_no_torch()
  df <- make_frame()
  df$g <- factor(rep(c("a", "b", "c"), 40))
  # `subset` removes every row of level "c": the fit has no dummy column for
  # it, and predicting at "c" is an error (as in lm()), not a number.
  fit <- relunn(y ~ x1 + g, data = df, subset = g != "c", depth = 3, width = 5, steps = 20, seed = 1)
  expect_identical(fit$d, 2L)
  expect_identical(fit$xlevels, list(g = c("a", "b")))
  expect_error(predict(fit, data.frame(x1 = 0.5, g = "c")), "new level")
  # A level that the factor declares but no row has.
  df$h <- factor(rep(c("a", "b"), 60), levels = c("a", "b", "c"))
  fit <- relunn(y ~ x1 + h, data = df, depth = 3, width = 5, steps = 20, seed = 1)
  expect_identical(fit$d, 2L)
  expect_error(predict(fit, data.frame(x1 = 0.5, h = "c")), "new level")
  # The same for xlearner().
  fit <- xlearner(y ~ x1 + g | w, data = df, subset = g != "c", depth = 3, width = 5, steps = 20, seed = 1)
  expect_error(predict(fit, data.frame(x1 = 0.5, g = "c")), "new level")
})

test_that("newdata with a variable of another type than at the fit is an error", {
  skip_if_no_torch()
  df <- make_frame()
  df$k <- rep(c(1, 2), 60)                    # a number
  df$g <- factor(rep(c("a", "b"), 60))        # a factor with two levels
  fit <- relunn(y ~ x1 + k + g, data = df, depth = 3, width = 5, steps = 20, seed = 1)
  new_rows <- data.frame(x1 = c(0.5, 0.5), k = c(1, 2), g = c("b", "a"))
  # Valid: a factor of the fit may be given as character.
  expect_length(predict(fit, new_rows), 2)
  # A number at the fit, text or a factor at prediction. Without the check,
  # R would code k as a 0/1 dummy column and predict() would return numbers.
  expect_error(predict(fit, transform(new_rows, k = c("1", "2"))), "was fitted with type")
  expect_error(predict(fit, transform(new_rows, k = factor(k))), "was fitted with type")
  # A factor at the fit, a number at prediction. R also warns that the
  # variable is not a factor; the warning is silenced, the error is tested.
  expect_error(suppressWarnings(predict(fit, transform(new_rows, g = c(1, 2)))),
               "was fitted with type")
  # The same check in predict.xlearner().
  fit <- xlearner(y ~ x1 + k | w, data = df, depth = 3, width = 5, steps = 20, seed = 1)
  expect_error(predict(fit, transform(new_rows, k = c("1", "2"))), "was fitted with type")
})

test_that("y or w given alongside a formula is an error that names the argument", {
  # No network is trained: every call must stop before the fit.
  df <- make_frame()
  v <- df$y
  expect_error(relunn(y ~ x1, df, y = v), "\"y\" matched by multiple", fixed = TRUE)
  expect_error(xlearner(y ~ x1 | w, df, w = v), "\"w\" matched by multiple", fixed = TRUE)
  expect_error(xlearner(y ~ x1 | w, df, y = v), "\"y\" matched by multiple", fixed = TRUE)
})

test_that("xlearner(): a dot needs a data frame", {
  # No network is trained. A plain list is accepted as `data` by R, but the
  # dot would then include the treatment among the covariates.
  df <- make_frame()
  expect_error(xlearner(y ~ . | w, data = as.list(df), steps = 20),
               "`data` must be a data frame", fixed = TRUE)
})

test_that("a list as data works without a dot", {
  skip_if_no_torch()
  df <- make_frame()
  fit_m <- fit_xlearner(as.matrix(df[c("x1", "x2")]), df$y, df$w)
  fit_l <- xlearner(y ~ x1 + x2 | w, data = as.list(df), depth = 3, width = 5, steps = 20, seed = 1)
  expect_identical(fit_l$tau0, fit_m$tau0)
})

test_that("offset() in a formula is an error", {
  # No network is trained.
  df <- make_frame()
  expect_error(relunn(y ~ x1 + offset(x2), data = df, steps = 20),
               "`formula` must not contain `offset()`", fixed = TRUE)
  expect_error(xlearner(y ~ x1 + offset(x2) | w, data = df, steps = 20),
               "`formula` must not contain `offset()`", fixed = TRUE)
})

test_that("the coding of a factor at prediction is the coding of the fit", {
  skip_if_no_torch()
  df <- make_frame()
  df$g <- factor(rep(c("a", "b", "c"), 40))
  new_rows <- data.frame(x1 = df$x1, g = as.character(df$g))   # the fitting rows, g as text

  # 1. A factor that carries its own contrasts (sum coding: columns of 1, 0
  # and -1, not 0/1 dummies). The matrix fit is made on the model matrix that
  # R builds from that factor, without its intercept column.
  df_sum <- df
  contrasts(df_sum$g) <- contr.sum(3)
  x_sum <- model.matrix(~ x1 + g, df_sum)[, -1]
  expect_true(any(x_sum == -1))   # the coding really is not the default one
  fit_f <- relunn(y ~ x1 + g, data = df_sum, depth = 3, width = 5, steps = 20, seed = 1)
  fit_m <- fit_relunn(x_sum, df$y)
  expect_identical(fit_f$engine, fit_m$engine)
  expect_identical(fit_f$contrasts$g, contrasts(df_sum$g))
  # New data in which g is plain text must be coded with the stored contrasts.
  expect_equal(predict(fit_f, new_rows), predict(fit_m, x_sum))
  # New data in which g carries the contrasts itself: R warns that it drops
  # them (predict.lm() gives the same warning), and the stored ones are used.
  expect_warning(prediction <- predict(fit_f, df_sum), "contrasts dropped")
  expect_equal(prediction, predict(fit_m, x_sum))
  # The same in predict.xlearner().
  fit_x <- xlearner(y ~ x1 + g | w, data = df_sum, depth = 3, width = 5, steps = 20, seed = 1)
  x_unit <- sweep(sweep(x_sum, 2, fit_x$scaling$min), 2, fit_x$scaling$range, "/")
  expect_equal(predict(fit_x, new_rows),
               0.5 * predict(fit_x$tau0, x_unit) + 0.5 * predict(fit_x$tau1, x_unit))

  # 2. The session's contrasts option changes between the fit and the
  # prediction. The option is changed inside a function, and on.exit() puts
  # the old value back when that function returns, also after an error.
  predict_under_sum_contrasts <- function(fit, newdata) {
    old <- options(contrasts = c("contr.sum", "contr.poly"))
    on.exit(options(old))
    predict(fit, newdata)
  }
  fit <- relunn(y ~ x1 + g, data = df, depth = 3, width = 5, steps = 20, seed = 1)
  expect_identical(fit$contrasts, list(g = "contr.treatment"))
  expect_equal(predict_under_sum_contrasts(fit, new_rows), predict(fit, new_rows))
  expect_identical(getOption("contrasts")[["unordered"]], "contr.treatment")   # restored

  # A fit without a factor stores no contrasts, and a matrix fit has no such element.
  expect_null(relunn(y ~ x1, data = df, depth = 3, width = 5, steps = 20, seed = 1)$contrasts)
  expect_false("contrasts" %in% names(fit_m))
})

test_that("relunn() and xlearner(): subset gives the matrix fit on the selected rows", {
  skip_if_no_torch()
  df <- make_frame()
  kept <- df[df$x2 > 0.3, ]
  fit <- relunn(y ~ x1 + x2, data = df, subset = x2 > 0.3, depth = 3, width = 5, steps = 20, seed = 1)
  expect_identical(fit$engine, fit_relunn(as.matrix(kept[c("x1", "x2")]), kept$y)$engine)
  fit_f <- xlearner(y ~ x1 + x2 | w, data = df, subset = x2 > 0.3,
                    depth = 3, width = 5, steps = 20, seed = 1)
  fit_m <- fit_xlearner(as.matrix(kept[c("x1", "x2")]), kept$y, kept$w)
  for (part in c("mu0", "mu1", "tau0", "tau1")) expect_identical(fit_f[[part]], fit_m[[part]])
})

test_that("xlearner(): data may be omitted, and a fit made inside a function survives saveRDS", {
  skip_if_no_torch()
  df <- make_frame()
  fit_m <- fit_xlearner(as.matrix(df[c("x1", "x2")]), df$y, df$w)
  # All variables are local to the function in which the formula is written.
  fit_inside <- function(data) {
    large <- runif(1e5)   # 800 kB that must not be saved with the fit
    outcome <- data$y
    u1 <- data$x1
    u2 <- data$x2
    treated <- data$w == 1
    xlearner(outcome ~ u1 + u2 | treated, depth = 3, width = 5, steps = 20, seed = 1)
  }
  fit <- fit_inside(df)
  for (part in c("mu0", "mu1", "tau0", "tau1")) expect_identical(fit[[part]], fit_m[[part]])
  path <- tempfile(fileext = ".rds")
  saveRDS(fit, path)
  fit_back <- readRDS(path)
  expect_identical(fit_back, fit)
  new_rows <- data.frame(u1 = df$x1[1:5], u2 = df$x2[1:5])
  expect_identical(predict(fit_back, new_rows), predict(fit, new_rows))
  expect_lt(file.size(path), 1e5)
})
