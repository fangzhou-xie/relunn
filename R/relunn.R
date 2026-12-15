#' Network architecture as a function of the sample size
#'
#' Returns the depth and width of the ReLU network that the paper this package
#' accompanies suggests for a sample of size `n`. The rule is the example given
#' right after Assumption "Network Architecture" in that paper:
#' the depth (number of hidden layers) is \eqn{L_n = \lceil \log_2 n \rceil}
#' and every hidden layer has width \eqn{p_n = \lceil n^a \rceil}.
#' The depth is at least 1: at `n = 1` the rule would give 0, a network
#' without a hidden layer, and 1 is returned instead.
#' A tiny tolerance guards the width against floating-point error at exact
#' powers, so that, for example, `n = 1024` with `a = 0.4` gives 16 and not 17.
#'
#' The paper's example holds for any `a` in (0, 1) because it also restricts
#' the number of nonzero parameters to \eqn{s_n = \lceil n^a \log n \rceil}.
#' The networks of this package are dense: [relunn()] places no such
#' restriction, so every parameter of the fully connected network is active,
#' and their number is of order \eqn{L_n n^{2a}}. Condition (iv) of the
#' assumption, the condition on the number of parameters,
#' \eqn{s_n L_n \log n / n \to 0}, then becomes
#' \eqn{n^{2a - 1} (\log n)^3 \to 0}. **For a dense network this condition
#' holds when `a < 1/2`**; the default `a = 0.4` satisfies it. A value of
#' `a` of 1/2 or more is accepted and gives a wider network, but the
#' condition then fails and the paper's result does not cover that network.
#'
#' The rule is only a default. A value given for `depth` or `width` is returned
#' in place of the rule's value, and the one left as `NULL` still follows the
#' rule. The statements above about the paper's assumption are about the rule,
#' not about values set by the user.
#'
#' @param n Sample size: a single whole number, at least 1. Both `500` and
#'   `500L` are accepted; a value with a fractional part, such as `2.5`, is an
#'   error.
#' @param a Exponent of the width: a single number strictly between 0 and 1.
#'   The paper's condition on the number of parameters holds for a dense
#'   network when `a` is below 1/2; a larger value is accepted and gives a
#'   wider network that the paper's result does not cover (see Details).
#' @param depth Number of hidden layers. `NULL` (the default) uses the rule;
#'   otherwise a single whole number, at least 1.
#' @param width Number of units in each hidden layer. `NULL` (the default) uses
#'   the rule; otherwise a single whole number, at least 1.
#'
#' @return A list with two integer elements: `depth`, the number of hidden
#'   layers, and `width`, the number of units in each hidden layer.
#'
#' @examples
#' relunn_architecture(10000)
#' relunn_architecture(1000, a = 0.3)
#' # Set the depth and the width by hand instead of using the rule.
#' relunn_architecture(10000, depth = 3, width = 64)
#' # Set only the depth; the width still follows the rule.
#' relunn_architecture(10000, depth = 3)
#'
#' @export
relunn_architecture <- function(n, a = 0.4, depth = NULL, width = NULL) {
  # n and a are checked first, and always, even when both depth and width are
  # given and the rule is not used: a wrong n or a is a mistake in the call
  # either way.
  # n must be one whole number, at least 1 (a sample size is a count).
  check_whole_number(n, "n")
  # a must be one number strictly inside (0, 1), the range of the paper's
  # example. The endpoints are excluded: a = 0 gives width 1 for every n, so
  # the width does not grow, and a = 1 gives width n.
  if (!is.numeric(a) || length(a) != 1L || is.na(a) || a <= 0 || a >= 1) {
    stop("`a` must be a single number strictly between 0 and 1.", call. = FALSE)
  }

  if (is.null(depth)) {
    # No depth given: use the rule, L_n = ceiling(log2(n)). For n = 1 this is
    # 0, which would be a network with no hidden layer, so the depth is at
    # least 1.
    depth <- max(1L, as.integer(ceiling(log2(n))))
  } else {
    # Depth given by the user: check it and store it as an integer, so that
    # the result has the same type whether or not the rule was used.
    check_whole_number(depth, "depth")
    depth <- as.integer(depth)
  }

  if (is.null(width)) {
    # No width given: use the rule, p_n = ceiling(n^a), the same for every
    # hidden layer.
    # n^a is first shrunk by the relative amount 1e-12, because floating point
    # can return an exact power slightly above itself: 1024^0.4 is 16 exactly,
    # but R returns 16.000000000000004 and a plain ceiling() would give 17.
    # The factor removes that noise (which is of relative size 1e-16) and
    # changes no other value for realistic n: it could only matter if n^a lay
    # within 1e-12 (relative) above a whole number without being equal to it.
    width <- as.integer(ceiling(n^a * (1 - 1e-12)))
  } else {
    # Width given by the user: same treatment as a depth given by the user.
    check_whole_number(width, "width")
    width <- as.integer(width)
  }

  list(depth = depth, width = width)
}

# Stop with an error unless `x` is one whole number of at least 1.
#
# Internal helper, not exported. The same check applies to several arguments,
# which is why it is a function: n, depth and width in relunn_architecture(),
# steps, batch_size and seed in relunn(), and seed in xlearner(). `name` is
# the argument's name as a string; it is used only to start the error message,
# for example "`depth` must be ...".
# The value may be stored as a double or as an integer: 500 and 500L both
# pass, 2.5 does not. Nothing is returned; the function is called for the
# error alone.
check_whole_number <- function(x, name) {
  # The conditions are tested from left to right and `||` stops at the first
  # TRUE, so the later ones only see a value the earlier ones accepted:
  #   !is.numeric(x)   not a number at all (a character string, a logical NA)
  #   length(x) != 1L  a vector of several numbers, or an empty one
  #   !is.finite(x)    NA, NaN, Inf or -Inf
  #   x < 1            zero or negative
  #   x != round(x)    has a fractional part, such as 2.5
  if (!is.numeric(x) || length(x) != 1L || !is.finite(x) || x < 1 ||
        x != round(x)) {
    stop(
      sprintf("`%s` must be a single whole number, at least 1.", name),
      call. = FALSE
    )
  }
}

# Stop with an error unless `y` is a valid vector of outcomes for `n` rows.
#
# Internal helper, not exported. It is used for `y` in relunn() and in
# xlearner(), which is why it is a function. xlearner() needs it as well,
# although each of its four fits goes through relunn(): a fit only sees the
# outcomes of one treatment group, so a missing value in the other group
# would otherwise be reported after a network has already been trained.
# `n` is the number of rows of the covariates. The outcomes must be numbers,
# all finite, and there must be one for each row. Nothing is returned (and
# `y` is not converted); the function is called for the error alone.
check_outcome <- function(y, n) {
  # is.finite() is FALSE for NA, NaN, Inf and -Inf.
  if (!is.numeric(y) || !all(is.finite(y))) {
    stop("`y` must be numeric, without NA, NaN or infinite values.",
         call. = FALSE)
  }
  if (length(y) != n) {
    stop(
      sprintf("`y` must have one value per row of `x` (%d rows, %d values).",
              n, length(y)),
      call. = FALSE
    )
  }
}

#' Fit a deep ReLU network by least squares
#'
#' Fits a fully connected (dense) ReLU network to the outcomes `y` given the
#' covariates `x`, by minimising the mean squared error with Adam on random
#' batches. The depth and the width follow the sample size through
#' [relunn_architecture()] unless they are set by hand.
#'
#' @section The fitted network:
#' The fitted network is in the class of networks of the paper this package
#' accompanies, which is the class of Schmidt-Hieber (2020):
#' \deqn{f(x) = W_L \sigma(W_{L-1} \cdots \sigma(W_0 x - v_1) \cdots - v_L),}
#' where \eqn{\sigma} is the ReLU function, \eqn{L} is the depth, and each
#' hidden layer has the same width. Two restrictions of that class hold for
#' every fit:
#' * **every parameter lies in \eqn{[-1, 1]}**: after each training step, all
#'   entries of the matrices \eqn{W_j} and of the shift vectors \eqn{v_j} are
#'   put back into that interval;
#' * **there is no output shift**: nothing is added after the last matrix
#'   \eqn{W_L}.
#'
#' The paper's class has one more restriction, which is treated differently:
#' a bound \eqn{F} on the function itself, \eqn{|f(x)| \le F} for every
#' \eqn{x} in \eqn{[0, 1]^d}. The argument `bound` plays the role of
#' \eqn{F}, but **the bound is not a constraint during training**. The
#' network is trained without it, and [`predict()`][predict.relunn] then
#' truncates the network's values to `[-bound, bound]`. The truncated
#' function respects the bound, but it is in general not itself a network of
#' the same architecture, and so in general not a member of the paper's class
#' with the bound \eqn{F}; what the statements above describe is the network
#' before truncation. With the default `bound = Inf`, no bound is imposed.
#'
#' The network is dense: no parameter is forced to zero, so the number of
#' nonzero parameters is the total number of parameters. See
#' [relunn_architecture()] for what this means for the exponent `a`.
#'
#' @section Scale of the outcomes:
#' Because every parameter is bounded by 1 and there is no output shift, the
#' network cannot easily produce large values or a large constant level.
#' `relunn()` uses `y` as it is: it never centres or rescales the outcomes.
#' **Outcomes on a large scale should therefore be rescaled by the user before
#' fitting**, for example by subtracting a constant and dividing by another so
#' that they are of order 1; the predictions are then transformed back by
#' hand.
#'
#' @section Defaults:
#' The defaults (`steps`, `batch_size`, `lr`, and the architecture rule with
#' `a = 0.4`) were checked for sample sizes of about 500 and above: on
#' simulated data, at the default dropout rate, with samples of 500 and of
#' 2,000 observations. They are starting values and were not tuned. For a much
#' smaller sample, expect a weaker fit.
#'
#' @param x Covariates: a numeric matrix with one row per observation, a
#'   numeric vector (read as a single covariate), or a data frame whose
#'   columns are all numeric. Missing and infinite values are an error.
#' @param y Outcomes: a numeric vector with one value per row of `x`. Missing
#'   and infinite values are an error. See the section on the scale of the
#'   outcomes.
#' @param depth,width Number of hidden layers, and number of units in each
#'   hidden layer. `NULL` (the default) uses the rule of
#'   [relunn_architecture()] at the sample size `nrow(x)`; otherwise a single
#'   whole number, at least 1.
#' @param a Exponent of the width rule, passed to [relunn_architecture()]: a
#'   single number strictly between 0 and 1. The paper's condition on the
#'   number of parameters holds when `a` is below 1/2; a larger value is
#'   accepted and gives a wider network that the paper's result does not
#'   cover.
#' @param dropout Dropout rate: a single number, at least 0 and below 1.
#'   During training only, each hidden unit is switched off (set to zero after
#'   its ReLU) with this probability at every step, independently of the
#'   others, and the units that stay on are multiplied by
#'   `1 / (1 - dropout)`, so nothing is rescaled at prediction. The fitted
#'   network that [`predict()`][predict.relunn] evaluates has all its units
#'   on. `0` turns dropout off.
#' @param bound Bound on the predictions, in the role of the paper's bound
#'   \eqn{F}: a single positive number. [`predict()`][predict.relunn]
#'   truncates its values to `[-bound, bound]`. The truncation is applied to
#'   predictions only and plays no part in training; see the section on the
#'   fitted network. The default `Inf` imposes no bound (no truncation).
#' @param rescale If `TRUE` (the default), each covariate is mapped to
#'   \eqn{[0, 1]} before fitting, by subtracting its minimum in `x` and
#'   dividing by its range in `x`. The minima and ranges are stored and
#'   [`predict()`][predict.relunn] applies the same map to new data. A covariate
#'   that is constant in `x` is only shifted (to zero), not divided. Use
#'   `FALSE` when the covariates already lie in \eqn{[0, 1]}.
#' @param steps Number of training (Adam) steps: a single whole number, at
#'   least 1. Training length is a number of steps and not of passes through
#'   the data, so a small sample gets as many updates as a large one.
#' @param batch_size Number of observations drawn at random for each step: a
#'   single whole number, at least 1. When the sample is smaller, all
#'   observations are used at every step.
#' @param lr Learning rate (step size) of Adam: a single finite number
#'   greater than 0.
#' @param device Where the computation runs: `"cpu"` (the default), or for
#'   example `"cuda"` for a GPU.
#' @param seed `NULL` (the default) or a single whole number, at least 1,
#'   that makes the fit reproducible. **It sets torch's global random seed**
#'   (with `torch::torch_manual_seed()`), from which the initial parameters,
#'   the batches and the units that dropout switches off are drawn; that seed
#'   stays set after `relunn()` returns. R's own random number generator is
#'   neither used nor changed, so `set.seed()` does not make a fit
#'   reproducible.
#'
#' @return An object of class `"relunn"`: a list with the elements
#' * `engine`: the fitted parameters, as ordinary R matrices and vectors (the
#'   object holds no torch object, so it can be saved with [saveRDS()]);
#' * `depth`, `width`: the architecture used, as integers;
#' * `dropout`, `bound`: the values given in the call;
#' * `scaling`: a list with the minimum (`min`) and the range (`range`) of
#'   each covariate in `x`, or `NULL` when `rescale = FALSE`;
#' * `n`, `d`: the number of observations and of covariates, as integers.
#'
#' @references
#' Schmidt-Hieber, J. (2020). Nonparametric regression using deep neural
#' networks with ReLU activation function. *The Annals of Statistics*, 48(4),
#' 1875--1897. \doi{10.1214/19-AOS1875}
#'
#' @seealso [predict.relunn()] for predictions, [relunn_architecture()] for
#'   the rule behind the default depth and width.
#'
#' @examplesIf torch::torch_is_installed()
#' set.seed(1)
#' x <- matrix(runif(200 * 2), 200, 2)
#' y <- sin(2 * pi * x[, 1]) + x[, 2]^2 + rnorm(200, sd = 0.5)
#' # 50 steps keep the example fast; the default is 4000.
#' fit <- relunn(x, y, steps = 50, seed = 1)
#' fit
#' predict(fit, x[1:5, ])
#'
#' @export
relunn <- function(x, y, depth = NULL, width = NULL, a = 0.4, dropout = 0.05,
                   bound = Inf, rescale = TRUE, steps = 4000, batch_size = 256,
                   lr = 1e-3, device = "cpu", seed = NULL) {
  # All checks come first, so that a wrong argument is reported at once and
  # not after (or in the middle of) training.

  # Covariates: turn a matrix, a vector or a data frame into a numeric matrix.
  # The helper stops if x is of another kind or holds a missing or infinite
  # value.
  x <- as_covariate_matrix(x)
  n <- nrow(x)   # number of observations; nrow() returns an integer
  d <- ncol(x)   # number of covariates; also an integer
  if (n < 1L) {
    stop("`x` must have at least one row.", call. = FALSE)
  }

  # Outcomes: numbers, all finite, and one for each row of x. The helper
  # stops otherwise.
  check_outcome(y, n)

  # Depth and width. relunn_architecture() checks `a` and any depth or width
  # given by the user, applies the rule to the one(s) left as NULL, and
  # returns both as integers.
  architecture <- relunn_architecture(n, a = a, depth = depth, width = width)

  # Dropout rate: one number in [0, 1). A rate of 1 would switch every unit
  # off at every step, so it is excluded.
  if (!is.numeric(dropout) || length(dropout) != 1L || is.na(dropout) ||
        dropout < 0 || dropout >= 1) {
    stop("`dropout` must be a single number, at least 0 and below 1.",
         call. = FALSE)
  }

  # Learning rate: one finite number above 0. is.finite() is FALSE for NA, NaN,
  # Inf and -Inf. The check is needed because the engine does not make it: with
  # lr = Inf every parameter of the returned network is NaN, and no error or
  # warning says so.
  if (!is.numeric(lr) || length(lr) != 1L || !is.finite(lr) || lr <= 0) {
    stop("`lr` must be a single finite number greater than 0.", call. = FALSE)
  }

  # Number of steps and batch size: whole numbers of at least 1. The engine
  # does not check its arguments, and with zero steps it would return the
  # random initial network without ever putting its parameters into [-1, 1].
  check_whole_number(steps, "steps")
  check_whole_number(batch_size, "batch_size")

  # Bound on the predictions: one positive number; Inf (no truncation) is
  # allowed. is.na() is also TRUE for NaN.
  if (!is.numeric(bound) || length(bound) != 1L || is.na(bound) ||
        bound <= 0) {
    stop("`bound` must be a single positive number (`Inf` for no truncation).",
         call. = FALSE)
  }

  # Seed: NULL means "do not seed", so there is nothing to check; a value
  # must be a whole number of at least 1, the same check as for `steps`.
  if (!is.null(seed)) {
    check_whole_number(seed, "seed")
  }

  # Rescaling: map every covariate to [0, 1] with its own minimum and range.
  # These are kept in `scaling`, because predict() must apply the same map to
  # new data. scaling = NULL records that the covariates were used as given.
  scaling <- NULL
  if (rescale) {
    scaling <- rescale_fit(x)
    x <- rescale_apply(x, scaling)
  }

  # Train the network. The outcomes go in as they are (never centred). The
  # engine returns the fitted parameters as ordinary R matrices and vectors.
  engine <- engine_fit(
    x, y,
    depth = architecture$depth, width = architecture$width,
    dropout = dropout, steps = steps, batch_size = batch_size, lr = lr,
    device = device, seed = seed
  )

  # The fitted object. list() keeps an element that is NULL, so `scaling` is
  # always present. `bound` is stored for predict(), which does the
  # truncation; training does not use it.
  structure(
    list(
      engine = engine,
      depth = architecture$depth,
      width = architecture$width,
      dropout = dropout,
      bound = bound,
      scaling = scaling,
      n = n,
      d = d
    ),
    class = "relunn"
  )
}

#' Predictions from a fitted ReLU network
#'
#' Evaluates a network fitted by [relunn()] at new covariate values. If the
#' fit rescaled the covariates, `newdata` is first rescaled with the minima
#' and ranges of the data used for fitting (not with its own). The predictions
#' are truncated to `[-bound, bound]`, with the `bound` given to [relunn()].
#'
#' A value of `newdata` outside the range seen when fitting is not an error:
#' it is mapped outside \eqn{[0, 1]} and the network is evaluated there.
#'
#' @param object A fit returned by [relunn()].
#' @param newdata Covariates at which to predict, in one of the forms that
#'   [relunn()] accepts for `x`, with the same number of columns as the data
#'   used for fitting and in the same order. Columns are matched by position,
#'   not by name. A numeric vector is always read as a single covariate; to
#'   predict at one point of several covariates, pass a matrix with one row,
#'   for example `x[1, , drop = FALSE]`.
#' @param ... Not used. It is there because the generic [stats::predict()]
#'   has it.
#'
#' @return A numeric vector with one prediction per row of `newdata`.
#'
#' @examplesIf torch::torch_is_installed()
#' set.seed(1)
#' x <- matrix(runif(200 * 2), 200, 2)
#' y <- sin(2 * pi * x[, 1]) + x[, 2]^2 + rnorm(200, sd = 0.5)
#' fit <- relunn(x, y, bound = 2, steps = 50, seed = 1)
#' x_new <- matrix(runif(10 * 2), 10, 2)
#' predict(fit, x_new)
#'
#' @export
predict.relunn <- function(object, newdata, ...) {
  # The same conversion and checks as for the covariates of relunn().
  x <- as_covariate_matrix(newdata)
  # The first weight matrix has one column per covariate used for fitting, so
  # new data with another number of columns cannot be passed through it.
  if (ncol(x) != object$d) {
    stop(
      sprintf("`newdata` has the wrong number of columns: expected %d, got %d.",
              object$d, ncol(x)),
      call. = FALSE
    )
  }
  # Apply the map estimated from the data used for fitting. `scaling` is NULL
  # when the fit was made with rescale = FALSE.
  if (!is.null(object$scaling)) {
    x <- rescale_apply(x, object$scaling)
  }
  # Evaluate the network (base R matrix algebra).
  prediction <- engine_predict(object$engine, x)
  # Truncate to [-bound, bound]: pmax() raises values below -bound to -bound,
  # pmin() lowers values above bound to bound. With bound = Inf nothing
  # changes.
  pmin(pmax(prediction, -object$bound), object$bound)
}

#' Print a fitted ReLU network
#'
#' Prints a short summary of a fit returned by [relunn()]: the number of
#' observations and of covariates, the depth and the width of the network,
#' its number of parameters, the dropout rate used in training, and the bound
#' on the predictions.
#'
#' @param x A fit returned by [relunn()].
#' @param ... Not used. It is there because the generic [print()] has it.
#'
#' @return `x`, invisibly.
#'
#' @export
print.relunn <- function(x, ...) {
  # Count the parameters from the stored matrices and vectors themselves:
  # lengths() gives the number of entries of each, and sum() adds them up.
  n_parameters <- sum(lengths(x$engine$weights)) +
    sum(lengths(x$engine$biases))
  # cat() writes plain text; "\n" ends a line. In sprintf(), %d stands for an
  # integer and %s for text; format() turns a number such as 0.05 or Inf into
  # text the way R prints it.
  cat("ReLU network fitted by least squares\n")
  cat(sprintf("  observations (n):              %d\n", x$n))
  cat(sprintf("  covariates (d):                %d\n", x$d))
  cat(sprintf("  depth (hidden layers):         %d\n", x$depth))
  cat(sprintf("  width (units per layer):       %d\n", x$width))
  cat(sprintf("  parameters, each in [-1, 1]:   %d\n", n_parameters))
  cat(sprintf("  dropout rate (training only):  %s\n", format(x$dropout)))
  cat(sprintf("  bound on predictions:          %s\n", format(x$bound)))
  # A print method returns its argument invisibly, so that `fit` typed at the
  # console prints once and print(fit) can still be used inside other code.
  invisible(x)
}

# Turn covariates into a numeric matrix, or stop with an error.
#
# Internal helper, not exported. It is used for `x` in relunn() and in
# xlearner(), and for `newdata` in predict.relunn() and in predict.xlearner().
# Because it serves arguments with different names, its error messages say
# "the covariates" and do not name an argument.
#
# Accepted:
#   a numeric matrix                    returned as it is;
#   a numeric vector                    read as one covariate: a matrix with
#                                       one column;
#   a data frame of numeric columns     converted with as.matrix().
# Anything else is an error, and so is any NA, NaN, Inf or -Inf, and a matrix
# or data frame without columns.
as_covariate_matrix <- function(x) {
  if (is.data.frame(x)) {
    # A data frame is a list of columns. vapply(x, is.numeric, logical(1))
    # asks of every column whether it is numeric and returns one TRUE or
    # FALSE per column. Without this check, as.matrix() would silently turn a
    # data frame with a text column into a matrix of text.
    if (!all(vapply(x, is.numeric, logical(1)))) {
      stop("The covariates are a data frame with a column that is not numeric.",
           call. = FALSE)
    }
    x <- as.matrix(x)
  } else if (is.numeric(x) && is.null(dim(x))) {
    # A plain vector has no dimensions: make it a matrix with one column.
    x <- matrix(x, ncol = 1L)
  }
  # Whatever came in must be a numeric matrix by now. This rejects, for
  # example, a character matrix, a list and an array with three dimensions.
  if (!is.matrix(x) || !is.numeric(x)) {
    # stop() joins its pieces of text into one message.
    stop("The covariates must be a numeric matrix, a numeric vector or a ",
         "data frame of numeric columns.", call. = FALSE)
  }
  if (ncol(x) < 1L) {
    stop("The covariates must have at least one column.", call. = FALSE)
  }
  # is.finite() is FALSE for NA, NaN, Inf and -Inf.
  if (!all(is.finite(x))) {
    stop("The covariates must not contain NA, NaN or infinite values.",
         call. = FALSE)
  }
  x
}

# Compute the minimum and the range of every column of `x`.
#
# Internal helper, not exported. `x` is a numeric matrix. The result,
# list(min = , range = ), has one entry per column in each element; it is
# what rescale_apply() needs to map the columns of `x` to [0, 1].
rescale_fit <- function(x) {
  # apply(x, 2L, f) calls f on each column of x (2 = columns) and returns the
  # results as one vector.
  x_min <- apply(x, 2L, min)
  x_range <- apply(x, 2L, max) - x_min
  # A constant column has range 0, and dividing by it would give 0 / 0 = NaN.
  # Its range is replaced by 1, so that the column is only shifted: it
  # becomes 0 everywhere.
  x_range[x_range == 0] <- 1
  list(min = x_min, range = x_range)
}

# Map the columns of `x` with a stored scaling: (x - min) / range.
#
# Internal helper, not exported. `x` is a numeric matrix and `scaling` a
# result of rescale_fit(), computed either from `x` itself (when fitting) or
# from other data with the same columns (when predicting). In the first case
# every column of the result has minimum 0 and, unless it is constant,
# maximum 1.
rescale_apply <- function(x, scaling) {
  # sweep(x, 2L, s, "-") subtracts s[k] from column k of x; the outer sweep
  # then divides column k by scaling$range[k].
  sweep(sweep(x, 2L, scaling$min, "-"), 2L, scaling$range, "/")
}
