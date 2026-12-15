#' X-learner with ReLU networks
#'
#' Estimates the conditional average treatment effect (CATE),
#' \eqn{\tau(x) = E[Y(1) - Y(0) \mid X = x]}, with the X-learner of
#' Künzel et al. (2019), using a ReLU network fitted by [relunn()] for each of
#' its four regressions. This is Algorithm 1 of the paper this package
#' accompanies. The algorithm's bound \eqn{F} corresponds to `bound`: the two
#' response networks use `bound` and the two CATE networks `2 * bound`, each
#' imposed by truncating the predictions and not as a constraint during
#' training, as described in the section on the fitted network in [relunn()].
#'
#' @section The four networks:
#' Write "control group" for the observations with `w = 0` (there are
#' \eqn{n_0} of them) and "treated group" for those with `w = 1` (\eqn{n_1}).
#' The estimator is built in three steps.
#'
#' 1. Two networks estimate the response functions:
#'    * `mu0` is fitted on the **control group**, outcomes on covariates;
#'    * `mu1` is fitted on the **treated group**, outcomes on covariates.
#' 2. Each observation gets an imputed treatment effect, the difference
#'    between its outcome and the response network of the *other* group:
#'    \deqn{D_i = y_i - \hat\mu_0(x_i) \quad \text{if } w_i = 1, \qquad
#'          D_i = \hat\mu_1(x_i) - y_i \quad \text{if } w_i = 0.}
#'    Two more networks regress the imputed effects on the covariates:
#'    * `tau0` is fitted on the **control group**;
#'    * `tau1` is fitted on the **treated group**.
#' 3. The estimate is their weighted average,
#'    \deqn{\hat\tau(x) = \omega(x) \hat\tau_0(x) +
#'          (1 - \omega(x)) \hat\tau_1(x).}
#'
#' **Each network follows the size of its own group**: the depth and the
#' width of `mu0` and `tau0` come from [relunn_architecture()] at \eqn{n_0},
#' and those of `mu1` and `tau1` at \eqn{n_1}. The predictions of `mu0` and
#' `mu1` are truncated to `[-bound, bound]`, and those of `tau0` and `tau1`
#' to `[-2 * bound, 2 * bound]`, because a difference of two functions
#' bounded by `bound` can be twice as large.
#'
#' **If one of the two groups is empty, the estimator is zero**: no network
#' is fitted, a warning is given, and [`predict()`][predict.xlearner] returns
#' zero everywhere.
#'
#' @section Rescaling and the paper's assumption:
#' With `rescale = TRUE`, each covariate is mapped to \eqn{[0, 1]} with its
#' minimum and its range over **both groups together**, and the four networks
#' are fitted on the rescaled covariates. Both groups must share one map,
#' since a network fitted on one group is evaluated at the covariates of the
#' other. This is the only place where the data of the two groups are used
#' together, and it **goes beyond the paper's Assumption "Optimization"**,
#' which requires `mu0` and `mu1` to depend on the observations of their own
#' group only: through the minima and ranges, each network also depends on
#' the covariates of the other group.
#'
#' With `rescale = FALSE`, **no step uses data from both groups**: `mu0` and
#' `mu1` are each fitted on the observations of their own group only, and
#' `tau0` and `tau1` each on the observations of their own group and on the
#' fitted response network of the other group only. This is the
#' data-separation part of the paper's Assumption "Optimization". (The other
#' part of that assumption, that each network nearly minimises its squared
#' loss, concerns the training and is not something a setting can ensure.)
#' Use `rescale = FALSE` when the covariates already lie in \eqn{[0, 1]}.
#'
#' @param x Covariates of all observations, treated and control: a numeric
#'   matrix with one row per observation, a numeric vector (read as a single
#'   covariate), or a data frame whose columns are all numeric. Missing and
#'   infinite values are an error.
#' @param y Outcomes: a numeric vector with one value per row of `x`. Missing
#'   and infinite values are an error. The outcomes are used as they are; see
#'   the section on the scale of the outcomes in [relunn()].
#' @param w Treatment indicator, one value per row of `x`: a logical vector
#'   (`TRUE` = treated), or a numeric vector of 0s (control) and 1s (treated).
#'   Missing values are an error.
#' @param omega Weight \eqn{\omega} of `tau0` in the estimate; `tau1` gets
#'   `1 - omega`. Either a single number in \eqn{[0, 1]} (the default is 0.5),
#'   or a function. A function is called by [`predict()`][predict.xlearner]
#'   with the covariates at which to predict, as a numeric matrix with one row
#'   per point and on their original scale (before any rescaling), and must
#'   return one number in \eqn{[0, 1]} per row. Künzel et al. (2019) recommend
#'   an estimate of the propensity score.
#' @param bound Bound on the response functions: a single positive number.
#'   `mu0` and `mu1` are fitted with `bound`, `tau0` and `tau1` with
#'   `2 * bound`; see [relunn()] for what the bound does. The default `Inf`
#'   means no truncation.
#' @param rescale If `TRUE` (the default), each covariate is mapped to
#'   \eqn{[0, 1]} with its minimum and range over all rows of `x`, that is,
#'   over both groups together; see the section on rescaling. Use `FALSE`
#'   when the covariates already lie in \eqn{[0, 1]}.
#' @param seed `NULL` (the default) or a single whole number, at least 1,
#'   that makes the fit reproducible. **The four networks get four
#'   consecutive seeds**: `seed` for `mu0`, `seed + 1` for `mu1`, `seed + 2`
#'   for `tau0` and `seed + 3` for `tau1`. `xlearner(seed = s)` and
#'   `xlearner(seed = s + 1)` therefore share three of their four seeds, so
#'   replications that should be independent need seeds at least 4 apart.
#'   As in [relunn()], these set torch's global random seed, and `set.seed()`
#'   does not make a fit reproducible. With `NULL`, none of the four fits is
#'   seeded.
#' @param ... Further arguments **passed to [relunn()]** for each of the four
#'   networks: `depth`, `width`, `a`, `dropout`, `steps`, `batch_size`, `lr`
#'   and `device`. A `depth` or `width` given here is used for all four
#'   networks, in place of the rule that follows the group sizes.
#'
#' @return An object of class `"xlearner"`: a list with the elements
#' * `mu0`, `mu1`, `tau0`, `tau1`: the four fitted networks, each an object
#'   of class `"relunn"`, or all four `NULL` when a group is empty;
#' * `omega`, `bound`: the values given in the call;
#' * `scaling`: a list with the minimum (`min`) and the range (`range`) of
#'   each covariate over all rows of `x`, or `NULL` when `rescale = FALSE`.
#'   The four networks themselves store no scaling: they were fitted on
#'   covariates that were already rescaled;
#' * `n0`, `n1`, `d`: the sizes of the control and treated groups and the
#'   number of covariates, as integers.
#'
#' @references
#' Künzel, S. R., Sekhon, J. S., Bickel, P. J. and Yu, B. (2019).
#' Metalearners for estimating heterogeneous treatment effects using machine
#' learning. *Proceedings of the National Academy of Sciences*, 116(10),
#' 4156--4165. \doi{10.1073/pnas.1804597116}
#'
#' @seealso [predict.xlearner()] for the estimated CATE at new covariate
#'   values, [relunn()] for the networks.
#'
#' @examplesIf torch::torch_is_installed()
#' set.seed(1)
#' n <- 400
#' x <- matrix(runif(n * 2), n, 2)
#' w <- rbinom(n, 1, 0.5)
#' # The treatment effect at x is 2 * x[2] - 1.
#' y <- sin(2 * pi * x[, 1]) + w * (2 * x[, 2] - 1) + rnorm(n, sd = 0.25)
#' # 50 steps keep the example fast; the default is 4000.
#' fit <- xlearner(x, y, w, steps = 50, seed = 1)
#' fit
#' predict(fit, x[1:5, ])
#'
#' @export
xlearner <- function(x, y, w, omega = 0.5, bound = Inf, rescale = TRUE,
                     seed = NULL, ...) {
  # All checks of x, y, w, omega and seed come first. Without them a wrong
  # argument would surface late, as an error from inside one of the four
  # fits, or only after the first networks have been trained. The other
  # arguments (`bound` and those in `...`) are checked by relunn() itself, in
  # the first fit and before any training.

  # Covariates: the same conversion and checks as in relunn().
  x <- as_covariate_matrix(x)
  n <- nrow(x)   # number of observations, both groups together
  if (n < 1L) {
    stop("`x` must have at least one row.", call. = FALSE)
  }

  # Outcomes: numbers, all finite, one per row of x; the helper (the one
  # relunn() uses) stops otherwise. relunn() makes the same check again in
  # each fit, but it only sees one group at a time; a missing value among the
  # treated outcomes would then be reported after `mu0` has been trained.
  check_outcome(y, n)

  # Treatment indicator: one value per row of x ...
  if (length(w) != n) {
    stop(
      sprintf("`w` must be of length `nrow(x)` (%d rows, %d values).",
              n, length(w)),
      call. = FALSE
    )
  }
  # ... and each value TRUE/FALSE or 0/1. The type is tested first because
  # `%in%` converts its arguments: the text "1" would pass `"1" %in% c(0, 1)`.
  # `w %in% c(0, 1)` is FALSE for NA, so a missing value is rejected as well.
  if (!(is.logical(w) || is.numeric(w)) || !all(w %in% c(0, 1))) {
    stop("`w` must be logical, or numeric with only the values 0 and 1, ",
         "without missing values.", call. = FALSE)
  }
  # From here on the groups are told apart by this logical vector: TRUE for a
  # treated observation, FALSE for a control one. as.logical() turns 1 into
  # TRUE and 0 into FALSE and leaves a logical `w` as it is.
  treated <- as.logical(w)

  # Weight: a function (checked in predict(), where it is called), or one
  # number in [0, 1]. `||` stops at the first TRUE, so the comparisons are
  # only reached by a single number that is not NA.
  if (!is.function(omega) &&
        (!is.numeric(omega) || length(omega) != 1L || is.na(omega) ||
           omega < 0 || omega > 1)) {
    stop("`omega` must be a single number in [0, 1], or a function that ",
         "returns such a number for each row of the covariates.",
         call. = FALSE)
  }

  # Seeds of the four networks, as a list in the order mu0, mu1, tau0, tau1.
  # With a seed, they are seed, seed + 1, seed + 2, seed + 3: four different
  # seeds, because one seed used four times would start networks of the same
  # shape from the same initial parameters. Without a seed, all four stay
  # NULL; they are set by hand because NULL + 1 is not NULL in R (it is a
  # vector of length zero, which relunn() would reject).
  if (is.null(seed)) {
    seeds <- list(NULL, NULL, NULL, NULL)
  } else {
    # Checked here, so that a wrong seed is reported under its own name and
    # not as a failure of the addition below.
    check_whole_number(seed, "seed")
    # as.numeric() turns a seed stored as an integer (such as 5L) into a
    # double before the addition. R's integers stop at .Machine$integer.max
    # (2147483647); adding to an integer seed near that limit would overflow
    # and give NA, while doubles hold these whole numbers exactly.
    seeds <- as.list(as.numeric(seed) + 0:3)
  }

  # Rescaling: one map for both groups, estimated from all rows of x. This is
  # the only step that uses the two groups together. The four networks below
  # are then fitted with rescale = FALSE: they receive covariates that are
  # already rescaled and must not rescale them again with the ranges of their
  # own group, or a network fitted on one group could not be evaluated at
  # the covariates of the other. scaling = NULL records that the covariates
  # were used as given.
  scaling <- NULL
  if (rescale) {
    scaling <- rescale_fit(x)
    x <- rescale_apply(x, scaling)
  }

  # Split the data into the two groups. drop = FALSE keeps a matrix even when
  # a group has a single row (R would otherwise return a plain vector, which
  # would be read as one covariate with several observations).
  x0 <- x[!treated, , drop = FALSE]   # control group
  y0 <- y[!treated]
  x1 <- x[treated, , drop = FALSE]    # treated group
  y1 <- y[treated]
  n0 <- nrow(x0)   # group sizes; nrow() returns an integer
  n1 <- nrow(x1)

  # The four networks stay NULL when a group is empty.
  mu0 <- NULL
  mu1 <- NULL
  tau0 <- NULL
  tau1 <- NULL

  if (n0 == 0L || n1 == 0L) {
    # An empty group: nothing can be fitted on it, and the paper sets the
    # estimator to zero in this case. predict() recognises it by the NULLs.
    warning(
      sprintf(paste0("One of the two treatment groups is empty (%d control, ",
                     "%d treated): no network is fitted and the estimated ",
                     "treatment effect is zero."), n0, n1),
      call. = FALSE
    )
  } else {
    # Step 1 of the X-learner: the two response functions, each fitted on the
    # outcomes of its own group only. `...` carries the user's settings for
    # relunn() (depth, width, a, dropout, steps, batch_size, lr, device);
    # with depth and width left out, each network gets the architecture of
    # its own group size, because relunn() applies the rule at nrow() of the
    # data it is given.
    mu0 <- relunn(x0, y0, bound = bound, rescale = FALSE,
                  seed = seeds[[1]], ...)
    mu1 <- relunn(x1, y1, bound = bound, rescale = FALSE,
                  seed = seeds[[2]], ...)

    # Step 2a: imputed treatment effects, the paper's equation for D_i. Each
    # group uses the response network of the *other* group, evaluated at its
    # own covariates. The order of the subtraction differs between the groups
    # so that both are "treated minus control":
    #   treated unit:  observed treated outcome - predicted control outcome;
    #   control unit:  predicted treated outcome - observed control outcome.
    # The method predict.relunn() is called by its full name, here and in
    # predict.xlearner(). The usual predict(mu0, x1) goes through the generic
    # function predict(), which belongs to the stats package; this package
    # does not import stats, so the generic is not found when stats is not
    # attached. Calling the method directly needs no import, and it is the
    # method that would be chosen anyway: the four networks are always of
    # class "relunn".
    d1 <- y1 - predict.relunn(mu0, x1)   # imputed effects, treated group
    d0 <- predict.relunn(mu1, x0) - y0   # imputed effects, control group

    # Step 2b: the two CATE networks, each a regression of the imputed
    # effects of one group on the covariates of that group. The bound is
    # doubled: the CATE is a difference of two response functions, so it can
    # be twice as large as either (2 * Inf is Inf, still no truncation).
    tau0 <- relunn(x0, d0, bound = 2 * bound, rescale = FALSE,
                   seed = seeds[[3]], ...)
    tau1 <- relunn(x1, d1, bound = 2 * bound, rescale = FALSE,
                   seed = seeds[[4]], ...)
  }

  # The fitted object. Step 3, the weighted average of tau0 and tau1, is done
  # in predict(), which is why omega is stored. list() keeps the elements
  # that are NULL, so all ten names are always present.
  structure(
    list(
      mu0 = mu0,
      mu1 = mu1,
      tau0 = tau0,
      tau1 = tau1,
      omega = omega,
      bound = bound,
      scaling = scaling,
      n0 = n0,
      n1 = n1,
      d = ncol(x)   # number of covariates; ncol() returns an integer
    ),
    class = "xlearner"
  )
}

#' Estimated treatment effects from a fitted X-learner
#'
#' Evaluates the CATE estimate of a fit returned by [xlearner()] at new
#' covariate values:
#' \deqn{\hat\tau(x) = \omega(x) \hat\tau_0(x) +
#'       (1 - \omega(x)) \hat\tau_1(x),}
#' where \eqn{\hat\tau_0} and \eqn{\hat\tau_1} are the networks `tau0` and
#' `tau1` of the fit and \eqn{\omega} is the `omega` given to [xlearner()].
#' If the fit rescaled the covariates, `newdata` is first rescaled with the
#' stored minima and ranges of the data used for fitting (both groups
#' together), not with its own.
#'
#' If one of the two treatment groups was empty when fitting, the estimate is
#' zero at every point.
#'
#' @param object A fit returned by [xlearner()].
#' @param newdata Covariates at which to predict, in one of the forms that
#'   [xlearner()] accepts for `x`, with the same number of columns as the data
#'   used for fitting and in the same order. Columns are matched by position,
#'   not by name. A numeric vector is always read as a single covariate; to
#'   predict at one point of several covariates, pass a matrix with one row,
#'   for example `x[1, , drop = FALSE]`.
#' @param ... Not used. It is there because the generic [stats::predict()]
#'   has it.
#'
#' @return A numeric vector with one estimated treatment effect per row of
#'   `newdata`.
#'
#' @examplesIf torch::torch_is_installed()
#' set.seed(1)
#' n <- 400
#' x <- matrix(runif(n * 2), n, 2)
#' w <- rbinom(n, 1, 0.5)
#' y <- sin(2 * pi * x[, 1]) + w * (2 * x[, 2] - 1) + rnorm(n, sd = 0.25)
#' fit <- xlearner(x, y, w, steps = 50, seed = 1)
#' x_new <- matrix(runif(10 * 2), 10, 2)
#' predict(fit, x_new)
#'
#' @export
predict.xlearner <- function(object, newdata, ...) {
  # The same conversion and checks as for the covariates of xlearner().
  x <- as_covariate_matrix(newdata)
  # The number of columns is checked here and not left to the networks,
  # because the rescaling below already needs one stored minimum and range
  # per column.
  if (ncol(x) != object$d) {
    stop(
      sprintf("`newdata` has the wrong number of columns: expected %d, got %d.",
              object$d, ncol(x)),
      call. = FALSE
    )
  }

  # A group was empty when fitting: there are no networks, and the estimator
  # is zero everywhere. numeric(k) is a vector of k zeros.
  if (is.null(object$tau0)) {
    return(numeric(nrow(x)))
  }

  # The weight of tau0 at each row.
  omega <- object$omega
  if (is.function(omega)) {
    # A function is called with the covariates before they are rescaled, so
    # that the user can write it in the units of the data. It receives the
    # matrix `x` and not `newdata` itself, so it always gets a numeric matrix,
    # also when `newdata` is a vector or a data frame. as.vector() removes
    # names and dimensions from what it returns (x[, 1] carries the row names
    # of a data frame, for example), so that the estimate below is a plain
    # vector whatever the function returns.
    omega <- as.vector(omega(x))
    # Its values could not be checked when fitting, so they are checked now:
    # one number in [0, 1] for each row. `||` stops at the first TRUE, so the
    # comparisons only see numbers without NA.
    if (!is.numeric(omega) || length(omega) != nrow(x) || anyNA(omega) ||
          any(omega < 0 | omega > 1)) {
      stop("`omega` must return one number in [0, 1] for each row of ",
           "`newdata`.", call. = FALSE)
    }
  }
  # Otherwise omega is the single number checked by xlearner(); R recycles it
  # over the rows in the weighted average below.

  # Apply the map estimated from all the data used for fitting. `scaling` is
  # NULL when the fit was made with rescale = FALSE. The two networks store
  # no scaling of their own, so they evaluate `x` as it is passed to them.
  if (!is.null(object$scaling)) {
    x <- rescale_apply(x, object$scaling)
  }

  # The two CATE estimates (each already truncated to [-2 * bound, 2 * bound]
  # by predict.relunn()) and their weighted average: omega multiplies tau0,
  # the network of the control group, and 1 - omega multiplies tau1. The
  # method is called by its full name for the reason given in xlearner().
  tau0 <- predict.relunn(object$tau0, x)
  tau1 <- predict.relunn(object$tau1, x)
  omega * tau0 + (1 - omega) * tau1
}

#' Print a fitted X-learner
#'
#' Prints a short summary of a fit returned by [xlearner()]: the sizes of the
#' control and treated groups, the number of covariates, for each of the four
#' networks the group it was fitted on, its depth, its width and the bound on
#' its predictions, and the weight `omega`.
#'
#' @param x A fit returned by [xlearner()].
#' @param ... Not used. It is there because the generic [print()] has it.
#'
#' @return `x`, invisibly.
#'
#' @export
print.xlearner <- function(x, ...) {
  # cat() writes plain text; "\n" ends a line. In sprintf(), %d stands for an
  # integer and %s for text.
  cat("X-learner with ReLU networks\n")
  cat(sprintf("  control group (n0):  %d\n", x$n0))
  cat(sprintf("  treated group (n1):  %d\n", x$n1))
  cat(sprintf("  covariates (d):      %d\n", x$d))

  if (is.null(x$tau0)) {
    # A group was empty when fitting, so there is no network to describe.
    cat("  networks:            none (a group is empty; the estimate is 0)\n")
  } else {
    cat("  networks:\n")
    # The group each network was fitted on, by the network's name.
    groups <- c(mu0 = "control", mu1 = "treated",
                tau0 = "control", tau1 = "treated")
    for (part in names(groups)) {
      network <- x[[part]]
      # One line per network. %-4s pads the name to four characters, so the
      # lines of mu0 and tau0 are aligned; format() turns a bound such as 2
      # or Inf into text the way R prints it.
      cat(sprintf(
        "    %-4s  fitted on the %s group: depth %d, width %d, bound %s\n",
        part, groups[[part]], network$depth, network$width,
        format(network$bound)
      ))
    }
  }

  # omega is one number or a function; a function is not printed in full.
  omega_text <- if (is.function(x$omega)) "a function" else format(x$omega)
  cat(sprintf("  omega (weight of tau0; tau1 gets 1 - omega):  %s\n",
              omega_text))
  # A print method returns its argument invisibly, so that `fit` typed at the
  # console prints once and print(fit) can still be used inside other code.
  invisible(x)
}
