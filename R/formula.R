# Helpers of the formula interface.
#
# relunn() and xlearner() can be called with a formula and a data frame, as
# lm() is. The formula methods (relunn.formula() in relunn.R and
# xlearner.formula() in xlearner.R) only translate that call into the numeric
# matrix and vectors that the default methods take; all checks, the rescaling
# and the fitting stay there. The translation uses the standard tools of the
# stats package, in three steps:
#   1. the "model frame": a data frame with one column per variable of the
#      formula, already evaluated (a column `log(x1 + 1)` holds the logarithms),
#      restricted to the rows that `subset` selects and that `na.action` keeps;
#   2. the "terms": a description of the formula, stored as an attribute of
#      the model frame, that says how the columns of the model frame become
#      the columns of a design matrix;
#   3. the "model matrix": that design matrix, numeric, in which a factor has
#      become several numeric columns (0/1 dummy columns unless the factor is
#      coded otherwise; the coding is called the factor's "contrasts").
# The four functions below are the parts of this translation that are needed
# in two places. All are internal (not exported).

# Turn the call of a formula method into a call of stats::model.frame().
#
# Used by relunn.formula() and xlearner.formula(). `call` is the method's own
# call as returned by match.call(expand.dots = FALSE): the call the user
# wrote, with every argument named, and with the arguments in `...` gathered
# in one element named "...". For example, from
#   relunn(y ~ x1, df, subset = x1 > 0, steps = 50)
# match.call(expand.dots = FALSE) gives
#   relunn(formula = y ~ x1, data = df, subset = x1 > 0, ... = list(steps = 50))
# and this function returns the unevaluated call
#   stats::model.frame(formula = y ~ x1, data = df, subset = x1 > 0,
#                      drop.unused.levels = TRUE)
# which the method then evaluates with eval(, parent.frame()), that is, in
# the place where the user called relunn().
#
# This detour (the same one lm() takes) is needed because `subset` cannot be
# passed on as an ordinary argument. `x1 > 0` is not a value that exists where
# the user wrote it: `x1` is a column of `data`. It must reach model.frame()
# as the expression the user typed, so that model.frame() can evaluate it
# inside `data`. Rewriting the call keeps every argument as typed. It also
# keeps an argument that the user left out (`data`, `subset` or `na.action`)
# left out, so that model.frame() applies its own default for it.
formula_frame_call <- function(call) {
  # Positions in the call of the four arguments that model.frame() takes.
  # match() returns 0 for one that the user did not give, and indexing with 0
  # selects nothing, so a missing argument simply does not appear.
  kept <- match(c("formula", "data", "subset", "na.action"), names(call), 0L)
  # Element 1 of a call is the function to call; keep it and the arguments
  # found. This drops the "..." element: the settings of the fit are not
  # arguments of model.frame().
  call <- call[c(1L, kept)]
  # A factor can have a level that no row of the model frame has: a level
  # that is declared but never used, or one whose rows were all removed by
  # `subset` or for a missing value. drop.unused.levels = TRUE removes such a
  # level from the factor, as lm() does. Otherwise the level would get a
  # dummy column of zeros, and predict() would accept it in new data and
  # return a number for a level that the fit knows nothing about.
  call$drop.unused.levels <- TRUE
  # Replace the function. quote() stores the name unevaluated; the stats::
  # prefix makes the call work when the stats package is not attached.
  call[[1L]] <- quote(stats::model.frame)
  call
}

# Build the numeric covariate matrix from terms and a model frame.
#
# Used by relunn.formula() and xlearner.formula() when fitting, and by
# formula_newdata() when predicting. stats::model.matrix() evaluates the
# terms on the model frame: a numeric column is copied, and a factor or
# character column becomes several numeric columns according to its
# contrasts. With R's default contrasts these are 0/1 dummy columns, one for
# each level but the first. It also adds a column of ones named
# "(Intercept)" unless the formula removed the intercept. A network needs no
# constant column, so that column is taken out.
#
# `contrasts` says how to code each factor: NULL when fitting (each factor is
# then coded by its own contrasts if it carries some, and by the session's
# option `contrasts` otherwise), and the contrasts stored in the fit when
# predicting, so that new data are coded exactly as the data of the fit
# whatever the option is by then.
#
# Value: a list with two elements, so that the matrix itself stays a plain
# numeric matrix without extra attributes:
#   x          the covariate matrix;
#   contrasts  the contrasts that model.matrix() used, as it reports them in
#              the attribute "contrasts" of its result: a list with one
#              entry per factor, or NULL when there is no factor.
formula_covariates <- function(terms, model_frame, contrasts = NULL) {
  # offset(z) in a formula is a term that is added to the prediction as it
  # is. A network has no place for it, and model.matrix() leaves it out
  # without a word, so it is rejected. The attribute "offset" of the terms is
  # NULL unless the formula has one. (Only a fit can stop here: the terms
  # stored in a fit, which prediction uses, never have an offset.)
  if (!is.null(attr(terms, "offset"))) {
    stop("`formula` must not contain `offset()`: a network has no term that ",
         "is added to its predictions unchanged.", call. = FALSE)
  }
  x <- stats::model.matrix(terms, model_frame, contrasts.arg = contrasts)
  list(
    # drop = FALSE keeps a matrix when a single column is left. Taking a
    # part of a matrix with [ ] also drops the attribute "contrasts", which
    # is why it is read from the full matrix `x` in the next element.
    x = x[, colnames(x) != "(Intercept)", drop = FALSE],
    contrasts = attr(x, "contrasts")
  )
}

# Add to a fit what predict() needs to rebuild the covariates from new data.
#
# Used by relunn.formula() and xlearner.formula(). `fit` is the object that
# the default method returned, `model_frame` the model frame it was fitted
# on and `contrasts` the second element of the result of
# formula_covariates(). Four elements are added to the list (and only a
# formula fit has them, which is how predict() tells the two kinds of fit
# apart):
#   terms      the terms of the formula, without the outcome;
#   xlevels    the levels of every factor covariate, as seen in the rows
#              used for fitting, or NULL when there is no factor;
#   contrasts  how every factor covariate was coded, or NULL when there is
#              no factor;
#   na.action  which rows were dropped for a missing value (the "na.action"
#              attribute of the model frame), or NULL when none was.
formula_store <- function(fit, model_frame, contrasts) {
  # delete.response() removes the outcome from the terms, so that new data
  # need not hold it. The terms keep their attribute "dataClasses" (the type
  # of every variable at the fit), which formula_newdata() checks new data
  # against.
  terms <- stats::delete.response(stats::terms(model_frame))
  # A terms object carries the environment in which the formula was written.
  # If the formula was written inside a function, that environment holds all
  # of that function's local variables, and saveRDS(), or returning the fit
  # from a parallel worker, would write every one of them out with the fit: a
  # fit of a few kB grew to 8 MB when the function held one large vector. The
  # global environment is stored by reference only (its content is not
  # saved), so it is put in its place.
  # The cost is at prediction. Whatever the formula uses that is not a column
  # of `newdata` is then looked for from the global environment, and no
  # longer in the function that made the fit:
  #   - a local variable (`k` in `y ~ poly(x1, k)`) or a function defined
  #     locally (`sq` in `y ~ sq(x1)`) is not found, and predict() stops;
  #   - worse, if the global environment has another object of that name
  #     (a global `k`), predict() uses that one, without an error or a
  #     warning, and the predictions are silently different.
  # Hence the advice in the help: a formula should use only columns of
  # `data` and functions of the global environment or an attached package.
  environment(terms) <- globalenv()
  # Assigning a list with `[<-` keeps an element that is NULL (while
  # fit$xlevels <- NULL would add nothing), so the four names are always
  # present in a formula fit.
  fit[c("terms", "xlevels", "contrasts", "na.action")] <- list(
    terms,
    stats::.getXlevels(terms, model_frame),
    contrasts,
    attr(model_frame, "na.action")
  )
  fit
}

# Turn the `newdata` given to predict() into what the matrix interface takes.
#
# Used by predict.relunn() and predict.xlearner(). For a fit made with the
# matrix interface (it has no `terms`), `newdata` is returned as it is. For a
# fit made with a formula, `newdata` must be a data frame with the variables
# of the covariates, and the result is the numeric covariate matrix, built in
# the same way as when fitting.
formula_newdata <- function(object, newdata) {
  if (is.null(object$terms)) {
    return(newdata)
  }
  if (!is.data.frame(newdata)) {
    stop("`newdata` must be a data frame holding the variables of the ",
         "covariates, because the fit was made with a formula.", call. = FALSE)
  }
  # Evaluate the variables of the formula in `newdata`. The stored terms hold
  # no outcome, so none is asked for.
  #   na.action = na.pass  keeps a row with a missing value: the check of the
  #                        matrix interface then reports it, where the default
  #                        would silently return fewer predictions than rows;
  #   xlev                 gives every factor the levels of the fit, so that
  #                        its columns are the same ones even when `newdata`
  #                        holds only some of the levels. A level that the
  #                        rows used for fitting did not have is an error.
  model_frame <- stats::model.frame(object$terms, newdata,
                                    na.action = stats::na.pass,
                                    xlev = object$xlevels)
  # Every variable must be of the type it had at the fit, as predict.lm()
  # requires. Without this check, a variable that was a number at the fit
  # and is text or a factor in `newdata` would be coded as dummy columns and
  # predict() would return numbers that mean nothing. The attribute
  # "dataClasses" of the terms holds the type of each variable at the fit;
  # .checkMFClasses() compares the model frame with it and stops at a
  # difference. Text in place of a factor is not one: model.frame() has
  # already turned it into a factor through `xlev`.
  stats::.checkMFClasses(attr(object$terms, "dataClasses"), model_frame)
  # Code the factors with the contrasts of the fit, not with those that
  # `newdata` or the session's option would give now. Only the matrix is
  # needed here.
  formula_covariates(object$terms, model_frame, object$contrasts)$x
}
