# The training engine.
#
# This is the only file of the package that calls torch, and it always does so
# as torch::name(), so the NAMESPACE imports nothing from torch. torch is used
# for training alone: engine_fit() returns the fitted weights as ordinary R
# matrices, and engine_predict() computes the network from those matrices with
# base R matrix algebra. A fitted object therefore holds no torch object: it
# can be saved with saveRDS() and read back like any R list, and predicting
# from it makes no torch call.
#
# Both functions are internal (not exported). They assume that their caller
# has already validated the arguments.

# Fit a fully connected ReLU network by least squares.
#
# The network is the one of Schmidt-Hieber (2020):
#   f(x) = W_L relu(W_{L-1} ... relu(W_0 x - v_1) ... - v_L),
# with L = `depth` hidden layers of `width` units each and no shift after the
# last matrix. The network is dense: every entry of every matrix is trained
# and none is forced to zero. Training minimises the mean squared error by
# Adam on random batches, and after every Adam step all parameters are put
# back inside [-1, 1], the bound of the paper's parameter set.
#
# Dropout (when `dropout` > 0) acts during training only. At each step every
# hidden unit is, independently and with probability `dropout`, switched off
# for that step: its value after the ReLU is replaced by zero. torch
# multiplies the units that stay on by 1 / (1 - dropout) at the same time, so
# the expected value of every unit is the same as without dropout. Because
# this rescaling is done while training, nothing is rescaled afterwards: the
# fitted network is the full one, with all units on and the trained matrices
# as they are (this is what torch itself computes in its "evaluation mode").
# The returned object therefore has the same form with and without dropout,
# and engine_predict() needs to know nothing about it.
#
# Arguments:
#   x           numeric matrix, n rows (observations) by d columns (covariates).
#   y           numeric vector of length n, the outcomes. It is used as it is,
#               never centred, because the network has no output shift.
#   depth       number of hidden layers (L).
#   width       number of units in every hidden layer.
#   dropout     dropout rate: one number in [0, 1), the probability that a
#               hidden unit is switched off in a training step. 0 (the
#               default) means no dropout.
#   steps       number of Adam steps.
#   batch_size  number of observations used in one step; when n is smaller,
#               all n are used.
#   lr          learning rate (step size) of Adam.
#   device      where torch computes: "cpu", or for example "cuda" for a GPU.
#   seed        NULL, or one whole number that seeds torch's random number
#               generator. The initial weights, the batches and the units that
#               dropout switches off are all drawn from that generator, so the
#               seed alone fixes the fit. R's own generator (set.seed()) is
#               neither used nor changed.
#
# Value: a list of class "relunn_engine" with two elements.
#   weights  list of depth + 1 numeric matrices, rows = units of the layer
#            that is computed, columns = units of the layer it is computed
#            from: weights[[1]] is width by d, weights[[2]] to weights[[depth]]
#            are width by width, weights[[depth + 1]] is 1 by width.
#   biases   list of depth numeric vectors of length width. torch adds its
#            bias while the paper subtracts its shift, so biases[[j]] = -v_j.
engine_fit <- function(x, y, depth, width, dropout = 0, steps = 4000,
                       batch_size = 256, lr = 1e-3, device = "cpu",
                       seed = NULL) {
  # Seed torch's generator. This must come before the network is built,
  # because building it draws the initial weights.
  if (!is.null(seed)) {
    # The seed is passed as text written in plain digits, not as a number.
    # torch (version 0.17.0) turns a seed into text with as.character(), and R
    # writes some whole numbers stored as doubles in scientific form:
    # as.character(1e5) is "1e+05", which torch then reads as 1. A fit with
    # seed = 1e5 would silently be the fit with seed = 1.
    # format(seed, scientific = FALSE) never uses that form: it gives "100000"
    # for both the double 1e5 and the integer 100000L, so the two seed alike.
    torch::torch_manual_seed(format(seed, scientific = FALSE))
  }

  n <- nrow(x)
  d <- ncol(x)

  # Build the network as a list of layers, applied one after the other.
  #   torch::nn_linear(p, q)  maps h (a row of length p) to W h + b, where W
  #                           is q by p and b has length q. Both start at
  #                           random values and both are trained.
  #   torch::nn_relu()        replaces every negative entry by zero.
  #   torch::nn_dropout(p)    while training: replaces each entry by zero with
  #                           probability p and multiplies the others by
  #                           1 / (1 - p). It has no parameters of its own.
  # Hidden layer j is a linear map followed by the ReLU and, when dropout is
  # asked for, by a dropout layer.
  layers <- list()
  for (j in seq_len(depth)) {
    # The first hidden layer reads the d covariates, the others read the
    # `width` units of the hidden layer before them.
    n_inputs <- if (j == 1L) d else width
    layers <- c(layers, torch::nn_linear(n_inputs, width), torch::nn_relu())
    # With dropout = 0 no dropout layer is built at all. The network is then
    # exactly the one without dropout, and no random numbers are drawn for it.
    if (dropout > 0) {
      layers <- c(layers, torch::nn_dropout(dropout))
    }
  }
  # The output: one linear combination of the last hidden layer. bias = FALSE
  # leaves out b, since the paper's network has no shift after the last matrix.
  # No dropout follows it: dropout is for hidden units, not for the output.
  layers <- c(layers, torch::nn_linear(width, 1, bias = FALSE))
  # torch::nn_sequential(layer1, layer2, ...) chains the layers into one
  # function; do.call() passes the elements of the list as its arguments.
  net <- do.call(torch::nn_sequential, layers)
  # Move the network's parameters to the device that computes.
  net$to(device = device)

  # Copy the data into torch tensors (torch's arrays) on the same device.
  # torch_float() is single precision (32 bits), the type of the network's
  # parameters; the data must have the same type as the parameters.
  # y becomes an n by 1 matrix because the network returns an n by 1 tensor,
  # and the loss below needs both of the same shape.
  x_tensor <- torch::torch_tensor(x, dtype = torch::torch_float(),
                                  device = device)
  y_tensor <- torch::torch_tensor(matrix(y, ncol = 1L),
                                  dtype = torch::torch_float(),
                                  device = device)

  # net$parameters is the named list of the tensors that are trained, in the
  # order of the layers: W_0, b_1, W_1, b_2, ..., W_{L-1}, b_L, W_L. These are
  # references and not copies: changing one of them in place changes the
  # network. Dropout layers have no parameters, so the list is the same with
  # and without dropout. The names ("0.weight", "0.bias", ...) are dropped, as
  # the parameters are only used by position.
  parameters <- unname(net$parameters)

  # Adam, in torch's C++ implementation ("ignite"), which is faster than
  # torch::optim_adam(), the same algorithm written in R. The optimiser keeps
  # references to the parameters and updates them in place at each step.
  optimiser <- torch::optim_ignite_adam(parameters, lr = lr)

  # A batch cannot be larger than the sample.
  n_batch <- min(batch_size, n)

  # Put the network in training mode. A torch network is in one of two modes,
  # and a dropout layer is the only layer here that behaves differently in
  # them: in training mode it switches units off as described above, in
  # evaluation mode (net$eval()) it does nothing. A new network is already in
  # training mode; the call states it, since dropout depends on it.
  net$train()

  for (step in seq_len(steps)) {
    # Draw the batch: n_batch different rows, uniformly at random.
    # torch::torch_randperm(n) is a random permutation of 0, ..., n - 1 drawn
    # with torch's generator (so `seed` governs it, and R's sample() is not
    # used). Its first n_batch values are kept. One is added because indexing
    # a tensor from R counts from 1, as R does.
    rows <- torch::torch_randperm(n, device = device)[1:n_batch] + 1L

    # Mean squared error on the batch. net(...) evaluates the network and
    # torch::nnf_mse_loss(a, b) is mean((a - b)^2), a tensor with one entry.
    loss <- torch::nnf_mse_loss(net(x_tensor[rows, ]), y_tensor[rows, ])

    # One Adam step. torch stores the gradient of each parameter next to the
    # parameter and *adds* to it on every backward pass, so it is first set
    # back to zero. loss$backward() computes the gradient of the loss with
    # respect to every parameter, and optimiser$step() changes the parameters
    # according to those gradients.
    optimiser$zero_grad()
    loss$backward()
    optimiser$step()

    # Projection: put the parameters back into the paper's parameter set.
    # torch normally records every operation on a parameter in order to
    # differentiate through it later. torch::with_no_grad() switches the
    # recording off for the code inside; the projection is not part of the
    # loss, and torch refuses to change a parameter in place while recording.
    # A method whose name ends in an underscore (here clamp_) changes the
    # tensor in place and does not return a copy.
    torch::with_no_grad({
      # Every weight and bias into [-1, 1]: values below -1 become -1 and
      # values above 1 become 1.
      for (p in parameters) {
        p$clamp_(min = -1, max = 1)
      }
    })
  }

  # Convert the parameters to plain R. $cpu() copies a tensor from the GPU to
  # main memory (and does nothing when it is already there), which
  # as.array() needs. as.array() then gives a numeric matrix for a weight and
  # a plain numeric vector for a bias, both stored as doubles.
  parameters <- lapply(parameters, function(p) as.array(p$cpu()))
  # The weights are at the odd positions (1, 3, ..., 2 * depth + 1) and the
  # biases at the even ones (2, 4, ..., 2 * depth); see the order given above.
  structure(
    list(
      weights = parameters[seq(1L, 2L * depth + 1L, by = 2L)],
      biases  = parameters[seq(2L, 2L * depth, by = 2L)]
    ),
    class = "relunn_engine"
  )
}

# Evaluate a fitted network at the rows of `x`.
#
# Arguments:
#   engine  a "relunn_engine" object, as returned by engine_fit().
#   x       numeric matrix with one row per point and d columns, in the
#           column order used for fitting.
#
# Value: a numeric vector of length nrow(x), the network at each row.
#
# This is base R only; no torch function is called. The observations are the
# rows of `h`, so a layer that maps one point u to W u + b maps the whole
# matrix h to h %*% t(W), with b added to every row.
engine_predict <- function(engine, x) {
  h <- x
  # The hidden layers; there is one bias vector for each of them.
  for (j in seq_along(engine$biases)) {
    # tcrossprod(h, W) is h %*% t(W), without forming t(W).
    z <- tcrossprod(h, engine$weights[[j]])
    # sweep(z, 2, b, "+") adds b[k] to column k of z, that is, the vector b to
    # every row. pmax(., 0) is the ReLU; it keeps the matrix shape.
    h <- pmax(sweep(z, 2L, engine$biases[[j]], "+"), 0)
  }
  # The output layer is the last weight matrix (1 by width), with no bias.
  # The result is an nrow(x) by 1 matrix; as.vector() drops its dimensions.
  as.vector(tcrossprod(h, engine$weights[[length(engine$weights)]]))
}
