# Print a fitted ReLU network

Prints a short summary of a fit returned by
[`relunn()`](https://fangzhou-xie.github.io/relunn/reference/relunn.md):
the number of observations and of covariates, the depth and the width of
the network, its number of parameters, the dropout rate used in
training, and the bound on the predictions.

## Usage

``` r
# S3 method for class 'relunn'
print(x, ...)
```

## Arguments

- x:

  A fit returned by
  [`relunn()`](https://fangzhou-xie.github.io/relunn/reference/relunn.md).

- ...:

  Not used. It is there because the generic
  [`print()`](https://rdrr.io/r/base/print.html) has it.

## Value

`x`, invisibly.
