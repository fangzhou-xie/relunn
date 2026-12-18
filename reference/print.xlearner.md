# Print a fitted X-learner

Prints a short summary of a fit returned by
[`xlearner()`](https://fangzhou-xie.github.io/relunn/reference/xlearner.md):
the sizes of the control and treated groups, the number of covariates,
for each of the four networks the group it was fitted on, its depth, its
width and the bound on its predictions, and the weight `omega`.

## Usage

``` r
# S3 method for class 'xlearner'
print(x, ...)
```

## Arguments

- x:

  A fit returned by
  [`xlearner()`](https://fangzhou-xie.github.io/relunn/reference/xlearner.md).

- ...:

  Not used. It is there because the generic
  [`print()`](https://rdrr.io/r/base/print.html) has it.

## Value

`x`, invisibly.
