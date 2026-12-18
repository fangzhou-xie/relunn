# Network architecture as a function of the sample size

Returns the depth and width of the ReLU network that the paper this
package accompanies suggests for a sample of size `n`. The rule is the
example given right after Assumption "Network Architecture" in that
paper: the depth (number of hidden layers) is \\L_n = \lceil \log_2 n
\rceil\\ and every hidden layer has width \\p_n = \lceil n^a \rceil\\.
The depth is at least 1: at `n = 1` the rule would give 0, a network
without a hidden layer, and 1 is returned instead. A tiny tolerance
guards the width against floating-point error at exact powers, so that,
for example, `n = 1024` with `a = 0.4` gives 16 and not 17.

## Usage

``` r
relunn_architecture(n, a = 0.4, depth = NULL, width = NULL)
```

## Arguments

- n:

  Sample size: a single whole number, at least 1. Both `500` and `500L`
  are accepted; a value with a fractional part, such as `2.5`, is an
  error.

- a:

  Exponent of the width: a single number strictly between 0 and 1. The
  paper's condition on the number of parameters holds for a dense
  network when `a` is below 1/2; a larger value is accepted and gives a
  wider network that the paper's result does not cover (see Details).

- depth:

  Number of hidden layers. `NULL` (the default) uses the rule; otherwise
  a single whole number, at least 1.

- width:

  Number of units in each hidden layer. `NULL` (the default) uses the
  rule; otherwise a single whole number, at least 1.

## Value

A list with two integer elements: `depth`, the number of hidden layers,
and `width`, the number of units in each hidden layer.

## Details

The paper's example holds for any `a` in (0, 1) because it also
restricts the number of nonzero parameters to \\s_n = \lceil n^a \log n
\rceil\\. The networks of this package are dense:
[`relunn()`](https://fangzhou-xie.github.io/relunn/reference/relunn.md)
places no such restriction, so every parameter of the fully connected
network is active, and their number is of order \\L_n n^{2a}\\.
Condition (iv) of the assumption, the condition on the number of
parameters, \\s_n L_n \log n / n \to 0\\, then becomes \\n^{2a - 1}
(\log n)^3 \to 0\\. **For a dense network this condition holds when
`a < 1/2`**; the default `a = 0.4` satisfies it. A value of `a` of 1/2
or more is accepted and gives a wider network, but the condition then
fails and the paper's result does not cover that network.

The rule is only a default. A value given for `depth` or `width` is
returned in place of the rule's value, and the one left as `NULL` still
follows the rule. The statements above about the paper's assumption are
about the rule, not about values set by the user.

## Examples

``` r
relunn_architecture(10000)
#> $depth
#> [1] 14
#> 
#> $width
#> [1] 40
#> 
relunn_architecture(1000, a = 0.3)
#> $depth
#> [1] 10
#> 
#> $width
#> [1] 8
#> 
# Set the depth and the width by hand instead of using the rule.
relunn_architecture(10000, depth = 3, width = 64)
#> $depth
#> [1] 3
#> 
#> $width
#> [1] 64
#> 
# Set only the depth; the width still follows the rule.
relunn_architecture(10000, depth = 3)
#> $depth
#> [1] 3
#> 
#> $width
#> [1] 40
#> 
```
