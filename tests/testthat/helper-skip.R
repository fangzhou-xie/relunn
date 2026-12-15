# Test helpers. testthat sources every file named helper-*.R before it runs
# the tests, so the functions defined here are available in all test files.

# Skip the current test when torch cannot be used.
#
# Two things must hold for a test that trains a network to run:
#   1. the R package torch is installed, and
#   2. its backend (the libtorch and lantern binaries, which the R package
#      downloads separately after it is installed) is present as well.
# On a machine where either is missing, such as a CRAN check machine without
# the backend, the test is reported as skipped and not as failed.
skip_if_no_torch <- function() {
  # Check 1: skip when the R package itself is missing. This must come first,
  # because check 2 calls a function from that package.
  testthat::skip_if_not_installed("torch")
  # Check 2: the package is there; skip when its backend was never downloaded.
  testthat::skip_if_not(
    torch::torch_is_installed(),
    message = "the torch backend (libtorch) is not installed"
  )
}
