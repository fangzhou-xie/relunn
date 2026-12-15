# Guards the engine boundary: torch is used for training only, and only inside
# R/engine-torch.R. Every other file in R/ may mention torch in a comment or in
# its roxygen documentation, but never in code, and NAMESPACE must not import it.
# This is what keeps a fitted object free of torch and makes the engine replaceable.
#
# The test reads the package's source files, so it needs the source tree. That
# tree is there under devtools::test(), but not under R CMD check, which runs
# the tests against the installed package (the R/ directory of an installed
# package holds a compiled database, not the .R files). There the test is skipped.
test_that("only R/engine-torch.R mentions torch in code", {
  # tests/testthat/../../R is the package's R/ directory in the source tree.
  r_dir <- testthat::test_path("..", "..", "R")
  skip_if_not(dir.exists(r_dir))   # the source tree is absent under R CMD check
  # Every .R file except the engine itself must be free of the word in code.
  for (file in setdiff(list.files(r_dir, pattern = "\\.R$"), "engine-torch.R")) {
    lines <- readLines(file.path(r_dir, file))
    code <- lines[!grepl("^\\s*#", lines)]          # drop comment and roxygen lines
    # info = file makes a failure name the file that crossed the boundary.
    expect_false(any(grepl("torch", code)), info = file)
  }
  # NAMESPACE must hold no import(torch) or importFrom(torch, ...): the engine
  # calls every torch function as torch::name().
  namespace <- readLines(testthat::test_path("..", "..", "NAMESPACE"))
  expect_false(any(grepl("torch", namespace)))
})
