test_that("the architecture follows the paper's example rule", {
  expect_identical(relunn_architecture(10000), list(depth = 14L, width = 40L))
  expect_identical(relunn_architecture(2000),  list(depth = 11L, width = 21L))
  expect_identical(relunn_architecture(500),   list(depth = 9L,  width = 13L))
  expect_identical(relunn_architecture(1000, a = 0.3), list(depth = 10L, width = 8L))
})

test_that("depth is at least one", {
  expect_identical(relunn_architecture(1), list(depth = 1L, width = 1L))
})

test_that("an exact power gives the exact width", {
  # 1024^0.4 = 16 and 1e5^0.4 = 100; floating point must not push them up by one.
  expect_identical(relunn_architecture(1024), list(depth = 10L, width = 16L))
  expect_identical(relunn_architecture(1e5),  list(depth = 17L, width = 100L))
})

test_that("invalid arguments are errors", {
  expect_error(relunn_architecture(0), "`n` must be", fixed = TRUE)
  expect_error(relunn_architecture(NA), "`n` must be", fixed = TRUE)
  expect_error(relunn_architecture(c(10, 20)), "`n` must be", fixed = TRUE)
  expect_error(relunn_architecture("100"), "`n` must be", fixed = TRUE)
  expect_error(relunn_architecture(100, a = 0), "`a` must be", fixed = TRUE)
  expect_error(relunn_architecture(100, a = 1), "`a` must be", fixed = TRUE)
})

test_that("a non-integer sample size is an error", {
  expect_error(relunn_architecture(2.5), "`n` must be", fixed = TRUE)
  expect_error(relunn_architecture(1000.5), "`n` must be", fixed = TRUE)
  expect_identical(relunn_architecture(500L), relunn_architecture(500))
})

test_that("depth and width can be set by the user", {
  expect_identical(relunn_architecture(10000, depth = 3), list(depth = 3L, width = 40L))
  expect_identical(relunn_architecture(10000, width = 64), list(depth = 14L, width = 64L))
  expect_identical(relunn_architecture(10000, depth = 3, width = 64), list(depth = 3L, width = 64L))
  expect_error(relunn_architecture(10000, depth = 0), "`depth` must be", fixed = TRUE)
  expect_error(relunn_architecture(10000, depth = 2.5), "`depth` must be", fixed = TRUE)
  expect_error(relunn_architecture(10000, width = -1), "`width` must be", fixed = TRUE)
  expect_error(relunn_architecture(10000, width = c(8, 16)), "`width` must be", fixed = TRUE)
})
