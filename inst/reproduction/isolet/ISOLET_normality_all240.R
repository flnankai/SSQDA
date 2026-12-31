# Classwise marginal normality using all 240 training recordings per letter.
# Usage: Rscript ISOLET_normality_all240.R [training_data_file] [output_directory]
args <- commandArgs(trailingOnly = TRUE)
training_file <- if (length(args)) args[1L] else file.path(
  Sys.getenv("ISOLET_DATA", unset = "data"), "isolet1+2+3+4.data"
)
out <- if (length(args) >= 2L) args[2L] else "results"
dir.create(out, recursive = TRUE, showWarnings = FALSE)

# Use every M and N recording in the official training file, as in isolet_data.py.
d <- data.table::fread(file = training_file, header = FALSE, nThread = 1L, showProgress = FALSE)
stopifnot(identical(dim(d), c(6238L, 618L)))
letter <- as.integer(d[[618L]])
run_letter <- function(code) {
  rows <- which(letter == code)
  x <- as.matrix(d[rows, seq_len(617L), with = FALSE])
  stopifnot(!anyDuplicated(rows), nrow(x) == 240L, all(is.finite(x)))
  tests <- vapply(seq_len(ncol(x)), function(j) {
    v <- x[, j]
    if (max(v) == min(v)) return(c(W = NA_real_, p = NA_real_))
    test <- stats::shapiro.test(v)
    c(W = unname(test$statistic), p = test$p.value)
  }, numeric(2L))
  data.frame(feature = seq_len(ncol(x)), n_recordings = nrow(x), W = tests[1L, ], p = tests[2L, ],
             row.names = NULL)
}

classes <- c("M", "N")
tests <- setNames(lapply(c(13L, 14L), run_letter), classes)
all_tests <- do.call(rbind, lapply(classes, function(letter_name) {
  data.frame(letter = letter_name, tests[[letter_name]], row.names = NULL)
}))
write.csv(all_tests, file.path(out, "ISOLET_normality_all240_pvalues.csv"), row.names = FALSE, na = "NA")

for (k in classes) {
  p <- tests[[k]]$p
  rejected <- sum(p < .05, na.rm = TRUE)
  cat(sprintf("%s   %d of %d features below 0.05 (%.1f%%)\n",
              k, rejected, length(p), 100 * rejected / length(p)))
}
