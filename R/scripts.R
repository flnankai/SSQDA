ssqda_scripts <- function(dest = NULL) {
    src <- system.file("reproduction", package = "SSQDA", mustWork = TRUE)
    if (is.null(dest)) return(src)
    if (!is.character(dest) || length(dest) != 1L || is.na(dest) || !nzchar(dest))
        stop("Supply a single directory path.")
    if (file.exists(dest)) stop("Choose a new directory to avoid overwriting files.")
    if (!dir.create(dest, recursive = TRUE)) stop("Could not create directory.")
    files <- list.files(src, full.names = TRUE, no.. = TRUE)
    if (!all(file.copy(files, dest, recursive = TRUE)))
        stop("Some replication files could not be copied.")
    normalizePath(dest, winslash = "/", mustWork = TRUE)
}
