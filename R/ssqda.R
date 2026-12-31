.as_features <- function(x) {
    if (is.data.frame(x)) x <- as.matrix(x)
    if (!is.matrix(x) || !is.numeric(x) || !nrow(x) || !ncol(x) ||
        any(!is.finite(x))) stop("Supply a nonempty finite numeric matrix or data frame.")
    if (anyDuplicated(colnames(x))) stop("Feature names must be unique.")
    storage.mode(x) <- "double"
    x
}

.check_integer <- function(x, name, minval) {
    if (!is.numeric(x) || length(x) != 1L || !is.finite(x) ||
        x < minval || x >= .Machine$integer.max || x != floor(x))
        stop(name, " must be an integer of at least ", minval, ".")
    as.integer(x)
}

.fold_ids <- function(y, folds, foldid) {
    if (is.null(foldid)) {
        folds <- .check_integer(folds, "folds", 2L)
        if (min(table(y)) < folds) stop("Reduce 'folds' to the smallest class size or less.")
        foldid <- integer(length(y))
        for (idx in split(seq_along(y), y)) {
            foldid[idx] <- sample(rep_len(seq_len(folds), length(idx)))
        }
    }
    if (length(foldid) != length(y) || anyNA(foldid) || !is.null(dim(foldid)))
        stop("Supply one nonmissing fold ID per row.")
    foldid <- match(foldid, unique(foldid))
    counts <- table(y, foldid)
    if (ncol(counts) < 2L || any(counts == 0) || any(rowSums(counts) - counts < 2L))
        stop("Each fold needs both a validation row and at least two fitting rows per class.")
    foldid
}

# The first class is the reference for every pair. Each preprocessing
# transformation is learned from a single fitting split of that pair.
.pair_data <- function(x, second, standardize) {
    center <- numeric(ncol(x))
    scale <- rep(1, ncol(x))
    if (standardize) {
        center <- colMeans(x)
        scale <- apply(x, 2, stats::sd)
        scale[scale == 0] <- 1
        x <- sweep(sweep(x, 2, center), 2, scale, "/")
    }
    a <- .ss_moments(x[!second, , drop = FALSE])
    b <- .ss_moments(x[second, , drop = FALSE])
    list(center = center, scale = scale, a = a, b = b,
         d_max = max(abs(a$cov - b$cov)), b_max = max(abs(b$mu - a$mu)))
}

.quadratic_fit <- function(z, ratio, tol, maxit) {
    D <- .solve_D(z$a$cov, z$b$cov, ratio * z$d_max, tol, maxit)
    if (is.null(D)) return(NULL)
    list(D = D, logdet = .logdet(z$a$cov, D))
}

.linear_fit <- function(z, ratio, tol, maxit) {
    .solve_beta(z$b$cov, z$b$mu - z$a$mu, ratio * z$b_max, tol, maxit)
}

.quadratic_score <- function(x, fit) {
    rowSums((x %*% fit$D) * x) - fit$logdet
}

.fold_loss <- function(x, second, train, grid, offset, standardize, tol, maxit) {
    z <- .pair_data(x[train, , drop = FALSE], second[train], standardize)
    v <- sweep(sweep(x[!train, , drop = FALSE], 2, z$center), 2, z$scale, "/")
    w <- sweep(v, 2, z$a$mu)
    u <- sweep(v, 2, (z$a$mu + z$b$mu) / 2)
    # Each of the two constrained programs is solved once per penalty.
    quad <- lapply(unique(grid$c_D), function(ratio) {
        fit <- .quadratic_fit(z, ratio, tol, maxit)
        if (!is.null(fit)) .quadratic_score(w, fit) + offset
    })
    linear <- lapply(unique(grid$c_beta), function(ratio) {
        b <- .linear_fit(z, ratio, tol, maxit)
        if (!is.null(b)) drop(2 * u %*% b)
    })
    k <- match(grid$c_D, unique(grid$c_D))
    j <- match(grid$c_beta, unique(grid$c_beta))
    vapply(seq_len(nrow(grid)), function(i) {
        q <- quad[[k[i]]]
        l <- linear[[j[i]]]
        if (is.null(q) || is.null(l)) return(NA_real_)
        sum((q <= l) != second[!train])
    }, numeric(1))
}

.fit_pair <- function(x, second, grid, foldid, offset, standardize, tol, maxit) {
    grid$errors <- NA_real_
    order_fit <- 1L
    if (nrow(grid) > 1L) {
        losses <- vapply(unique(foldid), function(f) {
            .fold_loss(x, second, foldid != f, grid, offset, standardize, tol, maxit)
        }, numeric(nrow(grid)))
        grid$errors <- rowSums(losses)
        order_fit <- order(grid$errors, seq_len(nrow(grid)), na.last = NA)
    }
    z <- .pair_data(x, second, standardize)
    failed_d <- failed_b <- numeric()
    for (i in order_fit) {
        d <- grid$c_D[i]
        b <- grid$c_beta[i]
        if (d %in% failed_d || b %in% failed_b) next
        quad <- .quadratic_fit(z, d, tol, maxit)
        if (is.null(quad)) {
            failed_d <- c(failed_d, d)
            next
        }
        beta <- .linear_fit(z, b, tol, maxit)
        if (is.null(beta)) {
            failed_b <- c(failed_b, b)
            next
        }
        return(list(D = quad$D, beta = beta, logdet = quad$logdet,
                    mu1 = z$a$mu, mu2 = z$b$mu, trace = c(z$a$trace, z$b$trace),
                    center = z$center, scale = z$scale, offset = offset,
                    c_D = d, c_beta = b, lambda_D = z$d_max * d,
                    lambda_beta = z$b_max * b, grid = grid))
    }
    stop("No penalty pair gave certified fits on all required samples. ",
         "Consider larger penalties or a higher maxit.")
}

ssqda <- function(x, y, c_D = c(1, 0.8, 0.6, 0.4, 0.2, 0.1, 0.05),
                  c_beta = c(1, 0.8, 0.6, 0.4, 0.2, 0.1),
                  folds = 5L, foldid = NULL, priors = NULL,
                  standardize = FALSE, tol = 1e-6, maxit = 10000L) {
    x <- .as_features(x)
    if (!is.atomic(y) || !is.null(dim(y)) || length(y) != nrow(x) || anyNA(y))
        stop("Supply one nonmissing class label per row.")
    y <- if (is.factor(y)) droplevels(y) else factor(y)
    classes <- levels(y)
    k <- length(classes)
    if (k < 2L || min(table(y)) < 2L) stop("Use at least two classes and two rows per class.")
    if (is.null(priors)) priors <- rep(1 / k, k)
    if (!is.null(names(priors))) {
        if (anyDuplicated(names(priors)) || !setequal(names(priors), classes))
            stop("Named priors must match the class labels.")
        priors <- priors[classes]
    }
    if (!is.numeric(priors) || length(priors) != k || any(!is.finite(priors)) ||
        any(priors <= 0) || abs(sum(priors) - 1) > 1e-8)
        stop("Supply one positive prior per class, summing to one.")
    names(priors) <- classes
    for (g in list(c_D, c_beta)) {
        if (!is.numeric(g) || !length(g) || any(!is.finite(g)) ||
            any(g < 0 | g > 1) || anyDuplicated(g))
            stop("Use distinct penalty fractions between zero and one for each grid.")
    }
    if (!is.logical(standardize) || length(standardize) != 1L || is.na(standardize))
        stop("'standardize' must be TRUE or FALSE.")
    if (!is.numeric(tol) || length(tol) != 1L || !is.finite(tol) || tol <= 0 || tol >= 1)
        stop("'tol' must lie strictly between zero and one.")
    maxit <- .check_integer(maxit, "maxit", 1L)
    grid <- data.frame(c_D = rep(c_D, each = length(c_beta)),
                       c_beta = rep(c_beta, times = length(c_D)))
    foldid <- if (nrow(grid) > 1L) .fold_ids(y, folds, foldid) else NULL
    pairs <- lapply(seq.int(2L, k), function(j) {
        idx <- y %in% classes[c(1L, j)]
        .fit_pair(x[idx, , drop = FALSE], y[idx] == classes[j], grid, foldid[idx],
                  2 * (log(priors[1L]) - log(priors[j])), standardize, tol, maxit)
    })
    names(pairs) <- classes[-1L]
    structure(list(classes = classes, priors = priors, pairs = pairs, foldid = foldid,
                   p = ncol(x), features = colnames(x), standardize = standardize),
              class = "ssqda")
}

predict.ssqda <- function(object, newdata, type = c("class", "score"), ...) {
    type <- match.arg(type)
    x <- .as_features(newdata)
    if (ncol(x) != object$p) stop("The number of features differs from the training data.")
    if (!is.null(object$features) && !is.null(colnames(x))) {
        if (!setequal(object$features, colnames(x))) stop("Feature names differ from training.")
        x <- x[, object$features, drop = FALSE]
    }
    scores <- matrix(0, nrow(x), length(object$classes),
                     dimnames = list(rownames(x), object$classes))
    for (j in seq_along(object$pairs)) {
        fit <- object$pairs[[j]]
        v <- sweep(sweep(x, 2, fit$center), 2, fit$scale, "/")
        w <- sweep(v, 2, fit$mu1)
        u <- sweep(v, 2, (fit$mu1 + fit$mu2) / 2)
        scores[, j + 1L] <- .quadratic_score(w, fit) -
            drop(2 * u %*% fit$beta) + fit$offset
    }
    if (type == "score") return(scores)
    factor(object$classes[max.col(-scores, ties.method = "last")], levels = object$classes)
}

print.ssqda <- function(x, ...) {
    cat("SSQDA with", x$p, "features. Reference class:", x$classes[1L], "\n")
    print(data.frame(class = x$classes[-1L],
                     c_D = vapply(x$pairs, function(f) f$c_D, numeric(1)),
                     c_beta = vapply(x$pairs, function(f) f$c_beta, numeric(1))),
          row.names = FALSE)
    invisible(x)
}
