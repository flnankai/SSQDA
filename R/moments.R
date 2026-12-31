# Modified Weiszfeld iteration. At a data point the subgradient contains
# a ball whose radius equals the multiplicity of that point.
.spatial_median <- function(x) {
    mu <- colMeans(x)
    scale <- max(1, stats::median(sqrt(rowSums(sweep(x, 2, mu)^2))))
    for (i in seq_len(1000L)) {
        residual <- sweep(x, 2, mu)
        distance <- sqrt(rowSums(residual^2))
        keep <- distance > 16 * .Machine$double.eps * scale
        if (!any(keep)) return(mu)
        direction <- colSums(residual[keep, , drop = FALSE] / distance[keep])
        length_d <- sqrt(sum(direction^2))
        if (length_d <= sum(!keep)) return(mu)
        step <- direction * (1 - sum(!keep) / length_d) / sum(1 / distance[keep])
        mu <- mu + step
        if (sqrt(sum(step^2)) <= 1e-9 * scale) return(mu)
    }
    stop("The spatial median did not converge in 1000 iterations.")
}

.huber_location <- function(z, a) {
    m <- mean(z)
    if (max(abs(z - m)) <= a) return(m)
    n <- length(z)
    if (n %% 2L == 0L) {
        middle <- n %/% 2L + 0:1
        pair <- sort.int(z, partial = middle)[middle]
        if (diff(pair) >= 2 * a) return(mean(pair))
    }
    lo <- min(z)
    hi <- max(z)
    for (i in seq_len(64L)) {
        mid <- lo + (hi - lo) / 2
        if (mid == lo || mid == hi) break
        if (sum(pmax(-a, pmin(a, z - mid))) > 0) lo <- mid else hi <- mid
    }
    lo + (hi - lo) / 2
}

.ss_moments <- function(x) {
    mu <- .spatial_median(x)
    w <- sweep(x, 2, mu)
    r <- sqrt(rowSums(w^2))
    r[r == 0] <- 1
    shape <- crossprod(w / r) / nrow(w)
    pilot <- max(apply(w, 2, stats::mad, constant = 1)) /
        (sqrt(3 / 5) * stats::qt(0.75, df = 5))
    if (pilot <= .Machine$double.eps * max(1, abs(w))) {
        pilot <- max(sqrt(max(colMeans(w^2))), .Machine$double.eps)
    }
    ratio <- sqrt(nrow(x) / log(max(ncol(x), 2L)))
    first <- apply(w, 2, .huber_location, a = pilot * ratio)
    second <- apply(w^2, 2, .huber_location, a = sqrt(8) * pilot^2 * ratio)
    trace <- sum(pmax(second - first^2, 0))
    list(mu = mu, cov = trace * shape, trace = trace)
}

# The nonzero eigenvalues of the two products agree, so the symmetric
# determinant can also be evaluated when S1 is singular.
.logdet <- function(S1, D) {
    if (!any(D != 0)) return(0)
    eig <- eigen(S1, symmetric = TRUE)
    root <- sweep(eig$vectors, 2, sqrt(pmax(eig$values, 0)), "*")
    B <- diag(nrow(S1)) + crossprod(root, D %*% root)
    sum(log(pmax(eigen(B, symmetric = TRUE, only.values = TRUE)$values, 1e-8)))
}
