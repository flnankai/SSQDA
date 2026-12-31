# Solve min ||x||_1 subject to ||Kx - b||_inf <= lambda, with K symmetric.
# The dual maximizes b'y - lambda ||y||_1 under ||Ky||_inf <= 1.
# Start at y = 0. A basis consists of the support of y (rows) and signed
# constraints on Ky (columns). H is the inverse of K[rows, cols].
.dantzig_basis <- function(b, lambda, block, product, tol, maxit) {
    rows <- cols <- integer()
    signs <- bounds <- numeric()
    H <- matrix(0, 0L, 0L)
    eps <- 64 * .Machine$double.eps
    for (iter in seq_len(maxit + 1)) {
        # Periodic refactorization limits error from rank-one updates.
        if (iter %% 64L == 0L) {
            H <- tryCatch(solve(block(rows, cols)), error = function(e) NULL)
            if (is.null(H)) return(NULL)
        }
        x <- drop(H %*% (b[rows] - lambda * bounds))
        y <- drop(crossprod(H, signs))
        residual <- b - product(cols, x)
        if (!all(is.finite(c(residual, y)))) return(NULL)
        r <- which.max(abs(residual))
        if (abs(residual[r]) <= lambda + tol) {
            return(list(cols = cols, x = x, rows = rows, y = y,
                        pivots = iter - 1L))
        }
        if (iter > maxit || r %in% rows) return(NULL)

        # Increase y[r] in the direction of the largest primal violation,
        # keeping the existing tight dual constraints at their bounds.
        s <- sign(residual[r])
        q <- drop(block(r, cols) %*% H)
        direction <- product(c(rows, r), c(-s * q, s))
        direction[cols] <- 0
        dual <- product(rows, y)
        if (!all(is.finite(c(direction, dual)))) return(NULL)

        # Stop at the first new tight constraint or a change of sign in y.
        candidates <- which(abs(direction) > eps)
        leaving <- which(bounds * s * q > eps)
        if (!length(candidates) && !length(leaving)) {
            return(list(ray = c(-s * q, s), rows = c(rows, r),
                        pivots = iter - 1L))
        }
        hit <- Inf
        if (length(candidates)) {
            d <- direction[candidates]
            ratios <- pmax(0, 1 - sign(d) * dual[candidates]) / abs(d)
            j <- which.min(ratios)
            hit <- ratios[j]
            col <- candidates[j]
        }
        if (length(leaving)) {
            ratios <- pmax(0, y[leaving] / (s * q[leaving]))
            j <- which.min(ratios)
            if (ratios[j] <= hit) {
                out <- leaving[j]
                pivot <- q[out]
                q[out] <- q[out] - 1
                H <- H - tcrossprod(H[, out], q / pivot)
                rows[out] <- r
                bounds[out] <- s
                next
            }
        }
        # Border the basis by the new row and column, using its Schur complement.
        v <- drop(H %*% block(rows, col))
        pivot <- s * direction[col]
        H <- rbind(cbind(H + tcrossprod(v, q / pivot), -v / pivot),
                   c(-q, 1) / pivot)
        rows <- c(rows, r)
        cols <- c(cols, col)
        bounds <- c(bounds, s)
        signs <- c(signs, sign(direction[col]))
    }
    NULL
}

# Generate rows and columns for sparse solutions. For large working sets,
# apply K directly, without allocating a dense Kronecker product.
.dantzig_lp <- function(b, lambda, block, multiply, tol, maxit) {
    n <- length(b)
    largest <- function(v, k) {
        idx <- which(v > 0)
        if (length(idx) <= k) return(idx)
        idx[order(v[idx], decreasing = TRUE)[seq_len(k)]]
    }
    pool <- largest(abs(b) - lambda, 128L)
    repeat {
        if (length(pool) <= 1536L) {
            K <- block(pool, pool)
            subblock <- function(i, j) K[i, j, drop = FALSE]
            product <- function(j, z) drop(K[, j, drop = FALSE] %*% z)
        } else {
            subblock <- function(i, j) block(pool[i], pool[j])
            product <- function(j, z) multiply(pool[j], z)[pool]
        }
        ans <- .dantzig_basis(b[pool], lambda, subblock, product, tol, maxit)
        if (is.null(ans)) return(NULL)
        maxit <- maxit - ans$pivots
        rows <- pool[ans$rows]
        if (!is.null(ans$ray)) {
            # A ray of the restricted dual may hit an omitted constraint.
            excess <- abs(multiply(rows, ans$ray)) - 64 * .Machine$double.eps
        } else {
            cols <- pool[ans$cols]
            residual <- abs(b - multiply(cols, ans$x))
            dual <- abs(multiply(rows, ans$y))
            if (!all(is.finite(c(residual, dual)))) return(NULL)
            # Rescaling gives a feasible dual for the full, unrestricted LP.
            lower <- (sum(b[rows] * ans$y) - lambda * sum(abs(ans$y))) /
                max(1, dual)
            objective <- sum(abs(ans$x))
            if (max(residual) <= lambda + tol &&
                abs(objective - lower) <= tol * max(1, objective)) {
                x <- numeric(n)
                x[cols] <- ans$x
                return(x)
            }
            excess <- pmax(residual - lambda - tol, dual - 1 - tol / 2)
        }
        excess[pool] <- 0
        add <- largest(excess, max(64L, length(pool)))
        if (!length(add) || maxit <= 0) return(NULL)
        pool <- c(pool, add)
    }
}

.solve_beta <- function(S2, delta, lambda, tol = 1e-6, maxit = 10000L) {
    b <- max(abs(delta))
    if (lambda >= b) return(numeric(length(delta)))
    scale <- max(abs(S2))
    if (scale == 0) return(NULL)
    K <- S2 / scale
    block <- function(i, j) K[i, j, drop = FALSE]
    multiply <- function(j, z) drop(K[, j, drop = FALSE] %*% z)
    x <- .dantzig_lp(delta / b, lambda / b, block, multiply, tol, maxit)
    if (is.null(x)) return(NULL)
    beta <- x * b / scale
    if (all(is.finite(beta))) beta else NULL
}

.solve_D <- function(S1, S2, lambda, tol = 1e-6, maxit = 10000L) {
    # Symmetrizing any feasible A preserves feasibility and cannot increase
    # the elementwise l1 objective. Thus we can solve on symmetric matrices.
    # Store each off-diagonal pair as x_ij = 2 A_ij so ||x||_1 = ||vec(A)||_1.
    p <- nrow(S1)
    target <- S1 - S2
    b <- max(abs(target))
    if (lambda >= b) return(matrix(0, p, p))
    m1 <- max(abs(S1))
    m2 <- max(abs(S2))
    if (m1 == 0 || m2 == 0) return(NULL)
    U <- S1 / m1
    V <- S2 / m2
    index <- which(upper.tri(target, diag = TRUE))
    i <- (index - 1L) %% p + 1L
    j <- (index - 1L) %/% p + 1L
    unpack <- function(ids, z) {
        A <- matrix(0, p, p)
        A[index[ids]] <- z
        (A + t(A)) / 2
    }
    # Entries of the symmetric map x -> upper((U A V + V A U) / 2).
    block <- function(rows, cols) {
        r <- i[rows]
        s <- j[rows]
        a <- i[cols]
        d <- j[cols]
        (U[r, a, drop = FALSE] * V[s, d, drop = FALSE] +
         U[r, d, drop = FALSE] * V[s, a, drop = FALSE] +
         V[r, a, drop = FALSE] * U[s, d, drop = FALSE] +
         V[r, d, drop = FALSE] * U[s, a, drop = FALSE]) / 4
    }
    multiply <- function(ids, z) {
        A <- U %*% unpack(ids, z) %*% V
        (A + t(A))[index] / 2
    }
    x <- .dantzig_lp(target[index] / b, lambda / b, block, multiply, tol, maxit)
    if (is.null(x)) return(NULL)
    D <- unpack(seq_along(x), x * b / m1 / m2)
    if (all(is.finite(D))) D else NULL
}

