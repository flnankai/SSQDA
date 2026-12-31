\name{ssqda}
\alias{ssqda}
\alias{predict.ssqda}
\alias{print.ssqda}
\title{Spatial-sign based sparse quadratic discriminant analysis}
\description{
Fit quadratic discriminant rules from spatial medians, spatial signs
and coordinatewise Huber estimates of the covariance trace.
For more than two classes each rule compares one class to the first.
}
\usage{
ssqda(x, y, c_D = c(1, 0.8, 0.6, 0.4, 0.2, 0.1, 0.05),
      c_beta = c(1, 0.8, 0.6, 0.4, 0.2, 0.1),
      folds = 5L, foldid = NULL, priors = NULL,
      standardize = FALSE, tol = 1e-6, maxit = 10000L)

\method{predict}{ssqda}(object, newdata, type = c("class", "score"), ...)

\method{print}{ssqda}(x, ...)
}
\arguments{
\item{x}{A numeric matrix or data frame with observations in rows
and predictors in columns. For printing, an object of class \code{ssqda}.}
\item{y}{One class label per observation. Factor level order defines the
reference class and the order of the comparisons. Each class needs at least
two fitting observations.}
\item{c_D, c_beta}{Distinct fractions in \eqn{[0,1]} for the matrix and
vector penalties. Supply one value for each to skip cross-validation.}
\item{folds}{Number of stratified folds when \code{foldid} is omitted.
Set the random seed before fitting for reproducible folds.}
\item{foldid}{Optional fold labels, one per row. Each validation fold must
represent every class and leave at least two fitting rows in each class.}
\item{priors}{Positive class probabilities summing to one, in class order
or named by class. The default is equal probabilities.}
\item{standardize}{Center and scale each predictor using the fitting rows
of each comparison. A constant predictor uses unit scale.}
\item{tol}{Tolerance for the normalized primal constraints and duality gap.}
\item{maxit}{Maximum number of basis changes in each constrained solve.}
\item{object}{An object returned by \code{ssqda}.}
\item{newdata}{A numeric matrix or data frame of new rows. Named columns
are matched to the training names if both sets are named. Otherwise supply
the original order.}
\item{type}{Return predicted labels or the matrix of discriminant scores.}
\item{...}{Reserved for S3 compatibility.}
}
\details{
For each class the scatter estimate is the mean outer product of the
spatial signs about the spatial median, multiplied by the estimated trace.
The trace sums positive parts of robust second moments minus squared robust
first moments. The Huber thresholds use the largest marginal median absolute
deviation calibrated to a variance-one Student variable with five degrees
of freedom. The determinant calculation floors eigenvalues at \eqn{10^{-8}}.

The coefficient programs minimize the entrywise absolute sum. The matrix
penalty is \code{c_D} times the largest absolute difference between the two
estimated scatter matrices. The linear penalty is \code{c_beta} times
the largest absolute difference between the two spatial medians.
For each comparison, candidate pairs are evaluated with \code{c_beta}
varying fastest. The candidate with the fewest total validation mistakes
and a successful refit wins, breaking ties by grid order. A solve that
fails the tolerance checks makes that candidate ineligible. The function
stops if no pair succeeds.

The R solver returns a certified basic solution and does not perform a
secondary minimum-norm optimization among tied optima. The study scripts
use the original numerical backends and study-specific tuning rules.
}
\value{
\code{ssqda} returns an object with \code{classes}, \code{priors},
\code{pairs}, \code{foldid}, \code{p}, \code{features} and \code{standardize}.
Each entry in \code{pairs} contains the symmetric matrix \code{D},
linear coefficient \code{beta}, \code{logdet}, locations \code{mu1} and
\code{mu2}, estimated traces, preprocessing values, prior adjustment,
penalty fractions, absolute penalties and the candidate \code{grid}.
The errors column is missing for failed paths or when cross-validation
was skipped.

\code{predict} returns a factor for \code{type = "class"} or a matrix
with one column per class for \code{type = "score"}. The first score is
zero. The smallest score wins, with the last class in level order winning
ties. \code{print} returns its argument invisibly.
}
\references{
Shen, A. and Feng, L. Spatial-Sign based High Dimensional Sparse Quadratic
Discriminant Analysis.
}
\seealso{\code{\link{ssqda_scripts}}}
\examples{
x <- rbind(c(0, 0), c(0, 1), c(1, 0), c(1, 1),
           c(3, 2), c(3, 4), c(5, 2), c(5, 4))
y <- rep(c("A", "B"), each = 4)
fit <- ssqda(x, y, c_D = 0.5, c_beta = 0.5)
predict(fit, rbind(c(0, 1), c(4, 3)))
predict(fit, x, type = "score")
cv <- ssqda(x, y, foldid = rep(1:2, 4))
print(cv)
}
