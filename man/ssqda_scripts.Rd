\name{ssqda_scripts}
\alias{ssqda_scripts}
\title{Locate or copy the simulation and ISOLET scripts}
\description{
Access the replication files installed with SSQDA. Use a writable copy to
build the study kernels and store outputs. No experiments are started.
}
\usage{
ssqda_scripts(dest = NULL)
}
\arguments{
\item{dest}{Path of a new directory. Omit to locate the installed files.}
}
\value{The path to the installed scripts or the new copy.}
\details{
The replication directory includes the classifier implementations, fixed
Model 3 inputs, simulation drivers, ISOLET analyses and dependency list.
See the README files for commands and the data source.
}
\examples{
ssqda_scripts()
}
