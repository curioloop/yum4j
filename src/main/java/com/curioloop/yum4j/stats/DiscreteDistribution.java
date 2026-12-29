package com.curioloop.yum4j.stats;

/**
 * Marker interface for discrete distributions.
 *
 * <p>{@link #logPdf(double)} is interpreted as the log probability mass;
 * inputs not in the support return {@link Double#NEGATIVE_INFINITY}.
 * Batch sampling writes whole-number {@code double} values. For unbounded
 * counts the far endpoint (lower probability one or upper probability zero)
 * throws {@link ArithmeticException}; finite ranges use their endpoint.
 */
public interface DiscreteDistribution extends Distribution {
}
