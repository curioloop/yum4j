package com.curioloop.yum4j.stats.tool;

import com.curioloop.yum4j.linalg.blas.BLAS;
import com.curioloop.yum4j.math.VectorOps;
import com.curioloop.yum4j.stats.BetaDistribution;
import com.curioloop.yum4j.stats.NormalDistribution;
import com.curioloop.yum4j.stats.StudentsTDistribution;

import java.util.Arrays;

/**
 * Pearson, Spearman, and Kendall correlation coefficients with p-values.
 *
 * <p>The scalar methods mirror the core SciPy {@code scipy.stats} behavior for
 * one-dimensional numeric inputs. Missing values are rejected by default; use
 * {@link MissingPolicy#DROP} to run a pairwise-complete calculation.</p>
 *
 * @param statistic correlation coefficient
 * @param pValue p-value for the selected alternative hypothesis
 */
public record Correlation(double statistic, double pValue) {

    private static final NormalDistribution STANDARD_NORMAL = new NormalDistribution();

    /**
     * Reusable working storage for sequential scalar, rolling window, and matrix calls. Buffers
     * grow on demand; results never alias them. Not safe for concurrent use.
     */
    public static final class Scratch {
        private int[] order, merge, rightRank;
        private double[] left, right, leftRanks, rightRanks, counts, normalized;
        private boolean[] valid;

        private void prepareOrder(int length) {
            if (order == null || order.length < length) {
                order = new int[length];
                merge = new int[length + 1];
            }
            for (int i = 0; i < length; i++) order[i] = i;
        }

        private static double[] ensure(double[] buffer, int length) {
            return buffer == null || buffer.length < length ? new double[length] : buffer;
        }

        private void preparePair(int length) {
            left = ensure(left, length);
            right = ensure(right, length);
        }
    }

    /** Direction of the alternative hypothesis. */
    public enum Alternative {
        TWO_SIDED,
        LESS,
        GREATER
    }

    /** Kendall tau normalization variant. */
    public enum KendallVariant {
        B,
        C
    }

    /** Kendall p-value method. */
    public enum KendallMethod {
        AUTO,
        ASYMPTOTIC,
        EXACT
    }

    /** Row-major pairwise correlation and p-value matrices. */
    public record Matrix(double[] statistic, double[] pValue, int variables) {
        public Matrix {
            if (variables <= 0) throw new IllegalArgumentException("variables must be positive");
            if (statistic.length != variables * variables) {
                throw new IllegalArgumentException("statistic length must equal variables * variables");
            }
            if (pValue.length != variables * variables) {
                throw new IllegalArgumentException("pValue length must equal variables * variables");
            }
        }

        public double statistic(int row, int column) {
            return statistic[row * variables + column];
        }

        public double pValue(int row, int column) {
            return pValue[row * variables + column];
        }
    }

    public static Correlation pearson(double[] left, double[] right) {
        return pearson(left, right, Alternative.TWO_SIDED, MissingPolicy.RAISE);
    }

    public static Correlation pearson(double[] left, double[] right, Alternative alternative) {
        return pearson(left, right, alternative, MissingPolicy.RAISE);
    }

    public static Correlation pearson(double[] left, double[] right, Alternative alternative, MissingPolicy missing) {
        PairedData data = pairedData(left, right, missing, missing == MissingPolicy.DROP ? new Scratch() : null);
        return pearsonChecked(data.left, data.right, data.length, alternative);
    }

    /** Two-sided Pearson correlation on the same window of both arrays, rejecting non-finite pairs. */
    public static Correlation pearson(double[] left, double[] right, int offset, int length, Scratch scratch) {
        return pearson(left, right, offset, length, Alternative.TWO_SIDED, MissingPolicy.RAISE, scratch);
    }

    /** Pearson correlation on {@code [offset, offset + length)} of both arrays. */
    public static Correlation pearson(double[] left, double[] right, int offset, int length,
                                 Alternative alternative, MissingPolicy missing, Scratch scratch) {
        PairedData data = pairedData(left, right, offset, length, missing, scratch);
        return pearsonChecked(data.left, data.right, data.length, alternative);
    }

    public static Correlation spearman(double[] left, double[] right) {
        return spearman(left, right, Alternative.TWO_SIDED, MissingPolicy.RAISE);
    }

    public static Correlation spearman(double[] left, double[] right, Alternative alternative) {
        return spearman(left, right, alternative, MissingPolicy.RAISE);
    }

    public static Correlation spearman(double[] left, double[] right, Alternative alternative, MissingPolicy missing) {
        return spearman(left, right, alternative, missing, new Scratch());
    }

    public static Correlation spearman(double[] left, double[] right, Alternative alternative, MissingPolicy missing,
                                  Scratch scratch) {
        PairedData data = pairedData(left, right, missing, scratch);
        return spearmanChecked(data.left, data.right, data.length, alternative, scratch);
    }

    /** Two-sided Spearman correlation on the same window of both arrays, rejecting non-finite pairs. */
    public static Correlation spearman(double[] left, double[] right, int offset, int length, Scratch scratch) {
        return spearman(left, right, offset, length, Alternative.TWO_SIDED, MissingPolicy.RAISE, scratch);
    }

    /** Spearman correlation with ranks computed within {@code [offset, offset + length)}. */
    public static Correlation spearman(double[] left, double[] right, int offset, int length,
                                  Alternative alternative, MissingPolicy missing, Scratch scratch) {
        PairedData data = pairedData(left, right, offset, length, missing, scratch);
        return spearmanChecked(data.left, data.right, data.length, alternative, scratch);
    }

    private static Correlation spearmanChecked(double[] left, double[] right, int length, Alternative alternative,
                                           Scratch scratch) {
        scratch.leftRanks = Scratch.ensure(scratch.leftRanks, length);
        scratch.rightRanks = Scratch.ensure(scratch.rightRanks, length);
        rankAverage(left, length, scratch, scratch.leftRanks);
        rankAverage(right, length, scratch, scratch.rightRanks);
        double statistic = pearsonStatistic(scratch.leftRanks, scratch.rightRanks, length);
        if (Double.isNaN(statistic)) return new Correlation(Double.NaN, Double.NaN);
        double pValue = spearmanPValue(statistic, length, alternative);
        return new Correlation(statistic, pValue);
    }

    public static Correlation kendall(double[] left, double[] right) {
        return kendall(left, right, KendallVariant.B, KendallMethod.AUTO, Alternative.TWO_SIDED, MissingPolicy.RAISE);
    }

    public static Correlation kendall(double[] left, double[] right, Alternative alternative) {
        return kendall(left, right, KendallVariant.B, KendallMethod.AUTO, alternative, MissingPolicy.RAISE);
    }

    public static Correlation kendall(double[] left, double[] right, KendallVariant variant,
                                 KendallMethod method, Alternative alternative, MissingPolicy missing) {
        return kendall(left, right, variant, method, alternative, missing, new Scratch());
    }

    public static Correlation kendall(double[] left, double[] right, KendallVariant variant, KendallMethod method,
                                 Alternative alternative, MissingPolicy missing, Scratch scratch) {
        PairedData data = pairedData(left, right, missing, scratch);
        return kendallChecked(data.left, data.right, data.length, variant, method, alternative, scratch);
    }

    /** Two-sided Kendall tau-b with automatic p-value selection, rejecting non-finite pairs. */
    public static Correlation kendall(double[] left, double[] right, int offset, int length, Scratch scratch) {
        return kendall(left, right, offset, length, KendallVariant.B, KendallMethod.AUTO,
                Alternative.TWO_SIDED, MissingPolicy.RAISE, scratch);
    }

    /** Kendall correlation on {@code [offset, offset + length)} of both arrays. */
    public static Correlation kendall(double[] left, double[] right, int offset, int length,
                                 KendallVariant variant, KendallMethod method, Alternative alternative,
                                 MissingPolicy missing, Scratch scratch) {
        PairedData data = pairedData(left, right, offset, length, missing, scratch);
        return kendallChecked(data.left, data.right, data.length, variant, method, alternative, scratch);
    }

    public static Matrix pearson(double[] data, int observations, int variables) {
        return pearson(data, observations, variables, Alternative.TWO_SIDED, MissingPolicy.RAISE);
    }

    public static Matrix pearson(double[] data, int observations, int variables,
                                       Alternative alternative, MissingPolicy missing) {
        checkMatrix(data, observations, variables);
        MissingPolicy policy = missingPolicy(missing);
        checkMatrixMissingPolicy(data, policy);
        if (observations > 2 && completeMatrixFastPath(data, policy)) {
            return pearsonCompleteMatrix(data, observations, variables, alternative);
        }
        return pairwiseChecked(data, observations, variables, alternative, policy, new Scratch(),
                (x, y, n, alt, work) -> pearsonChecked(x, y, n, alt));
    }

    public static Matrix spearman(double[] data, int observations, int variables) {
        return spearman(data, observations, variables, Alternative.TWO_SIDED, MissingPolicy.RAISE);
    }

    public static Matrix spearman(double[] data, int observations, int variables,
                                        Alternative alternative, MissingPolicy missing) {
        return spearman(data, observations, variables, alternative, missing, new Scratch());
    }

    public static Matrix spearman(double[] data, int observations, int variables,
                                        Alternative alternative, MissingPolicy missing, Scratch scratch) {
        checkMatrix(data, observations, variables);
        MissingPolicy policy = missingPolicy(missing);
        checkMatrixMissingPolicy(data, policy);
        if (observations > 2 && completeMatrixFastPath(data, policy)) {
            return spearmanCompleteMatrix(data, observations, variables, alternative, scratch);
        }
        return pairwiseChecked(data, observations, variables, alternative, policy, scratch, Correlation::spearmanChecked);
    }

    public static Matrix kendall(double[] data, int observations, int variables) {
        return kendall(data, observations, variables, Alternative.TWO_SIDED, MissingPolicy.RAISE);
    }

    public static Matrix kendall(double[] data, int observations, int variables,
                                       Alternative alternative, MissingPolicy missing) {
        return kendall(data, observations, variables, alternative, missing, new Scratch());
    }

    public static Matrix kendall(double[] data, int observations, int variables,
                                       Alternative alternative, MissingPolicy missing, Scratch scratch) {
        checkMatrix(data, observations, variables);
        MissingPolicy policy = missingPolicy(missing);
        checkMatrixMissingPolicy(data, policy);
        return pairwiseChecked(data, observations, variables, alternative, policy, scratch,
                (x, y, n, alt, work) -> kendallChecked(x, y, n, KendallVariant.B, KendallMethod.AUTO, alt, work));
    }

    private interface PairwiseFunction {
        Correlation compute(double[] left, double[] right, int length, Alternative alternative, Scratch scratch);
    }

    private static Matrix pairwiseChecked(double[] data, int observations, int variables,
                                                Alternative alternative, MissingPolicy missing,
                                                Scratch scratch, PairwiseFunction function) {
        scratch.preparePair(observations);
        double[] statistic = new double[variables * variables];
        double[] pValue = new double[variables * variables];
        for (int row = 0; row < variables; row++) {
            if (missing != MissingPolicy.DROP) {
                BLAS.dcopy(observations, data, row, variables, scratch.left, 0, 1);
            }
            for (int column = row; column < variables; column++) {
                int offset = row * variables + column;
                if (row == column) {
                    statistic[offset] = 1.0;
                    pValue[offset] = 0.0;
                } else {
                    int length = observations;
                    if (missing == MissingPolicy.DROP) {
                        length = dropMissing(data, row, data, column, variables, observations, scratch);
                    } else {
                        BLAS.dcopy(observations, data, column, variables, scratch.right, 0, 1);
                    }
                    Correlation result = function.compute(scratch.left, scratch.right, length, alternative, scratch);
                    statistic[offset] = result.statistic;
                    pValue[offset] = result.pValue;
                }
                statistic[column * variables + row] = statistic[offset];
                pValue[column * variables + row] = pValue[offset];
            }
        }
        return new Matrix(statistic, pValue, variables);
    }

    private static Matrix pearsonCompleteMatrix(double[] data, int observations, int variables,
                                                      Alternative alternative) {
        NormalizedMatrix normalized = normalizedColumns(data, observations, variables, false, new Scratch());
        return completeMatrixResult(normalized, observations, variables, alternative, true);
    }

    private static Matrix spearmanCompleteMatrix(double[] data, int observations, int variables,
                                                       Alternative alternative, Scratch scratch) {
        NormalizedMatrix normalized = normalizedColumns(data, observations, variables, true, scratch);
        return completeMatrixResult(normalized, observations, variables, alternative, false);
    }

    private static Matrix completeMatrixResult(NormalizedMatrix normalized, int observations, int variables,
                                                     Alternative alternative, boolean pearsonPValue) {
        double[] statistic = new double[variables * variables];
        BLAS.dgemm(BLAS.Trans.NoTrans, BLAS.Trans.Trans, variables, variables, observations,
                1.0, normalized.data, 0, observations, normalized.data, 0, observations,
                0.0, statistic, 0, variables);
        double[] pValue = new double[variables * variables];
        for (int row = 0; row < variables; row++) {
            for (int column = row; column < variables; column++) {
                int offset = row * variables + column;
                if (row == column) {
                    statistic[offset] = 1.0;
                    pValue[offset] = 0.0;
                } else if (!normalized.valid[row] || !normalized.valid[column]) {
                    statistic[offset] = Double.NaN;
                    pValue[offset] = Double.NaN;
                } else {
                    double value = clampCorrelation(statistic[offset]);
                    statistic[offset] = value;
                    pValue[offset] = pearsonPValue
                            ? pearsonPValue(value, observations, alternative)
                            : spearmanPValue(value, observations, alternative);
                }
                statistic[column * variables + row] = statistic[offset];
                pValue[column * variables + row] = pValue[offset];
            }
        }
        return new Matrix(statistic, pValue, variables);
    }

    private static NormalizedMatrix normalizedColumns(double[] data, int observations, int variables, boolean rank,
                                                       Scratch scratch) {
        scratch.normalized = Scratch.ensure(scratch.normalized, data.length);
        if (scratch.valid == null || scratch.valid.length < variables) scratch.valid = new boolean[variables];
        scratch.left = Scratch.ensure(scratch.left, observations);
        if (rank) scratch.leftRanks = Scratch.ensure(scratch.leftRanks, observations);
        for (int variable = 0; variable < variables; variable++) {
            BLAS.dcopy(observations, data, variable, variables, scratch.left, 0, 1);
            double[] values = scratch.left;
            if (rank) {
                rankAverage(values, observations, scratch, scratch.leftRanks);
                values = scratch.leftRanks;
            }
            scratch.valid[variable] = normalize(values, observations, scratch.normalized, variable * observations);
        }
        return new NormalizedMatrix(scratch.normalized, scratch.valid);
    }

    private value record Center(double factor, double origin, double mean, double max) {
        double scaled(double value) {
            return ((value * factor - origin) - mean) / max;
        }
    }

    private static Center center(double[] values, int length) {
        double mean = VectorOps.mean(values, 0, length);
        double max = centeredMaxAbs(values, length, mean);
        if (Double.isFinite(max) && max >= Double.MIN_NORMAL && max > Math.abs(mean) * 0x1p-20) {
            return new Center(1.0, 0.0, mean, max);
        }
        // Rescale before summation and subtract a nearby origin before taking
        // the mean. The mean itself may lie between adjacent input doubles.
        double magnitude = 0.0;
        for (int i = 0; i < length; i++) magnitude = Math.max(magnitude, Math.abs(values[i]));
        double factor = Math.scalb(1.0, -Math.getExponent(magnitude));
        double origin = values[0] * factor;
        double sum = 0.0;
        for (int i = 0; i < length; i++) sum += values[i] * factor - origin;
        mean = sum / length;
        max = 0.0;
        for (int i = 0; i < length; i++) {
            max = Math.max(max, Math.abs((values[i] * factor - origin) - mean));
        }
        return new Center(factor, origin, mean, max);
    }

    private static boolean normalize(double[] values, int length, double[] out, int offset) {
        Center center = center(values, length);
        if (center.max == 0.0) return false;
        double scaledSquares = 0.0;
        for (int index = 0; index < length; index++) {
            double scaled = center.scaled(values[index]);
            out[offset + index] = scaled;
            scaledSquares += scaled * scaled;
        }
        double norm = Math.sqrt(scaledSquares);
        for (int index = 0; index < length; index++) out[offset + index] /= norm;
        return true;
    }

    private static Correlation pearsonChecked(double[] left, double[] right, int length, Alternative alternative) {
        if (length == 2) {
            if (left[0] == left[1] || right[0] == right[1]) return new Correlation(Double.NaN, Double.NaN);
            double product = (left[1] - left[0]) * (right[1] - right[0]);
            return new Correlation(Math.copySign(1.0, product), 1.0);
        }
        double statistic = pearsonStatistic(left, right, length);
        if (Double.isNaN(statistic)) return new Correlation(Double.NaN, Double.NaN);
        return new Correlation(statistic, pearsonPValue(statistic, length, alternative));
    }

    private static double pearsonStatistic(double[] left, double[] right, int length) {
        Center x = center(left, length);
        Center y = center(right, length);
        if (x.max == 0.0 || y.max == 0.0) return Double.NaN;

        double leftScaledSquares = 0.0;
        double rightScaledSquares = 0.0;
        double dot = 0.0;
        for (int index = 0; index < length; index++) {
            double leftScaled = x.scaled(left[index]);
            double rightScaled = y.scaled(right[index]);
            leftScaledSquares += leftScaled * leftScaled;
            rightScaledSquares += rightScaled * rightScaled;
            dot += leftScaled * rightScaled;
        }
        return clampCorrelation(dot / Math.sqrt(leftScaledSquares * rightScaledSquares));
    }

    private static double pearsonPValue(double statistic, int length, Alternative alternative) {
        if (Math.abs(statistic) == 1.0) {
            return switch (alternative) {
                case LESS -> statistic < 0.0 ? 0.0 : 1.0;
                case GREATER -> statistic < 0.0 ? 1.0 : 0.0;
                case TWO_SIDED -> 0.0;
            };
        }
        double shape = length / 2.0 - 1.0;
        BetaDistribution distribution = new BetaDistribution(shape, shape);
        double transformed = unitClamp((statistic + 1.0) * 0.5);
        return switch (alternative) {
            case LESS -> distribution.cdf(transformed);
            case GREATER -> distribution.ccdf(transformed);
            case TWO_SIDED -> probabilityClamp(2.0 * distribution.cdf(unitClamp((1.0 - Math.abs(statistic)) * 0.5)));
        };
    }

    private static double spearmanPValue(double statistic, int length, Alternative alternative) {
        int degreesOfFreedom = length - 2;
        if (degreesOfFreedom <= 0) return Double.NaN;
        double denominator = Math.max(0.0, (statistic + 1.0) * (1.0 - statistic));
        double tStatistic = denominator == 0.0
                ? Math.copySign(Double.POSITIVE_INFINITY, statistic)
                : statistic * Math.sqrt(degreesOfFreedom / denominator);
        StudentsTDistribution distribution = new StudentsTDistribution(degreesOfFreedom);
        return switch (alternative) {
            case LESS -> distribution.cdf(tStatistic);
            case GREATER -> distribution.ccdf(tStatistic);
            case TWO_SIDED -> probabilityClamp(2.0 * distribution.ccdf(Math.abs(tStatistic)));
        };
    }

    private static Correlation kendallChecked(double[] left, double[] right, int length, KendallVariant variant,
                                         KendallMethod method, Alternative alternative, Scratch scratch) {
        scratch.prepareOrder(length);
        if (scratch.rightRank == null || scratch.rightRank.length < length) scratch.rightRank = new int[length];
        int[] order = scratch.order;
        sortIndices(right, order, scratch.merge, 0, length);
        TieStats rightTies = rankTieStats(right, order, length, scratch.rightRank);
        // Stable sorting preserves ascending right ranks within each left tie.
        sortIndices(left, order, scratch.merge, 0, length);
        TieStats leftTies = rankTieStats(left, order, length, null);
        long totalPairs = ((long) length * (length - 1)) / 2;
        if (leftTies.pairCount == totalPairs || rightTies.pairCount == totalPairs) {
            return new Correlation(Double.NaN, Double.NaN);
        }

        long jointTies = jointTieCount(left, order, scratch.rightRank, length);
        long discordant = kendallDiscordant(order, scratch.rightRank, length, rightTies.classes, scratch.merge);
        long concordantMinusDiscordant = totalPairs - leftTies.pairCount - rightTies.pairCount
                + jointTies - 2L * discordant;
        double statistic = switch (variant) {
            case B -> concordantMinusDiscordant
                    / Math.sqrt((double) (totalPairs - leftTies.pairCount))
                    / Math.sqrt((double) (totalPairs - rightTies.pairCount));
            case C -> {
                int minClasses = Math.min(leftTies.classes, rightTies.classes);
                yield 2.0 * concordantMinusDiscordant
                        / (length * (double) length * (minClasses - 1.0) / minClasses);
            }
        };
        statistic = clampCorrelation(statistic);

        KendallMethod resolved = method;
        if (resolved == KendallMethod.EXACT && (leftTies.pairCount != 0 || rightTies.pairCount != 0)) {
            throw new IllegalArgumentException("Kendall exact p-value cannot be used when ties are present");
        }
        if (resolved == KendallMethod.AUTO) {
            if (leftTies.pairCount == 0 && rightTies.pairCount == 0
                    && (length <= 33 || Math.min(discordant, totalPairs - discordant) <= 1)) {
                resolved = KendallMethod.EXACT;
            } else {
                resolved = KendallMethod.ASYMPTOTIC;
            }
        }

        double pValue = resolved == KendallMethod.EXACT
                ? kendallExactPValue(length, totalPairs - discordant, alternative, scratch)
                : kendallAsymptoticPValue(length, concordantMinusDiscordant, leftTies, rightTies, alternative);
        return new Correlation(statistic, pValue);
    }

    private static double kendallAsymptoticPValue(int length, long concordantMinusDiscordant,
                                                  TieStats leftTies, TieStats rightTies,
                                                  Alternative alternative) {
        double samplePairsTwice = length * (length - 1.0);
        double variance = ((samplePairsTwice * (2.0 * length + 5.0) - leftTies.thirdOrder - rightTies.thirdOrder) / 18.0)
                + (2.0 * leftTies.pairCount * rightTies.pairCount) / samplePairsTwice
                + (leftTies.secondOrder * rightTies.secondOrder) / (9.0 * samplePairsTwice * (length - 2.0));
        double zStatistic = concordantMinusDiscordant / Math.sqrt(variance);
        return switch (alternative) {
            case LESS -> STANDARD_NORMAL.cdf(zStatistic);
            case GREATER -> STANDARD_NORMAL.ccdf(zStatistic);
            case TWO_SIDED -> probabilityClamp(2.0 * STANDARD_NORMAL.ccdf(Math.abs(zStatistic)));
        };
    }

    private static double kendallExactPValue(int length, long concordant, Alternative alternative, Scratch scratch) {
        long totalPairs = ((long) length * (length - 1)) / 2;
        boolean inRightTail = concordant >= totalPairs - concordant;
        boolean alternativeGreater = alternative == Alternative.GREATER;
        int inversionCount = Math.toIntExact(Math.min(concordant, totalPairs - concordant));

        double probability;
        double probabilityMassAtCount;
        if (length <= 0) {
            throw new IllegalArgumentException("length must be positive");
        } else if (inversionCount < 0 || 4L * inversionCount > (long) length * (length - 1)) {
            throw new IllegalArgumentException("invalid Kendall inversion count");
        } else if (length == 1) {
            probability = 1.0;
            probabilityMassAtCount = 1.0;
        } else if (length == 2) {
            probability = 1.0;
            probabilityMassAtCount = 0.5;
        } else if (inversionCount == 0) {
            probability = length < 171 ? 2.0 / factorial(length) : 0.0;
            probabilityMassAtCount = probability / 2.0;
        } else if (inversionCount == 1) {
            probability = length < 172 ? 2.0 / factorial(length - 1) : 0.0;
            probabilityMassAtCount = (length - 1.0) / factorial(length);
        } else if (4L * inversionCount == (long) length * (length - 1)
                && alternative == Alternative.TWO_SIDED) {
            probability = 1.0;
            probabilityMassAtCount = Double.NaN;
        } else if (length < 171) {
            double[] counts = kendallMahonianCounts(length, inversionCount, false, scratch);
            probability = 2.0 * sum(counts, inversionCount + 1) / factorial(length);
            probabilityMassAtCount = counts[inversionCount] / factorial(length);
        } else {
            double[] counts = kendallMahonianCounts(length, inversionCount, true, scratch);
            probability = sum(counts, inversionCount + 1);
            probabilityMassAtCount = counts[inversionCount] / 2.0;
        }

        if (alternative != Alternative.TWO_SIDED) {
            if (inRightTail == alternativeGreater) {
                probability /= 2.0;
            } else {
                probability = 1.0 - probability / 2.0 + probabilityMassAtCount;
            }
        }
        return probabilityClamp(probability);
    }

    private static double[] kendallMahonianCounts(int length, int inversionCount, boolean scaled, Scratch scratch) {
        scratch.counts = Scratch.ensure(scratch.counts, inversionCount + 1);
        double[] counts = scratch.counts;
        Arrays.fill(counts, 0, inversionCount + 1, 0.0);
        counts[0] = 1.0;
        if (inversionCount >= 1) counts[1] = 1.0;
        for (int rank = 3; rank <= length; rank++) {
            for (int index = 1; index <= inversionCount; index++) counts[index] += counts[index - 1];
            if (scaled) {
                for (int index = 0; index <= inversionCount; index++) counts[index] /= rank;
            }
            if (rank <= inversionCount) {
                for (int index = inversionCount; index >= rank; index--) counts[index] -= counts[index - rank];
            }
        }
        return counts;
    }

    static double[] rankAverage(double[] values, int length) {
        double[] ranks = new double[length];
        rankAverage(values, length, new Scratch(), ranks);
        return ranks;
    }

    private static void rankAverage(double[] values, int length, Scratch scratch, double[] ranks) {
        scratch.prepareOrder(length);
        int[] order = scratch.order;
        sortIndices(values, order, scratch.merge, 0, length);
        int start = 0;
        while (start < length) {
            int end = start + 1;
            while (end < length && Double.compare(values[order[start]], values[order[end]]) == 0) end++;
            double averageRank = (start + 1.0 + end) * 0.5;
            for (int index = start; index < end; index++) ranks[order[index]] = averageRank;
            start = end;
        }
    }

    private static void sortIndices(double[] values, int[] order, int[] work, int from, int to) {
        if (to - from <= 16) {
            for (int i = from + 1; i < to; i++) {
                int key = order[i];
                int j = i;
                while (j > from && Double.compare(values[key], values[order[j - 1]]) < 0) {
                    order[j] = order[j - 1];
                    j--;
                }
                order[j] = key;
            }
            return;
        }
        int mid = (from + to) >>> 1;
        sortIndices(values, order, work, from, mid);
        sortIndices(values, order, work, mid, to);
        if (Double.compare(values[order[mid - 1]], values[order[mid]]) <= 0) return;
        System.arraycopy(order, from, work, from, mid - from);
        int i = from, j = mid, out = from;
        while (i < mid && j < to) {
            order[out++] = Double.compare(values[work[i]], values[order[j]]) <= 0 ? work[i++] : order[j++];
        }
        if (i < mid) System.arraycopy(work, i, order, out, mid - i);
    }

    private static long kendallDiscordant(int[] order, int[] rightRank, int length, int classes, int[] tree) {
        // The merge buffer is now free for a one-based Fenwick tree.
        Arrays.fill(tree, 1, classes + 1, 0);
        long discordant = 0L;
        for (int i = 0; i < length; i++) {
            int rank = rightRank[order[i]];
            discordant += i;
            for (int j = rank; j > 0; j &= j - 1) discordant -= tree[j];
            for (int j = rank; j > 0 && j <= classes; j += j & -j) tree[j]++;
        }
        return discordant;
    }

    private static long jointTieCount(double[] left, int[] order, int[] rightRank, int length) {
        long pairCount = 0L;
        int start = 0;
        while (start < length) {
            int end = start + 1;
            while (end < length && rightRank[order[start]] == rightRank[order[end]]
                    && Double.compare(left[order[start]], left[order[end]]) == 0) {
                end++;
            }
            long count = end - start;
            pairCount += count * (count - 1L) / 2L;
            start = end;
        }
        return pairCount;
    }

    private static TieStats rankTieStats(double[] values, int[] order, int length, int[] ranks) {
        int classes = 0;
        long pairCount = 0L;
        double secondOrder = 0.0;
        double thirdOrder = 0.0;
        int start = 0;
        while (start < length) {
            int end = start + 1;
            while (end < length && Double.compare(values[order[start]], values[order[end]]) == 0) end++;
            classes++;
            if (ranks != null) {
                for (int i = start; i < end; i++) ranks[order[i]] = classes;
            }
            int count = end - start;
            if (count > 1) {
                pairCount += count * (count - 1L) / 2L;
                secondOrder += count * (count - 1.0) * (count - 2.0);
                thirdOrder += count * (count - 1.0) * (2.0 * count + 5.0);
            }
            start = end;
        }
        return new TieStats(pairCount, secondOrder, thirdOrder, classes);
    }

    private static PairedData pairedData(double[] left, double[] right, MissingPolicy missing, Scratch scratch) {
        if (left.length != right.length) throw new IllegalArgumentException("inputs must have the same length");
        return pairedData(left, right, 0, left.length, missing, scratch);
    }

    private static PairedData pairedData(double[] left, double[] right, int offset, int length,
                                         MissingPolicy missing, Scratch scratch) {
        if (length < 2) throw new IllegalArgumentException("inputs must have length at least 2");
        if (offset < 0 || offset > Math.min(left.length, right.length) - length) {
            throw new IllegalArgumentException("window must fit both inputs");
        }
        switch (missingPolicy(missing)) {
            case RAISE -> {
                checkFinite(left, offset, length, "left");
                checkFinite(right, offset, length, "right");
            }
            case DROP -> {
                scratch.preparePair(length);
                int count = dropMissing(left, offset, right, offset, 1, length, scratch);
                return new PairedData(scratch.left, scratch.right, count);
            }
            case NONE -> {
            }
            case CONSERVATIVE -> throw new IllegalArgumentException("CONSERVATIVE missing policy is not supported for correlations");
        }
        if (offset == 0) return new PairedData(left, right, length);
        scratch.preparePair(length);
        System.arraycopy(left, offset, scratch.left, 0, length);
        System.arraycopy(right, offset, scratch.right, 0, length);
        return new PairedData(scratch.left, scratch.right, length);
    }

    private static int dropMissing(double[] left, int x, double[] right, int y, int stride, int length, Scratch scratch) {
        int count = 0;
        for (int i = 0; i < length; i++, x += stride, y += stride) {
            if (Double.isFinite(left[x]) && Double.isFinite(right[y])) {
                scratch.left[count] = left[x];
                scratch.right[count] = right[y];
                count++;
            }
        }
        if (count < 2) throw new IllegalArgumentException("fewer than two finite paired observations");
        return count;
    }

    private static void checkFinite(double[] values, int offset, int length, String name) {
        if (VectorOps.hasInf(values, offset, length)) throw new IllegalArgumentException(name + " contains NaN or infinite values");
    }

    private static void checkMatrix(double[] data, int observations, int variables) {
        if (observations < 2) throw new IllegalArgumentException("observations must be at least 2");
        if (variables < 1) throw new IllegalArgumentException("variables must be positive");
        if (data.length != observations * variables) {
            throw new IllegalArgumentException("data length must equal observations * variables");
        }
    }

    private static void checkMatrixMissingPolicy(double[] data, MissingPolicy missing) {
        MissingPolicy policy = missingPolicy(missing);
        switch (policy) {
            case RAISE -> checkFinite(data, 0, data.length, "data");
            case DROP, NONE -> {
            }
            case CONSERVATIVE -> throw new IllegalArgumentException("CONSERVATIVE missing policy is not supported for correlations");
        }
    }

    private static MissingPolicy missingPolicy(MissingPolicy missing) {
        return missing == null ? MissingPolicy.RAISE : missing;
    }

    private static boolean completeMatrixFastPath(double[] data, MissingPolicy policy) {
        return switch (policy) {
            case RAISE -> true;
            case NONE -> !VectorOps.hasInf(data);
            case DROP, CONSERVATIVE -> false;
        };
    }

    private static double centeredMaxAbs(double[] values, int length, double mean) {
        double max = 0.0;
        for (int index = 0; index < length; index++) max = Math.max(max, Math.abs(values[index] - mean));
        return max;
    }

    private static double sum(double[] values, int length) {
        double total = 0.0;
        for (int i = 0; i < length; i++) total += values[i];
        return total;
    }

    private static double factorial(int value) {
        double result = 1.0;
        for (int factor = 2; factor <= value; factor++) result *= factor;
        return result;
    }

    private static double unitClamp(double value) {
        return Math.max(0.0, Math.min(1.0, value));
    }

    private static double clampCorrelation(double statistic) {
        double clipped = Math.max(-1.0, Math.min(1.0, statistic));
        if (1.0 - Math.abs(clipped) <= 4.0 * Math.ulp(1.0)) {
            return Math.copySign(1.0, clipped);
        }
        return clipped;
    }

    private static double probabilityClamp(double value) {
        if (Double.isNaN(value)) return Double.NaN;
        return Math.max(0.0, Math.min(1.0, value));
    }

    private value record PairedData(double[] left, double[] right, int length) {
    }

    private record NormalizedMatrix(double[] data, boolean[] valid) {
    }

    private value record TieStats(long pairCount, double secondOrder, double thirdOrder, int classes) {
    }
}