package com.curioloop.yum4j.math;

import static java.lang.Math.fma;

/**
 * Experimental polynomial evaluator with short-case unrolled Horner variants.
 */
public final class HornerPoly {

    private HornerPoly() {
    }

    public static double evaluatePolynomial(double[] coefficients, double x) {
        return evaluatePolynomial(coefficients, x, coefficients.length);
    }

    public static double evaluatePolynomial(double[] coefficients, double x, int length) {
        return switch (length) {
            case 0 -> 0.0;
            case 1 -> coefficients[0];
            case 2 -> poly2(coefficients, x);
            case 3 -> poly3(coefficients, x);
            case 4 -> poly4(coefficients, x);
            case 5 -> poly5(coefficients, x);
            case 6 -> poly6(coefficients, x);
            case 7 -> poly7(coefficients, x);
            case 8 -> poly8(coefficients, x);
            case 9 -> poly9(coefficients, x);
            case 10 -> poly10(coefficients, x);
            case 11 -> poly11(coefficients, x);
            case 12 -> poly12(coefficients, x);
            default -> polyGeneric(coefficients, x, length);
        };
    }

    public static double evaluateEvenPolynomial(double[] coefficients, double x) {
        return evaluatePolynomial(coefficients, x * x);
    }

    public static double evaluateOddPolynomial(double[] coefficients, double x) {
        return fma(evaluatePolynomial(coefficients, x * x), x, 0.0);
    }

    public static double evaluateRational(double[] numerator, double[] denominator, double x) {
        return evaluatePolynomial(numerator, x) / evaluatePolynomial(denominator, x);
    }

    private static double poly2(double[] coefficients, double x) {
        return fma(coefficients[1], x, coefficients[0]);
    }

    private static double poly3(double[] coefficients, double x) {
        return fma(fma(coefficients[2], x, coefficients[1]), x, coefficients[0]);
    }

    private static double poly4(double[] coefficients, double x) {
        return poly4(x, coefficients[0], coefficients[1], coefficients[2], coefficients[3]);
    }

    // Scalar coefficients let asymptotic expansions avoid assembling temporary arrays.
    static double poly4(double x, double c0, double c1, double c2, double c3) {
        return fma(fma(fma(c3, x, c2), x, c1), x, c0);
    }

    private static double poly5(double[] coefficients, double x) {
        return poly5(x, coefficients[0], coefficients[1], coefficients[2], coefficients[3], coefficients[4]);
    }

    static double poly5(double x, double c0, double c1, double c2, double c3, double c4) {
        double x2 = x * x;
        double even = fma(fma(c4, x2, c2), x2, c0);
        double odd = fma(c3, x2, c1);
        return fma(odd, x, even);
    }

    private static double poly6(double[] coefficients, double x) {
        return poly6(x, coefficients[0], coefficients[1], coefficients[2], coefficients[3], coefficients[4], coefficients[5]);
    }

    static double poly6(double x, double c0, double c1, double c2, double c3, double c4, double c5) {
        double x2 = x * x;
        double even = fma(fma(c4, x2, c2), x2, c0);
        double odd = fma(fma(c5, x2, c3), x2, c1);
        return fma(odd, x, even);
    }

    private static double poly7(double[] coefficients, double x) {
        return poly7(x, coefficients[0], coefficients[1], coefficients[2], coefficients[3],
                coefficients[4], coefficients[5], coefficients[6]);
    }

    static double poly7(double x, double c0, double c1, double c2, double c3, double c4, double c5, double c6) {
        double x2 = x * x;
        double even = poly4(x2, c0, c2, c4, c6);
        double odd = fma(fma(c5, x2, c3), x2, c1);
        return fma(odd, x, even);
    }

    private static double poly8(double[] coefficients, double x) {
        double x2 = x * x;
        double even = fma(fma(fma(coefficients[6], x2, coefficients[4]), x2, coefficients[2]), x2, coefficients[0]);
        double odd = fma(fma(fma(coefficients[7], x2, coefficients[5]), x2, coefficients[3]), x2, coefficients[1]);
        return fma(odd, x, even);
    }

    private static double poly9(double[] coefficients, double x) {
        double x2 = x * x;
        double even = fma(fma(fma(fma(coefficients[8], x2, coefficients[6]), x2, coefficients[4]), x2, coefficients[2]), x2, coefficients[0]);
        double odd = fma(fma(fma(coefficients[7], x2, coefficients[5]), x2, coefficients[3]), x2, coefficients[1]);
        return fma(odd, x, even);
    }

    private static double poly10(double[] coefficients, double x) {
        double x2 = x * x;
        double even = fma(fma(fma(fma(coefficients[8], x2, coefficients[6]), x2, coefficients[4]), x2, coefficients[2]), x2, coefficients[0]);
        double odd = fma(fma(fma(fma(coefficients[9], x2, coefficients[7]), x2, coefficients[5]), x2, coefficients[3]), x2, coefficients[1]);
        return fma(odd, x, even);
    }

    private static double poly11(double[] coefficients, double x) {
        double x2 = x * x;
        double even = fma(fma(fma(fma(fma(coefficients[10], x2, coefficients[8]), x2, coefficients[6]), x2, coefficients[4]), x2, coefficients[2]), x2, coefficients[0]);
        double odd = fma(fma(fma(fma(coefficients[9], x2, coefficients[7]), x2, coefficients[5]), x2, coefficients[3]), x2, coefficients[1]);
        return fma(odd, x, even);
    }

    private static double poly12(double[] coefficients, double x) {
        double x2 = x * x;
        double even = fma(fma(fma(fma(fma(coefficients[10], x2, coefficients[8]), x2, coefficients[6]), x2, coefficients[4]), x2, coefficients[2]), x2, coefficients[0]);
        double odd = fma(fma(fma(fma(fma(coefficients[11], x2, coefficients[9]), x2, coefficients[7]), x2, coefficients[5]), x2, coefficients[3]), x2, coefficients[1]);
        return fma(odd, x, even);
    }

    private static double polyGeneric(double[] coefficients, double x, int length) {
        if (length == 0) {
            return 0.0;
        }

        double value = coefficients[length - 1];
        for (int index = length - 2; index >= 0; index--) {
            value = fma(value, x, coefficients[index]);
        }
        return value;
    }

}