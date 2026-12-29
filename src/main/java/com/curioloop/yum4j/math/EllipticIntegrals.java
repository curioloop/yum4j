package com.curioloop.yum4j.math;

import java.math.BigDecimal;
import java.math.MathContext;

import static com.curioloop.yum4j.math.CarlsonIntegrals.rd;
import static com.curioloop.yum4j.math.CarlsonIntegrals.rf;
import static com.curioloop.yum4j.math.CarlsonIntegrals.rg;
import static com.curioloop.yum4j.math.CarlsonIntegrals.rj;

/**
 * Real elliptic integrals of the first, second, and third kinds.
 *
 * <p>This class exposes the complete and incomplete Legendre-form integrals:
 *
 * <pre>
 * K(k)      = integral(dtheta / sqrt(1 - k^2 sin^2(theta)), theta = 0..pi/2)
 * F(k, phi) = integral(dtheta / sqrt(1 - k^2 sin^2(theta)), theta = 0..phi)
 *
 * E(k)      = integral(sqrt(1 - k^2 sin^2(theta)) dtheta, theta = 0..pi/2)
 * E(k, phi) = integral(sqrt(1 - k^2 sin^2(theta)) dtheta, theta = 0..phi)
 *
 * Pi(k, nu)      = integral(dtheta / ((1 - nu sin^2(theta)) sqrt(1 - k^2 sin^2(theta))), theta = 0..pi/2)
 * Pi(k, nu, phi) = integral(dtheta / ((1 - nu sin^2(theta)) sqrt(1 - k^2 sin^2(theta))), theta = 0..phi)
 * </pre>
 *
 * <p>Amplitudes are reduced to {@code [-pi/2, pi/2]} before evaluation
 * using Carlson's real symmetric forms.
 */
final class EllipticIntegrals {

    private static final double HALF_PI = 0.5 * Math.PI;
    private static final double MODULUS_LIMIT = 1.0;

    private enum Kind { FIRST, SECOND, THIRD }

    private EllipticIntegrals() {
    }

    /**
     * Returns the complete elliptic integral of the first kind.
     *
     * @param k modulus with {@code |k| < 1}
     * @return {@code K(k)}
     */
    public static double completeFirstKind(double k) {
        validateModulus(k, "completeFirstKind");
        return rf(0.0, Math.fma(-k, k, 1.0), 1.0);
    }

    /**
     * Returns the incomplete elliptic integral of the first kind.
     *
     * @param k modulus with {@code |k| < 1}
     * @param phi amplitude
     * @return {@code F(k, phi)}
     */
    public static double incompleteFirstKind(double k, double phi) {
        validateModulus(k, "incompleteFirstKind");
        validateAmplitude(phi, "incompleteFirstKind");
        return incomplete(Kind.FIRST, k, 0.0, phi);
    }

    /**
     * Returns the complete elliptic integral of the second kind.
     *
     * @param k modulus with {@code |k| < 1}
     * @return {@code E(k)}
     */
    public static double completeSecondKind(double k) {
        validateModulus(k, "completeSecondKind");
        return 2.0 * rg(0.0, Math.fma(-k, k, 1.0), 1.0);
    }

    /**
     * Returns the incomplete elliptic integral of the second kind.
     *
     * @param k modulus with {@code |k| < 1}
     * @param phi amplitude
     * @return {@code E(k, phi)}
     */
    public static double incompleteSecondKind(double k, double phi) {
        validateModulus(k, "incompleteSecondKind");
        validateAmplitude(phi, "incompleteSecondKind");
        return incomplete(Kind.SECOND, k, 0.0, phi);
    }

    /**
     * Returns the complete elliptic integral of the third kind.
     *
     * @param k modulus with {@code |k| < 1}
     * @param nu characteristic with {@code nu < 1}
     * @return {@code Pi(k, nu)}
     */
    public static double completeThirdKind(double k, double nu) {
        validateModulus(k, "completeThirdKind");
        validateCharacteristic(nu, "completeThirdKind");
        return thirdKind(k, nu, 1.0, 0.0, Math.fma(-k, k, 1.0), HALF_PI);
    }

    /**
     * Returns the incomplete elliptic integral of the third kind.
     *
     * @param k modulus with {@code |k| < 1}
     * @param nu characteristic
     * @param phi amplitude
     * @return {@code Pi(k, nu, phi)}
     */
    public static double incompleteThirdKind(double k, double nu, double phi) {
        validateModulus(k, "incompleteThirdKind");
        validateAmplitude(phi, "incompleteThirdKind");

        if (!Double.isFinite(nu)) {
            throw new IllegalArgumentException("incompleteThirdKind: characteristic must be finite: " + nu);
        }
        if (nu >= 1.0 && Math.abs(phi) >= HALF_PI) {
            throw new IllegalArgumentException("incompleteThirdKind: amplitude reaches a pole for nu=" + nu);
        }
        return incomplete(Kind.THIRD, k, nu, phi);
    }

    private static double incomplete(Kind kind, double k, double nu, double phi) {
        // Even Double.MAX_VALUE * phi² is negligible in the first branch.
        if (Math.abs(phi) < 0x1p-545 || (k == 0.0 && nu == 0.0)) {
            return phi;
        }
        if (Math.abs(phi) <= HALF_PI) {
            return principal(kind, k, nu, Math.sin(phi), Math.cos(phi), phi);
        }
        double complete = switch (kind) {
            case FIRST -> completeFirstKind(k);
            case SECOND -> completeSecondKind(k);
            case THIRD -> completeThirdKind(k, nu);
        };
        double periods = Math.rint(phi / Math.PI);
        if (Math.abs(periods) >= 0x1.0p52) {
            return 2.0 * periods * complete;
        }
        // Let sin/cos reduce the original angle accurately, especially near a pole.
        double s = Math.sin(phi);
        double c = Math.cos(phi);
        if (((long) periods & 1L) != 0) {
            s = -s;
            c = -c;
        }
        if (c < 0.0) {
            periods += Math.copySign(1.0, s);
            s = -s;
            c = -c;
        }
        return Math.fma(2.0 * periods, complete, principal(kind, k, nu, s, c, phi));
    }

    private static double principal(Kind kind, double k, double nu, double s, double c, double phi) {
        double x = c * c;
        double complementary = Math.fma(-k, k, 1.0);
        // 1 - k² sin²(phi), without cancellation near the singular endpoint.
        double y = Math.fma(complementary, s * s, x);
        if (kind == Kind.THIRD) {
            return thirdKind(k, nu, s, c, y, phi);
        }
        double first = s * rf(x, y, 1.0);
        if (kind == Kind.FIRST) {
            return first;
        }
        // Permute RD so all terms of E are positive for positive amplitudes.
        return complementary * first + k * k * s
            * (c / Math.sqrt(y) + complementary * s * s * rd(x, 1.0, y) / 3.0);
    }

    private static double thirdKind(double k, double nu, double s, double c, double y, double phi) {
        double x = c * c;
        double u = s * s;
        double first = s * rf(x, y, 1.0);
        if (nu == 0.0) {
            return first;
        }
        if (nu < -1.0) {
            // Transform to characteristic (k² - nu)/(1 - nu) to avoid RF - RJ cancellation.
            double a = -nu;
            double ratio = a / (1.0 + a);
            // RJ has degree -3/2. Scale before dividing so even the smallest
            // transformed complement and the squared RJ denominator stay normal.
            double scale = a > 0x1p800 ? 0x1p128 : 1.0;
            double h = scale * Math.fma(-k, k, 1.0) / (1.0 + a);
            double angle = Math.atan(Math.sqrt(ratio * (k * k + a)) * s * c / Math.sqrt(y));
            double correction = h * Math.sqrt(scale) * rj(scale * x, scale * y, scale, scale * x + h * u);
            return first / (1.0 + a) + ratio * s * u * correction / 3.0
                + Math.sqrt(ratio / (k * k + a)) * angle;
        }
        double p = nu <= 1.0 || u > 0.5 ? Math.fma(1.0 - nu, u, x) : Math.fma(-nu * s, s, 1.0);
        if (nu > 1.0 && Math.abs(p) < 0.01 * x) {
            p = poleDistance(nu, phi);
        }
        if (!(p > 0.0)) {
            throw new IllegalArgumentException("incompleteThirdKind: real-valued domain requires 1 - nu sin^2(phi) > 0");
        }
        return first + (nu * s * s) * s * rj(x, y, 1.0, p) / 3.0;
    }

    // Near a pole even the sign of 1 - nu sin²(phi) can be lost in the
    // rounded sine. Re-evaluate only this difference from the exact inputs.
    private static double poleDistance(double nu, double phi) {
        MathContext mc = new MathContext(48);
        BigDecimal angle = new BigDecimal(phi);
        BigDecimal negSquare = angle.multiply(angle, mc).negate();
        BigDecimal sine = angle;
        BigDecimal term = angle;
        for (int i = 2; i <= 48; i += 2) {
            term = term.multiply(negSquare, mc).divide(BigDecimal.valueOf(i * (i + 1)), mc);
            BigDecimal next = sine.add(term, mc);
            if (next.compareTo(sine) == 0) {
                break;
            }
            sine = next;
        }
        return BigDecimal.ONE.subtract(new BigDecimal(nu).multiply(sine.multiply(sine, mc), mc)).doubleValue();
    }

    private static void validateModulus(double k, String functionName) {
        if (!Double.isFinite(k) || Math.abs(k) >= MODULUS_LIMIT) {
            throw new IllegalArgumentException(functionName + ": modulus must be finite with |k| < 1: " + k);
        }
    }

    private static void validateAmplitude(double phi, String functionName) {
        if (!Double.isFinite(phi)) {
            throw new IllegalArgumentException(functionName + ": amplitude must be finite: " + phi);
        }
    }

    private static void validateCharacteristic(double nu, String functionName) {
        if (!Double.isFinite(nu) || !(nu < 1.0)) {
            throw new IllegalArgumentException(functionName + ": characteristic must be finite with nu < 1: " + nu);
        }
    }

}