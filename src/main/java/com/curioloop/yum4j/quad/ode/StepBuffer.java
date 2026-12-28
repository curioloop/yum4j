package com.curioloop.yum4j.quad.ode;

import com.curioloop.yum4j.quad.Trajectory;
import com.curioloop.yum4j.quad.ode.implicit.BDFCore;
import com.curioloop.yum4j.quad.ode.implicit.RadauPool;
import com.curioloop.yum4j.quad.ode.rk.RungeKuttaCore;

import java.util.Arrays;

/**
 * Stores adaptive states or dense snapshots as consecutive {@code [time, payload...]}
 * records. Growing the block directory copies references, not earlier samples.
 *
 * <p>Each block holds the same number of records. Fixed-width payloads use a
 * stride that includes the timestamp. BDF changes order between steps, so its
 * blocks store a local offset for each record instead.</p>
 */
final class StepBuffer {
    private final int stride, capacity;
    private Block[] blocks = new Block[4];
    int size;

    StepBuffer(int width, boolean variable) {
        stride = variable ? 0 : width + 1;
        // Target at most 1024 doubles initially, but never split a record across blocks.
        capacity = Math.max(1, Math.min(32, 1024 / (width + 1)));
    }

    private static final class Block {
        double[] data;
        final int[] offsets;
        int used;

        Block(int capacity, int width, boolean variable) {
            data = new double[capacity * width];
            offsets = variable ? new int[capacity] : null;
        }
    }

    /** Reserve a record; the caller fills the payload at {@code block.used - width}. */
    private Block append(double time, int width) {
        int index = size / capacity, slot = size % capacity;
        if (slot == 0) {
            if (index == blocks.length) blocks = Arrays.copyOf(blocks, index * 2);
            blocks[index] = new Block(capacity, width + 1, stride == 0);
        }
        Block block = blocks[index];
        if (stride == 0) {
            block.offsets[slot] = block.used;
            int required = block.used + width + 1;
            if (required > block.data.length) {
                block.data = Arrays.copyOf(block.data, Math.max(required, block.data.length * 2));
            }
        }
        block.data[block.used] = time;
        block.used += width + 1;
        size++;
        return block;
    }

    void add(double time, double[] state) {
        Block block = append(time, stride - 1);
        System.arraycopy(state, 0, block.data, block.used - stride + 1, stride - 1);
    }

    /**
     * Consumes the adaptive state blocks, transposing time-major records into
     * {@code states[i * size + j]} for equation i at sample j. Each block can
     * be released as soon as its samples have been copied.
     */
    Trajectory.TimeSeries build() {
        int n = stride - 1;
        double[] times = new double[size];
        double[] states = new double[Math.multiplyExact(n, size)];
        for (int base = 0; base < size; base += capacity) {
            double[] data = blocks[base / capacity].data;
            int count = Math.min(capacity, size - base);
            for (int j = 0; j < count; j++) times[base + j] = data[j * stride];
            for (int i = 0; i < n; i++) {
                int dst = i * size + base;
                for (int j = 0; j < count; j++) states[dst + j] = data[j * stride + 1 + i];
            }
            blocks[base / capacity] = null;
        }
        return new Trajectory.TimeSeries(times, states, n);
    }

    private int offset(int index) {
        int slot = index % capacity;
        return stride == 0 ? blocks[index / capacity].offsets[slot] : slot * stride;
    }

    private double time(int index) {
        return blocks[index / capacity].data[offset(index)];
    }

    /**
     * Self-contained dense output. Each record stores the accepted step's end time
     * and polynomial data. Its start is the previous end, or {@code start} for
     * the first record. No solver or workspace reference survives integration.
     */
    static final class History extends Trajectory.DenseOutput {
        private final IVPMethod method;
        private final int n, order;
        private final double start;
        private final StepBuffer records;
        private double stop;

        History(IVPMethod method, IVPCore<?> solver) {
            this.method = method;
            n = solver.n;
            start = solver.tOld;
            int width = solver.snapshotSize();
            order = solver instanceof RungeKuttaCore ? width / n - 1 : 0;
            records = new StepBuffer(width, method == IVPMethod.BDF);
        }

        void add(IVPCore<?> solver, double stop) {
            // Keep the polynomial's original endpoint even if an event cuts the interval short.
            this.stop = stop;
            int width = solver.snapshotSize();
            Block block = records.append(solver.t, width);
            solver.writeSnapshot(block.data, block.used - width);
        }

        @Override
        public void interpolate(double t, double[] out) {
            if (!(t >= Math.min(start, stop) && t <= Math.max(start, stop)))
                throw new IllegalArgumentException("Time outside the integrated interval: " + t);
            if (out == null || out.length < n)
                throw new IllegalArgumentException("out array must have length >= " + n);
            // Find the first endpoint at or beyond t in integration order, including backward solves.
            boolean forward = stop >= start;
            int lo = 0, hi = records.size - 1;
            while (lo < hi) {
                int mid = (lo + hi) >>> 1;
                double end = records.time(mid);
                if (forward ? end < t : end > t) lo = mid + 1;
                else hi = mid;
            }
            double left = lo == 0 ? start : records.time(lo - 1);
            double right = records.time(lo);
            double[] data = records.blocks[lo / records.capacity].data;
            int off = records.offset(lo) + 1;
            switch (method) {
                case BDF -> BDFCore.evaluate(t, left, right, n, (int) data[off], data, off + 1, out);
                case Radau -> RadauPool.evaluate(t, data, off, n, left, right, out);
                case RK23, RK45, DOP853 -> RungeKuttaCore.evaluate(n, order, right - left,
                        (t - left) / (right - left), data, off, data, off + n, out);
            }
        }
    }
}
