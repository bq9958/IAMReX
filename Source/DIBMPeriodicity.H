#ifndef IAMREX_DIBM_PERIODICITY_H
#define IAMREX_DIBM_PERIODICITY_H

#include <AMReX_Geometry.H>
#include <AMReX_RealVect.H>
#include <cmath>

namespace dibm {

// Copy this value into device kernels. Particle state and output always use
// continuous coordinates. Only positions used to access the mesh are wrapped.
struct PeriodicDomain {
    using Real = amrex::Real;
    using RealVect = amrex::RealVect;
    amrex::GpuArray<Real, AMREX_SPACEDIM> lo{}, hi{}, length{};
    amrex::GpuArray<int, AMREX_SPACEDIM> first{}, cells{};

    void define (amrex::Geometry const& geom) noexcept
    {
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            lo[d] = geom.ProbLo(d);
            hi[d] = geom.ProbHi(d);
            // Keep a positive divisor even on wall axes. Optimised host builds
            // can evaluate the division speculatively with FP traps enabled.
            length[d] = hi[d] - lo[d];
            first[d] = geom.Domain().smallEnd(d);
            cells[d] = geom.isPeriodic(d) ? geom.Domain().length(d) : 0;
        }
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    bool isPeriodic (int d) const noexcept { return cells[d] > 0; }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real wrap (Real x, int d) const noexcept
    {
        if (!isPeriodic(d) || (x >= lo[d] && x < hi[d])) return x;
        x -= length[d] * std::floor((x - lo[d]) / length[d]);
        // Round-off at an exact multiple must not give a marker at ProbHi.
        return (x >= hi[d] || x < lo[d]) ? lo[d] : x;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    RealVect wrap (RealVect p) const noexcept
    {
        for (int d = 0; d < AMREX_SPACEDIM; ++d) p[d] = wrap(p[d], d);
        return p;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real delta (Real dx, int d) const noexcept
    {
        const Real L = length[d];
        if (isPeriodic(d) && (dx < -Real(0.5)*L || dx >= Real(0.5)*L)) {
            dx -= L * std::floor(dx / L + Real(0.5));
        }
        return dx;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    RealVect displacement (RealVect p, RealVect const& centre) const noexcept
    {
        for (int d = 0; d < AMREX_SPACEDIM; ++d) p[d] = delta(p[d] - centre[d], d);
        return p;
    }

    // Project a cell-centred support box onto disjoint parts of the primary
    // domain, including corners. Leave non-periodic axes intact for wall checks.
    template <class F>
    void forEachImage (amrex::Box box, F const& visit, int axis = 0) const
    {
        for (int d = axis; d < AMREX_SPACEDIM; ++d) {
            if (!isPeriodic(d)) continue;
            const int n = cells[d], begin = first[d], end = begin + n;
            if (box.smallEnd(d) >= begin && box.bigEnd(d) < end) continue;
            const int width = box.length(d);
            if (width >= n) {
                box.setSmall(d, begin).setBig(d, end - 1);
                continue;
            }
            const int left = begin + ((box.smallEnd(d) - begin) % n + n) % n;
            const int right = left + width - 1;
            if (right >= end) {
                amrex::Box lower = box;
                lower.setSmall(d, begin).setBig(d, right - n);
                forEachImage(lower, visit, d + 1);
            }
            box.setSmall(d, left).setBig(d, amrex::min(right, end - 1));
        }
        visit(box);
    }
};

// DIBM owns a single particle container on the particle finest level.
inline PeriodicDomain& periodicity () noexcept
{
    static PeriodicDomain domain;
    return domain;
}
} // namespace dibm
#endif
