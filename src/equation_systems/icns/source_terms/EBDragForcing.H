#ifndef EBDRAGFORCING_H
#define EBDRAGFORCING_H

#include "src/equation_systems/icns/MomentumSource.H"
#include "src/core/SimTime.H"
#include "src/CFDSim.H"
#include "AMReX_REAL.H"

using namespace amrex::literals;

namespace kynema_sgf::pde::icns {

/** Drag that brings the velocity to rest inside an EBDrag body
 *
 *  \ingroup icns_src
 *
 *  For each component n,
 *
 *      S_n = -C |u| u_n b,   C = min(C_d / (dz |u|), 1000 / dz),
 *
 *  with C_d = `EBDragForcing.drag_coefficient` and b the solid fraction
 *  `eb_blank` of EBDrag. Away from rest this is the linear relaxation
 *  S_n = -(C_d / dz) u_n b. The form is that of the blanked-cell drag of
 *  DragForcing.
 *
 *  The source is explicit: u decays by the factor 1 - (C_d / dz) dt per step.
 *  The run aborts when (C_d / dz) dt >= 2, where that factor is <= -1 and u
 *  grows without bound.
 */
class EBDragForcing : public MomentumSource::Register<EBDragForcing>
{
public:
    static std::string identifier() { return "EBDragForcing"; }

    explicit EBDragForcing(const CFDSim& sim);

    ~EBDragForcing() override;

    void operator()(
        int lev, FieldState fstate, amrex::MultiFab& src_term) const override;

private:
    const SimTime& m_time;
    const CFDSim& m_sim;
    const amrex::AmrCore& m_mesh;
    const Field& m_velocity;
    amrex::Real m_drag_coefficient{10.0_rt};
};

} // namespace kynema_sgf::pde::icns

#endif
