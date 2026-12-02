#include "src/equation_systems/icns/source_terms/EBDragForcing.H"
#include "src/utilities/constants.H"
#include "AMReX_Gpu.H"
#include "AMReX_ParmParse.H"
#include "AMReX_REAL.H"

using namespace amrex::literals;

namespace kynema_sgf::pde::icns {

EBDragForcing::EBDragForcing(const CFDSim& sim)
    : m_time(sim.time())
    , m_sim(sim)
    , m_mesh(sim.mesh())
    , m_velocity(sim.repo().get_field("velocity"))
{
    amrex::ParmParse pp(identifier());
    // Input of the development branch that is not carried over
    if (pp.contains("bc_forcing_time_factor")) {
        amrex::Abort(
            "EBDragForcing.bc_forcing_time_factor is not an input; remove it "
            "(see the EBDragForcing documentation)");
    }
    pp.query("drag_coefficient", m_drag_coefficient);
    if (!(m_drag_coefficient >= 0.0_rt)) {
        amrex::Abort(
            "EBDragForcing.drag_coefficient must be >= 0, not " +
            std::to_string(m_drag_coefficient));
    }
    if (!sim.physics_manager().contains("EBDrag")) {
        amrex::Abort("EBDragForcing needs EBDrag in incflo.physics");
    }
}

EBDragForcing::~EBDragForcing() = default;

void EBDragForcing::operator()(
    const int lev, const FieldState fstate, amrex::MultiFab& src_term) const
{
    if (!m_sim.repo().field_exists("eb_blank")) {
        amrex::Abort("EBDragForcing needs the eb_blank field of EBDrag");
    }
    const auto& vel_arrs =
        m_velocity.state(field_impl::dof_state(fstate))(lev).const_arrays();
    const auto& blank_arrs =
        m_sim.repo().get_field("eb_blank")(lev).const_arrays();
    const auto& src_arrs = src_term.arrays();

    const auto& dx = m_mesh.Geom(lev).CellSizeArray();
    const amrex::Real Cd = m_drag_coefficient / dx[2];
    const amrex::Real cd_max = 1000.0_rt / dx[2];
    // The largest rate C |u| is Cd: the explicit update is unstable at
    // Cd dt >= 2
    const amrex::Real dt = m_time.delta_t();
    if (Cd * dt >= 2.0_rt) {
        amrex::Abort(
            "EBDragForcing: drag_coefficient / dz * dt = " +
            std::to_string(Cd * dt) + " on level " + std::to_string(lev) +
            "; the explicit drag is unstable at 2 or more. Reduce "
            "EBDragForcing.drag_coefficient or the time step");
    }

    amrex::ParallelFor(
        src_term, amrex::IntVect(0), AMREX_SPACEDIM,
        [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k, int n) noexcept {
            const auto& vel = vel_arrs[nbx];
            const amrex::Real m = std::sqrt(
                (vel(i, j, k, 0) * vel(i, j, k, 0)) +
                (vel(i, j, k, 1) * vel(i, j, k, 1)) +
                (vel(i, j, k, 2) * vel(i, j, k, 2)));
            const amrex::Real CdM = amrex::min<amrex::Real>(
                Cd / (m + kynema_sgf::constants::EPS), cd_max);
            src_arrs[nbx](i, j, k, n) -=
                CdM * m * vel(i, j, k, n) * blank_arrs[nbx](i, j, k);
        });
}

} // namespace kynema_sgf::pde::icns
