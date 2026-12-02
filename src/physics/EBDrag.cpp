#include "src/physics/EBDrag.H"
#include "src/CFDSim.H"
#include "src/utilities/IOManager.H"
#include "AMReX_ParmParse.H"
#include "AMReX_REAL.H"

#include <AMReX_EB2.H>
#include <AMReX_EBFabFactory.H>

using namespace amrex::literals;

namespace kynema_sgf::ebdrag {

EBDrag::EBDrag(CFDSim& sim)
    : m_sim(sim), m_eb_blank(sim.repo().declare_field("eb_blank", 1, 1, 1))
{
    // EB2::Build aborts when eb2.geom_type is missing; all_regular builds no
    // body, and the EBDrag source terms would then do nothing
    std::string geom_type;
    amrex::ParmParse pp_eb("eb2");
    if (!pp_eb.query("geom_type", geom_type)) {
        amrex::Abort("EBDrag: eb2.geom_type must be set");
    }
    if (geom_type == "all_regular") {
        amrex::Abort(
            "EBDrag: eb2.geom_type = all_regular builds no body; set a "
            "geometry");
    }
    // EB2::Build reads no torus_has_fluid_inside and builds the torus with
    // fluid inside and solid outside: as a body it would blank the domain
    if (geom_type == "torus") {
        amrex::Abort(
            "EBDrag: eb2.geom_type = torus is solid outside the torus in "
            "AMReX; build a solid torus with eb2.geom_type = parser");
    }
    // The geometry is built on the uniform mesh
    if (m_sim.has_mesh_mapping()) {
        amrex::Abort("EBDrag: mesh mapping is not supported");
    }
    amrex::Print() << "EBDrag: eb2.geom_type = " << geom_type << std::endl;
    m_sim.io_manager().register_output_var("eb_blank");
}

void EBDrag::compute_solid_fraction(const int level)
{
    BL_PROFILE(
        "kynema-sgf::" + this->identifier() + "::compute_solid_fraction");
    const auto& mesh = m_sim.mesh();
    const auto& geom = mesh.Geom(level);
    const int nghost = m_eb_blank.num_grow()[0];

    // An index space for this level alone: no coarsening is needed, so any
    // geometry and refinement ratio work. It is popped once the volume
    // fraction is copied, so that index spaces do not pile up over regrids.
    // ngrow = 4 is the EB2::Build default and covers the field ghost cells.
    constexpr int eb_ngrow = 4;
    static_assert(eb_ngrow >= 1);
    amrex::EB2::Build(geom, 0, 0, eb_ngrow);
    // Pop the index space even if an abort is turned into an exception
    // (unit tests): a leftover index space would switch later FillPatch
    // calls to their EB paths
    struct PopIndexSpace
    {
        PopIndexSpace() = default;
        PopIndexSpace(const PopIndexSpace&) = delete;
        PopIndexSpace& operator=(const PopIndexSpace&) = delete;
        PopIndexSpace(PopIndexSpace&&) = delete;
        PopIndexSpace& operator=(PopIndexSpace&&) = delete;
        ~PopIndexSpace() { amrex::EB2::IndexSpace::pop(); }
    };
    {
        const PopIndexSpace pop_guard;
        const auto factory = amrex::makeEBFabFactory(
            geom, mesh.boxArray(level), mesh.DistributionMap(level),
            {nghost, nghost, nghost}, amrex::EBSupport::volume);
        const auto& vfrac_arrs = factory->getVolFrac().const_arrays();
        const auto& blank_arrs = m_eb_blank(level).arrays();
        amrex::ParallelFor(
            m_eb_blank(level), m_eb_blank.num_grow(),
            [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
                blank_arrs[nbx](i, j, k) = 1.0_rt - vfrac_arrs[nbx](i, j, k);
            });
        // The factory owns the volume fraction: finish the kernel before it
        // goes out of scope
        amrex::Gpu::streamSynchronize();
    }
    // Periodic ghost cells take the value of their periodic image
    m_eb_blank(level).FillBoundary(geom.periodicity());
}

void EBDrag::initialize_fields(const int level, const amrex::Geometry& /*geom*/)
{
    compute_solid_fraction(level);
}

void EBDrag::post_regrid_actions()
{
    BL_PROFILE("kynema-sgf::" + this->identifier() + "::post_regrid_actions");
    const int nlevels = m_sim.repo().num_active_levels();
    for (int lev = 0; lev < nlevels; ++lev) {
        compute_solid_fraction(lev);
    }
}

} // namespace kynema_sgf::ebdrag
