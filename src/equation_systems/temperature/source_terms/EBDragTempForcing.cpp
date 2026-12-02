#include "src/equation_systems/temperature/source_terms/EBDragTempForcing.H"
#include "src/utilities/constants.H"
#include "AMReX_Gpu.H"
#include "AMReX_ParmParse.H"
#include "AMReX_REAL.H"

using namespace amrex::literals;

namespace kynema_sgf::pde::temperature {

EBDragTempForcing::EBDragTempForcing(const CFDSim& sim)
    : m_time(sim.time())
    , m_sim(sim)
    , m_mesh(sim.mesh())
    , m_velocity(sim.repo().get_field("velocity"))
    , m_temperature(sim.repo().get_field("temperature"))
{
    amrex::ParmParse pp(identifier());
    // Inputs of the development branch that are not carried over
    for (const std::string key :
         {"bc_forcing_time_factor", "use_heatflux_model", "surface_heatflux",
          "thermal_conductivity", "boundary_layer_height"}) {
        if (pp.contains(key.c_str())) {
            amrex::Abort(
                "EBDragTempForcing." + key +
                " is not an input; remove it (see the EBDragTempForcing "
                "documentation)");
        }
    }

    pp.query("drag_coefficient", m_drag_coefficient);
    if (!(m_drag_coefficient >= 0.0_rt)) {
        amrex::Abort(
            "EBDragTempForcing.drag_coefficient must be >= 0, not " +
            std::to_string(m_drag_coefficient));
    }

    pp.query("use_idw_soil_temp_model", m_use_idw_model);
    if (!m_use_idw_model) {
        pp.query("soil_temperature", m_soil_temperature);
        if (!(m_soil_temperature > 0.0_rt)) {
            amrex::Abort(
                "EBDragTempForcing.soil_temperature must be > 0 K, not " +
                std::to_string(m_soil_temperature));
        }
        for (const std::string key : {"idw_x", "idw_y", "idw_z", "idw_temp"}) {
            if (pp.contains(key.c_str())) {
                amrex::Abort(
                    "EBDragTempForcing." + key +
                    " needs EBDragTempForcing.use_idw_soil_temp_model = true");
            }
        }
    } else {
        if (pp.contains("soil_temperature")) {
            amrex::Abort(
                "EBDragTempForcing.soil_temperature is not used with "
                "EBDragTempForcing.use_idw_soil_temp_model = true; remove it");
        }
        amrex::Vector<amrex::Real> idw_x;
        amrex::Vector<amrex::Real> idw_y;
        amrex::Vector<amrex::Real> idw_z;
        amrex::Vector<amrex::Real> idw_temp;
        pp.getarr("idw_x", idw_x);
        pp.getarr("idw_y", idw_y);
        pp.getarr("idw_z", idw_z);
        pp.getarr("idw_temp", idw_temp);
        const auto npts = idw_x.size();
        if ((npts == 0) || (idw_y.size() != npts) || (idw_z.size() != npts) ||
            (idw_temp.size() != npts)) {
            amrex::Abort(
                "EBDragTempForcing.idw_x, idw_y, idw_z and idw_temp must have "
                "the same length of at least 1");
        }
        for (const auto t : idw_temp) {
            if (!(t > 0.0_rt)) {
                amrex::Abort(
                    "EBDragTempForcing.idw_temp values must be > 0 K, not " +
                    std::to_string(t));
            }
        }
        m_idw_x.resize(npts);
        m_idw_y.resize(npts);
        m_idw_z.resize(npts);
        m_idw_temp.resize(npts);
        amrex::Gpu::copy(
            amrex::Gpu::hostToDevice, idw_x.begin(), idw_x.end(),
            m_idw_x.begin());
        amrex::Gpu::copy(
            amrex::Gpu::hostToDevice, idw_y.begin(), idw_y.end(),
            m_idw_y.begin());
        amrex::Gpu::copy(
            amrex::Gpu::hostToDevice, idw_z.begin(), idw_z.end(),
            m_idw_z.begin());
        amrex::Gpu::copy(
            amrex::Gpu::hostToDevice, idw_temp.begin(), idw_temp.end(),
            m_idw_temp.begin());
        amrex::Gpu::streamSynchronize();
        amrex::Print() << "EBDragTempForcing: inverse-distance soil "
                          "temperature from "
                       << npts << " points" << std::endl;
    }

    if (!sim.physics_manager().contains("EBDrag")) {
        amrex::Abort("EBDragTempForcing needs EBDrag in incflo.physics");
    }
}

EBDragTempForcing::~EBDragTempForcing() = default;

void EBDragTempForcing::operator()(
    const int lev, const FieldState fstate, amrex::MultiFab& src_term) const
{
    if (!m_sim.repo().field_exists("eb_blank")) {
        amrex::Abort("EBDragTempForcing needs the eb_blank field of EBDrag");
    }
    const auto& vel_arrs =
        m_velocity.state(field_impl::dof_state(fstate))(lev).const_arrays();
    const auto& temp_arrs =
        m_temperature.state(field_impl::dof_state(fstate))(lev).const_arrays();
    const auto& blank_arrs =
        m_sim.repo().get_field("eb_blank")(lev).const_arrays();
    const auto& src_arrs = src_term.arrays();

    const auto& geom = m_mesh.Geom(lev);
    const auto& problo = geom.ProbLoArray();
    const auto& dx = geom.CellSizeArray();
    const amrex::Real Cd = m_drag_coefficient / dx[2];
    const amrex::Real cd_max = 10.0_rt / dx[2];
    // The rate C reaches cd_max in a body at rest: the explicit update is
    // unstable at cd_max dt >= 2
    const amrex::Real dt = m_time.delta_t();
    if ((m_drag_coefficient > 0.0_rt) && (cd_max * dt >= 2.0_rt)) {
        amrex::Abort(
            "EBDragTempForcing: 10 / dz * dt = " + std::to_string(cd_max * dt) +
            " on level " + std::to_string(lev) +
            "; the explicit soil-temperature relaxation is unstable at 2 or "
            "more. Reduce the time step");
    }
    const amrex::Real T0_const = m_soil_temperature;
    const bool use_idw = m_use_idw_model;
    const int npts = static_cast<int>(m_idw_temp.size());
    const amrex::Real* idw_x = m_idw_x.data();
    const amrex::Real* idw_y = m_idw_y.data();
    const amrex::Real* idw_z = m_idw_z.data();
    const amrex::Real* idw_temp = m_idw_temp.data();

    amrex::ParallelFor(
        src_term, [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
            const amrex::Real b = blank_arrs[nbx](i, j, k);
            if (b <= 0.0_rt) {
                return;
            }
            amrex::Real T0 = T0_const;
            if (use_idw) {
                const amrex::Real x = problo[0] + ((i + 0.5_rt) * dx[0]);
                const amrex::Real y = problo[1] + ((j + 0.5_rt) * dx[1]);
                const amrex::Real z = problo[2] + ((k + 0.5_rt) * dx[2]);
                amrex::Real wsum = 0.0_rt;
                amrex::Real wtsum = 0.0_rt;
                for (int p = 0; p < npts; ++p) {
                    const amrex::Real ddx = x - idw_x[p];
                    const amrex::Real ddy = y - idw_y[p];
                    const amrex::Real ddz = z - idw_z[p];
                    const amrex::Real w =
                        1.0_rt /
                        (std::sqrt((ddx * ddx) + (ddy * ddy) + (ddz * ddz)) +
                         kynema_sgf::constants::EPS);
                    wsum += w;
                    wtsum += w * idw_temp[p];
                }
                T0 = wtsum / wsum;
            }
            const auto& vel = vel_arrs[nbx];
            const amrex::Real m = std::sqrt(
                (vel(i, j, k, 0) * vel(i, j, k, 0)) +
                (vel(i, j, k, 1) * vel(i, j, k, 1)) +
                (vel(i, j, k, 2) * vel(i, j, k, 2)));
            const amrex::Real CdM = amrex::min<amrex::Real>(
                Cd / (m + kynema_sgf::constants::EPS), cd_max);
            src_arrs[nbx](i, j, k) -= CdM * (temp_arrs[nbx](i, j, k) - T0) * b;
        });
}

} // namespace kynema_sgf::pde::temperature
