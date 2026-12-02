#ifndef EBDRAGTEMPFORCING_H
#define EBDRAGTEMPFORCING_H

#include "src/equation_systems/temperature/TemperatureSource.H"
#include "src/core/SimTime.H"
#include "src/CFDSim.H"
#include "AMReX_REAL.H"
#include "AMReX_GpuContainers.H"

using namespace amrex::literals;

namespace kynema_sgf::pde::temperature {

/** Relaxes the temperature inside an EBDrag body to a soil temperature
 *
 *      S = -C (theta - T_0) b,   C = min(C_d / (dz |u|), 10 / dz),
 *
 *  with C_d = `EBDragTempForcing.drag_coefficient` and b the solid fraction
 *  `eb_blank` of EBDrag. The form is that of the blanked-cell term of
 *  DragTempForcing. T_0 is `EBDragTempForcing.soil_temperature`, or, with
 *  `use_idw_soil_temp_model`, the inverse-distance weighted mean of the
 *  temperatures at the points idw_x, idw_y, idw_z:
 *
 *      T_0 = sum_p w_p T_p / sum_p w_p,   w_p = 1 / (d_p + eps),
 *
 *  with d_p the distance from the cell center to point p.
 *
 *  The source is explicit. The rate C reaches 10 / dz in a body at rest, and
 *  the run aborts when (10 / dz) dt >= 2, where theta - T_0 would grow
 *  without bound.
 */
class EBDragTempForcing : public TemperatureSource::Register<EBDragTempForcing>
{
public:
    static std::string identifier() { return "EBDragTempForcing"; }

    explicit EBDragTempForcing(const CFDSim& sim);

    ~EBDragTempForcing() override;

    void operator()(
        int lev, FieldState fstate, amrex::MultiFab& src_term) const override;

private:
    const SimTime& m_time;
    const CFDSim& m_sim;
    const amrex::AmrCore& m_mesh;
    const Field& m_velocity;
    const Field& m_temperature;
    amrex::Real m_drag_coefficient{1.0_rt};
    amrex::Real m_soil_temperature{300.0_rt};

    //! Inverse-distance weighted soil temperature
    bool m_use_idw_model{false};
    amrex::Gpu::DeviceVector<amrex::Real> m_idw_x;
    amrex::Gpu::DeviceVector<amrex::Real> m_idw_y;
    amrex::Gpu::DeviceVector<amrex::Real> m_idw_z;
    amrex::Gpu::DeviceVector<amrex::Real> m_idw_temp;
};

} // namespace kynema_sgf::pde::temperature

#endif
