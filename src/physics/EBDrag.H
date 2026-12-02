#ifndef EBDRAG_H
#define EBDRAG_H

#include "src/core/Physics.H"
#include "src/core/Field.H"
#include "src/CFDSim.H"

namespace kynema_sgf::ebdrag {

/** Immersed-body blanking from an AMReX EB2 geometry
 *  \ingroup physics
 *
 *  Builds the geometry given in the `eb2` namespace (box, cylinder, plane,
 *  sphere, parser or stl; torus aborts) on every AMR level and stores the solid
 *  fraction of each cell, 1 - vfrac, in the field `eb_blank`: 1 inside the
 *  body, 0 in the fluid and between 0 and 1 in cut cells. `EBDragForcing` and
 *  `EBDragTempForcing` apply their drag in proportion to it.
 *
 *  The flow solver itself does not use embedded boundaries: the body enters
 *  only through these source terms. Requires a build with
 *  KYNEMA_SGF_ENABLE_EB=ON.
 */
class EBDrag : public Physics::Register<EBDrag>
{
public:
    static std::string identifier() { return "EBDrag"; }

    explicit EBDrag(CFDSim& sim);

    ~EBDrag() override = default;

    //! Solid fraction of one level from the eb2 geometry
    void compute_solid_fraction(int level);

    //! Built as each level is made, so that refinement can tag on eb_blank
    void initialize_fields(int level, const amrex::Geometry& geom) override;

    void pre_init_actions() override {}

    //! Nothing to do: on restart the levels are made from scratch, which
    //! calls initialize_fields, and eb_blank is not read from the checkpoint
    void post_init_actions() override {}

    void post_regrid_actions() override;

    void pre_advance_work() override {}

    void post_advance_work() override {}

private:
    CFDSim& m_sim;

    //! Solid fraction of each cell, 1 - vfrac
    Field& m_eb_blank;
};

} // namespace kynema_sgf::ebdrag

#endif
