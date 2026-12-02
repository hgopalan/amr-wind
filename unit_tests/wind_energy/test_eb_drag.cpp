// Tests of EBDrag, EBDragForcing and EBDragTempForcing (KYNEMA_SGF_ENABLE_EB)
#include "ks_test_utils/MeshTest.H"
#include "ks_test_utils/test_utils.H"
#include "src/physics/EBDrag.H"
#include "src/equation_systems/icns/source_terms/EBDragForcing.H"
#include "src/equation_systems/temperature/source_terms/EBDragTempForcing.H"
#include "AMReX_EB2.H"
#include "AMReX_ParReduce.H"
#include "AMReX_REAL.H"
#include <cmath>
#include <limits>
#include <numbers>

using namespace amrex::literals;

namespace kynema_sgf_tests {

namespace {

//! Round-off tolerance for values of order one, in double or single precision
constexpr amrex::Real tol =
    1000.0_rt * std::numeric_limits<amrex::Real>::epsilon();

// The device lambdas sit in free functions: nvcc does not accept them in the
// private TestBody of a TEST_F

//! Largest |a(i,j,k,n) - c_n b| over valid cells, b the solid fraction
amrex::Real max_error_scaled(
    const amrex::MultiFab& a,
    const amrex::MultiFab& blank,
    const int ncomp,
    const amrex::GpuArray<amrex::Real, 3> c)
{
    const auto& a_arrs = a.const_arrays();
    const auto& b_arrs = blank.const_arrays();
    amrex::Real err = amrex::ParReduce(
        amrex::TypeList<amrex::ReduceOpMax>{}, amrex::TypeList<amrex::Real>{},
        a, amrex::IntVect(0),
        [=] AMREX_GPU_DEVICE(
            int nbx, int i, int j, int k) -> amrex::GpuTuple<amrex::Real> {
            amrex::Real e = 0.0_rt;
            for (int n = 0; n < ncomp; ++n) {
                e = amrex::max(
                    e, std::abs(
                           a_arrs[nbx](i, j, k, n) -
                           (c[n] * b_arrs[nbx](i, j, k))));
            }
            return {e};
        });
    amrex::ParallelDescriptor::ReduceRealMax(err);
    return err;
}

//! Largest |b - b_exact| over valid and ghost cells, where b_exact is 1 in
//! the cells lo <= (i, j, k) <= hi and 0 elsewhere. i and j are taken
//! modulo n (periodic x and y); k is not (walls in z).
amrex::Real max_error_cell_box(
    const amrex::MultiFab& blank,
    const amrex::IntVect& ngrow,
    const amrex::IntVect lo,
    const amrex::IntVect hi,
    const int n)
{
    const auto& b_arrs = blank.const_arrays();
    amrex::Real err = amrex::ParReduce(
        amrex::TypeList<amrex::ReduceOpMax>{}, amrex::TypeList<amrex::Real>{},
        blank, ngrow,
        [=] AMREX_GPU_DEVICE(
            int nbx, int i, int j, int k) -> amrex::GpuTuple<amrex::Real> {
            const int ip = ((i % n) + n) % n;
            const int jp = ((j % n) + n) % n;
            const bool inside = (ip >= lo[0]) && (ip <= hi[0]) &&
                                (jp >= lo[1]) && (jp <= hi[1]) &&
                                (k >= lo[2]) && (k <= hi[2]);
            return {
                std::abs(b_arrs[nbx](i, j, k) - (inside ? 1.0_rt : 0.0_rt))};
        });
    amrex::ParallelDescriptor::ReduceRealMax(err);
    return err;
}

} // namespace

class EBDragTest : public MeshTest
{
protected:
    void populate_parameters() override
    {
        MeshTest::populate_parameters();
        {
            amrex::ParmParse pp("amr");
            amrex::Vector<int> ncell{{m_n, m_n, m_n}};
            pp.addarr("n_cell", ncell);
            // Several boxes, so that the blanking crosses box boundaries
            pp.add("max_grid_size", m_n / 2);
            pp.add("blocking_factor", 2);
        }
        {
            amrex::ParmParse pp("geometry");
            amrex::Vector<amrex::Real> problo{{0.0_rt, 0.0_rt, 0.0_rt}};
            amrex::Vector<amrex::Real> probhi{{m_len, m_len, m_len}};
            amrex::Vector<int> periodic{{1, 1, 0}};
            pp.addarr("prob_lo", problo);
            pp.addarr("prob_hi", probhi);
            pp.addarr("is_periodic", periodic);
        }
        for (const std::string face : {"zlo", "zhi"}) {
            amrex::ParmParse pp(face);
            pp.add("type", std::string("slip_wall"));
        }
        {
            amrex::ParmParse pp("incflo");
            amrex::Vector<std::string> physics{"EBDrag"};
            pp.addarr("physics", physics);
        }
    }

    //! A box body; its faces cut cells at quarter and half widths
    static void set_box()
    {
        amrex::ParmParse pp("eb2");
        pp.add("geom_type", std::string("box"));
        pp.addarr(
            "box_lo", amrex::Vector<amrex::Real>{2.25_rt, 2.5_rt, 1.75_rt});
        pp.addarr(
            "box_hi", amrex::Vector<amrex::Real>{5.5_rt, 6.25_rt, 4.5_rt});
        pp.add("box_has_fluid_inside", 0);
    }

    //! A box body with its faces on cell faces: cells 0-2 in x, 3-5 in y
    //! and up to 3 in z. It extends through the x periodic seam's low side
    //! and below the domain, so that ghost cells on both are solid.
    static void set_aligned_box()
    {
        amrex::ParmParse pp("eb2");
        pp.add("geom_type", std::string("box"));
        pp.addarr(
            "box_lo", amrex::Vector<amrex::Real>{0.0_rt, 3.0_rt, -2.0_rt});
        pp.addarr("box_hi", amrex::Vector<amrex::Real>{3.0_rt, 6.0_rt, 4.0_rt});
        pp.add("box_has_fluid_inside", 0);
    }

    //! Mesh, EBDrag and its blanking; returns eb_blank
    kynema_sgf::Field& setup()
    {
        populate_parameters();
        initialize_mesh();
        sim().pde_manager().register_icns();
        sim().init_physics();
        const int nlevels = sim().repo().num_active_levels();
        for (auto& pp : sim().physics()) {
            for (int lev = 0; lev < nlevels; ++lev) {
                pp->initialize_fields(lev, sim().mesh().Geom(lev));
            }
        }
        return sim().repo().get_field("eb_blank");
    }

    [[nodiscard]] amrex::Real cell_volume() const
    {
        const amrex::Real d = m_len / m_n;
        return d * d * d;
    }

    int m_n{8};
    amrex::Real m_len{8.0_rt};
};

//! Solid fraction of a box: 1 inside, 0 outside, exact in cells cut by one
//! face, and the box volume in total
TEST_F(EBDragTest, solid_fraction_box)
{
    set_box();
    const auto& blank = setup();
    // Inside and outside
    EXPECT_EQ(utils::field_probe(blank, 0, 4, 4, 3), 1.0_rt);
    EXPECT_EQ(utils::field_probe(blank, 0, 0, 0, 0), 0.0_rt);
    EXPECT_EQ(utils::field_probe(blank, 0, 7, 7, 7), 0.0_rt);
    // Cut by one face: x = 2.25 leaves 0.75 of cell 2; x = 5.5 leaves 0.5 of
    // cell 5; y = 6.25 leaves 0.25 of cell 6; z = 1.75 leaves 0.25 of cell 1
    EXPECT_NEAR(utils::field_probe(blank, 0, 2, 4, 3), 0.75_rt, tol);
    EXPECT_NEAR(utils::field_probe(blank, 0, 5, 4, 3), 0.5_rt, tol);
    EXPECT_NEAR(utils::field_probe(blank, 0, 4, 6, 3), 0.25_rt, tol);
    EXPECT_NEAR(utils::field_probe(blank, 0, 4, 4, 1), 0.25_rt, tol);
    // Total solid volume vs the box volume 3.25 x 3.75 x 2.75. EB2 keeps one
    // cut plane per cell, so cells along an edge of the box lose part of
    // their solid volume: the total is 10.4 % low with 3 to 4 cells across
    // the box, and 4.19 % on a mesh twice as fine (next test)
    const amrex::Real exact = 3.25_rt * 3.75_rt * 2.75_rt;
    const amrex::Real vol = blank(0).sum(0) * cell_volume();
    EXPECT_LT(vol, exact);
    EXPECT_NEAR(vol, exact, 0.11_rt * exact);
    EXPECT_GE(utils::field_min(blank), 0.0_rt);
    EXPECT_LE(utils::field_max(blank), 1.0_rt);
}

//! The box volume on a mesh twice as fine. The faces x = 2.25, y = 6.25 and
//! z = 1.75 still cut cells, and the solid volume is 4.19 % low against
//! 10.4 % on the 1 m mesh. The loss is larger than half of each edge cell
//! alone would give (0.9 %), and falls at about first order here.
TEST_F(EBDragTest, solid_fraction_box_refined)
{
    m_n = 16;
    set_box();
    const auto& blank = setup();
    const amrex::Real exact = 3.25_rt * 3.75_rt * 2.75_rt;
    const amrex::Real vol = blank(0).sum(0) * cell_volume();
    // Measured: 32.11197917
    EXPECT_NEAR(vol, 32.11197917_rt, 1.0e-6_rt * exact);
    EXPECT_NEAR(vol / exact, 1.0_rt - 0.0419_rt, 0.0005_rt);
    // Cut by one face: x = 2.25 leaves 0.5 of cell 4 on the 0.5 m mesh
    EXPECT_NEAR(utils::field_probe(blank, 0, 4, 8, 6), 0.5_rt, tol);
}

//! A box with its faces on cell faces is blanked exactly, in valid cells
//! and in ghost cells: periodic in x and y, below the domain in z
TEST_F(EBDragTest, solid_fraction_box_aligned)
{
    set_aligned_box();
    const auto& blank = setup();
    EXPECT_EQ(
        max_error_cell_box(
            blank(0), blank.num_grow(), {0, 3, -1}, {2, 5, 3}, m_n),
        0.0_rt);
    EXPECT_EQ(blank(0).sum(0) * cell_volume(), 36.0_rt);
    // The index space is popped once eb_blank is built: FillPatch keeps its
    // paths without EB
    EXPECT_EQ(amrex::EB2::TopIndexSpaceIfPresent(), nullptr);
}

//! eb_blank is rebuilt after a regrid
TEST_F(EBDragTest, solid_fraction_rebuilt_on_regrid)
{
    set_aligned_box();
    auto& blank = setup();
    blank.setVal(-1.0_rt);
    for (auto& pp : sim().physics()) {
        pp->post_regrid_actions();
    }
    EXPECT_EQ(
        max_error_cell_box(
            blank(0), blank.num_grow(), {0, 3, -1}, {2, 5, 3}, m_n),
        0.0_rt);
}

//! Total solid volume of a sphere on a finer mesh
TEST_F(EBDragTest, solid_fraction_sphere_volume)
{
    m_n = 32;
    {
        amrex::ParmParse pp("eb2");
        pp.add("geom_type", std::string("sphere"));
        pp.addarr(
            "sphere_center",
            amrex::Vector<amrex::Real>{4.0_rt, 4.0_rt, 4.0_rt});
        pp.add("sphere_radius", 2.5_rt);
        pp.add("sphere_has_fluid_inside", 0);
    }
    const auto& blank = setup();
    const amrex::Real vol = blank(0).sum(0) * cell_volume();
    const amrex::Real exact = 4.0_rt / 3.0_rt *
                              std::numbers::pi_v<amrex::Real> * 2.5_rt *
                              2.5_rt * 2.5_rt;
    // 0.50 % low with 10 cells per radius
    EXPECT_NEAR(vol, exact, 0.01_rt * exact);
    EXPECT_EQ(utils::field_probe(blank, 0, 16, 16, 16), 1.0_rt);
    EXPECT_EQ(utils::field_probe(blank, 0, 0, 0, 0), 0.0_rt);
}

//! S_n = -min(Cd / (dz |u|), 1000 / dz) |u| u_n b, applied once per component
TEST_F(EBDragTest, momentum_source)
{
    set_box();
    {
        amrex::ParmParse pp("EBDragForcing");
        pp.add("drag_coefficient", 10.0_rt);
    }
    const auto& blank = setup();
    auto& vel = sim().repo().get_field("velocity");
    const amrex::Real u[3] = {3.0_rt, -4.0_rt, 12.0_rt}; // |u| = 13
    for (int n = 0; n < 3; ++n) {
        vel.setVal(u[n], n, 1, vel.num_grow()[0]);
    }
    auto& src = sim().repo().declare_field("ebdrag_src", 3, 0);
    src.setVal(0.0_rt);
    const kynema_sgf::pde::icns::EBDragForcing forcing(sim());
    forcing(0, kynema_sgf::FieldState::New, src(0));
    // |u| = 13 > Cd / cd_max: S_n = -(Cd / dz) u_n b, dz = 1
    const amrex::Real err = max_error_scaled(
        src(0), blank(0), 3,
        {-10.0_rt * u[0], -10.0_rt * u[1], -10.0_rt * u[2]});
    EXPECT_LT(err, 100.0_rt * tol);
    EXPECT_NEAR(
        utils::field_probe(src, 0, 4, 4, 3, 0), -30.0_rt, 100.0_rt * tol);
    EXPECT_NEAR(
        utils::field_probe(src, 0, 2, 4, 3, 2), -90.0_rt, 100.0_rt * tol);
    EXPECT_EQ(utils::field_probe(src, 0, 0, 0, 0, 1), 0.0_rt);

    // Near rest the rate is capped at 1000 / dz: S_n = -1000 |u| u_n b
    vel.setVal(0.0_rt);
    vel.setVal(1.0e-4_rt, 0, 1, vel.num_grow()[0]);
    src.setVal(0.0_rt);
    forcing(0, kynema_sgf::FieldState::New, src(0));
    EXPECT_NEAR(
        utils::field_probe(src, 0, 4, 4, 3, 0), -1000.0_rt * 1.0e-8_rt,
        1.0e-5_rt * tol);
}

//! S = -min(Cd / (dz |u|), 10 / dz) (theta - T0) b, applied once
TEST_F(EBDragTest, temperature_source_constant)
{
    set_box();
    {
        amrex::ParmParse pp("EBDragTempForcing");
        pp.add("drag_coefficient", 1.0_rt);
        pp.add("soil_temperature", 300.0_rt);
    }
    const auto& blank = setup();
    auto& temp = sim().repo().declare_field("temperature", 1, 1);
    temp.setVal(310.0_rt);
    auto& vel = sim().repo().get_field("velocity");
    vel.setVal(0.0_rt);
    vel.setVal(13.0_rt, 0, 1, vel.num_grow()[0]);
    auto& src = sim().repo().declare_field("ebdrag_temp_src", 1, 0);
    src.setVal(0.0_rt);
    const kynema_sgf::pde::temperature::EBDragTempForcing forcing(sim());
    forcing(0, kynema_sgf::FieldState::New, src(0));
    // C = min(1 / 13, 10) = 1 / 13
    const amrex::Real err = max_error_scaled(
        src(0), blank(0), 1, {-10.0_rt / 13.0_rt, 0.0_rt, 0.0_rt});
    EXPECT_LT(err, tol);
    EXPECT_NEAR(utils::field_probe(src, 0, 4, 4, 3), -10.0_rt / 13.0_rt, tol);
    EXPECT_NEAR(
        utils::field_probe(src, 0, 2, 4, 3), -0.75_rt * 10.0_rt / 13.0_rt, tol);

    // At rest C = 10 / dz
    vel.setVal(0.0_rt);
    src.setVal(0.0_rt);
    forcing(0, kynema_sgf::FieldState::New, src(0));
    EXPECT_NEAR(utils::field_probe(src, 0, 4, 4, 3), -100.0_rt, 100.0_rt * tol);
}

//! Inverse-distance soil temperature from two points
TEST_F(EBDragTest, temperature_source_idw)
{
    set_box();
    // Points at the centers of cells (3, 4, 3) and (5, 4, 3)
    {
        amrex::ParmParse pp("EBDragTempForcing");
        pp.add("drag_coefficient", 1.0_rt);
        pp.add("use_idw_soil_temp_model", true);
        pp.addarr("idw_x", amrex::Vector<amrex::Real>{3.5_rt, 5.5_rt});
        pp.addarr("idw_y", amrex::Vector<amrex::Real>{4.5_rt, 4.5_rt});
        pp.addarr("idw_z", amrex::Vector<amrex::Real>{3.5_rt, 3.5_rt});
        pp.addarr("idw_temp", amrex::Vector<amrex::Real>{290.0_rt, 296.0_rt});
    }
    setup();
    auto& temp = sim().repo().declare_field("temperature", 1, 1);
    temp.setVal(300.0_rt);
    auto& vel = sim().repo().get_field("velocity");
    vel.setVal(0.0_rt); // C = 10 / dz = 10
    auto& src = sim().repo().declare_field("ebdrag_temp_src", 1, 0);
    src.setVal(0.0_rt);
    const kynema_sgf::pde::temperature::EBDragTempForcing forcing(sim());
    forcing(0, kynema_sgf::FieldState::New, src(0));
    // Cell (4, 4, 3) is 1 from both points: T0 = 293
    EXPECT_NEAR(utils::field_probe(src, 0, 4, 4, 3), -70.0_rt, 1000.0_rt * tol);
    // Cell (3, 4, 3) holds point 1: T0 = 290 to round-off
    EXPECT_NEAR(
        utils::field_probe(src, 0, 3, 4, 3), -100.0_rt,
        amrex::max(1.0e-6_rt, 1000.0_rt * tol));
    // Cell (4, 5, 3): d1 = d2 = sqrt(2): T0 = 293
    EXPECT_NEAR(utils::field_probe(src, 0, 4, 5, 3), -70.0_rt, 1000.0_rt * tol);
    // Cell (3, 4, 2): d1 = 1, d2 = sqrt(5)
    const amrex::Real w1 = 1.0_rt;
    const amrex::Real w2 = 1.0_rt / std::sqrt(5.0_rt);
    const amrex::Real T0 = ((w1 * 290.0_rt) + (w2 * 296.0_rt)) / (w1 + w2);
    EXPECT_NEAR(
        utils::field_probe(src, 0, 3, 4, 2), -10.0_rt * (300.0_rt - T0),
        1000.0_rt * tol);
}

//! Inputs out of range or removed abort with the input named
TEST_F(EBDragTest, input_checks)
{
    const auto expect_abort = [](const auto& fn, const std::string& msg) {
        try {
            fn();
            ADD_FAILURE() << "did not abort: " << msg;
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find(msg), std::string::npos)
                << e.what();
        }
    };
    // No geometry
    expect_abort([&]() { setup(); }, "eb2.geom_type must be set");
}

TEST_F(EBDragTest, input_checks_all_regular)
{
    {
        amrex::ParmParse pp("eb2");
        pp.add("geom_type", std::string("all_regular"));
    }
    try {
        setup();
        ADD_FAILURE() << "did not abort";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("all_regular"), std::string::npos)
            << e.what();
    }
}

TEST_F(EBDragTest, input_checks_torus)
{
    {
        amrex::ParmParse pp("eb2");
        pp.add("geom_type", std::string("torus"));
    }
    try {
        setup();
        ADD_FAILURE() << "did not abort";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("parser"), std::string::npos)
            << e.what();
    }
}

TEST_F(EBDragTest, input_checks_sources)
{
    set_box();
    setup();
    sim().repo().declare_field("temperature", 1, 1);
    const auto expect_abort = [](const auto& fn, const std::string& msg) {
        try {
            fn();
            ADD_FAILURE() << "did not abort: " << msg;
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find(msg), std::string::npos)
                << e.what();
        }
    };
    const auto mom = [&]() {
        const kynema_sgf::pde::icns::EBDragForcing f(sim());
    };
    const auto tmp = [&]() {
        const kynema_sgf::pde::temperature::EBDragTempForcing f(sim());
    };
    {
        amrex::ParmParse pp("EBDragForcing");
        pp.add("drag_coefficient", -1.0_rt);
        expect_abort(mom, "EBDragForcing.drag_coefficient");
        pp.remove("drag_coefficient");
        pp.add("bc_forcing_time_factor", 5.0_rt);
        expect_abort(mom, "EBDragForcing.bc_forcing_time_factor");
        pp.remove("bc_forcing_time_factor");
    }
    amrex::ParmParse pp("EBDragTempForcing");
    pp.add("drag_coefficient", -1.0_rt);
    expect_abort(tmp, "EBDragTempForcing.drag_coefficient");
    pp.remove("drag_coefficient");
    pp.add("soil_temperature", 0.0_rt);
    expect_abort(tmp, "EBDragTempForcing.soil_temperature");
    pp.remove("soil_temperature");
    for (const std::string key :
         {"bc_forcing_time_factor", "use_heatflux_model", "surface_heatflux",
          "thermal_conductivity", "boundary_layer_height"}) {
        pp.add(key, 1.0_rt);
        expect_abort(tmp, "EBDragTempForcing." + key);
        pp.remove(key);
    }
    pp.addarr("idw_x", amrex::Vector<amrex::Real>{1.0_rt});
    expect_abort(tmp, "use_idw_soil_temp_model = true");
    pp.add("use_idw_soil_temp_model", true);
    pp.addarr("idw_y", amrex::Vector<amrex::Real>{1.0_rt, 2.0_rt});
    pp.addarr("idw_z", amrex::Vector<amrex::Real>{1.0_rt});
    pp.addarr("idw_temp", amrex::Vector<amrex::Real>{300.0_rt});
    expect_abort(tmp, "same length");
    pp.remove("idw_y");
    pp.addarr("idw_y", amrex::Vector<amrex::Real>{1.0_rt});
    pp.add("soil_temperature", 300.0_rt);
    expect_abort(tmp, "EBDragTempForcing.soil_temperature is not used");
    pp.remove("soil_temperature");
    pp.remove("idw_temp");
    pp.addarr("idw_temp", amrex::Vector<amrex::Real>{-1.0_rt});
    expect_abort(tmp, "EBDragTempForcing.idw_temp");
}

//! The explicit sources abort where their update factor reaches -1
TEST_F(EBDragTest, explicit_stability_limit)
{
    set_box();
    {
        amrex::ParmParse pp("EBDragForcing");
        pp.add("drag_coefficient", 10.0_rt);
    }
    setup();
    sim().repo().declare_field("temperature", 1, 1).setVal(300.0_rt);
    sim().repo().get_field("velocity").setVal(0.0_rt);
    auto& src_u = sim().repo().declare_field("ebdrag_src", 3, 0);
    auto& src_t = sim().repo().declare_field("ebdrag_temp_src", 1, 0);
    const kynema_sgf::pde::icns::EBDragForcing mom(sim());
    const kynema_sgf::pde::temperature::EBDragTempForcing tmp(sim());
    // Momentum: (Cd / dz) dt = 10 dt; temperature: (10 / dz) dt = 10 dt
    sim().time().delta_t() = 0.199_rt;
    EXPECT_NO_THROW(mom(0, kynema_sgf::FieldState::New, src_u(0)));
    EXPECT_NO_THROW(tmp(0, kynema_sgf::FieldState::New, src_t(0)));
    sim().time().delta_t() = 0.2_rt;
    EXPECT_THROW(
        mom(0, kynema_sgf::FieldState::New, src_u(0)), std::runtime_error);
    EXPECT_THROW(
        tmp(0, kynema_sgf::FieldState::New, src_t(0)), std::runtime_error);
}

} // namespace kynema_sgf_tests
