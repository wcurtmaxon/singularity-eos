//------------------------------------------------------------------------------
// © 2021-2026. Triad National Security, LLC. All rights reserved.  This
// program was produced under U.S. Government contract 89233218CNA000001
// for Los Alamos National Laboratory (LANL), which is operated by Triad
// National Security, LLC for the U.S.  Department of Energy/National
// Nuclear Security Administration. All rights in the program are
// reserved by Triad National Security, LLC, and the U.S. Department of
// Energy/National Nuclear Security Administration. The Government is
// granted for itself and others acting on its behalf a nonexclusive,
// paid-up, irrevocable worldwide license in this material to reproduce,
// prepare derivative works, distribute copies to the public, perform
// publicly and display publicly, and to permit others to do so.
//------------------------------------------------------------------------------

// This file was made in part with generative AI.

#include <ports-of-call/portability.hpp>
#include <singularity-eos/eos/eos.hpp>

#ifndef CATCH_CONFIG_FAST_COMPILE
#include <catch2/catch_test_macros.hpp>
#endif

#include <test/eos_unit_test_helpers.hpp>

TEST_CASE("Ideal gas with radiation thermodynamic round trips", "[IdealGasRadiation]") {
  constexpr Real gm1 = 2.0 / 3.0;
  constexpr Real gas_cv = 1.0;
  constexpr Real a_radiation = 1.0;
  constexpr Real tol = 1.e-10;
  singularity::EOS host_eos = singularity::IdealGasRadiation(gm1, gas_cv, a_radiation);
  const auto device_eos = host_eos.GetOnDevice();
  int failures = 0;
  using namespace singularity::thermalqs;

  portableReduce(
      "Ideal gas with radiation round trips", 0, 3,
      PORTABLE_LAMBDA(const int i, int &failures) {
        const Real temperatures[] = {0.125, 1.0, 8.0};
        const Real T = temperatures[i];
        const Real rho = 0.75;
        const Real Er = a_radiation * T * T * T * T;
        const Real expected_energy = gas_cv * T + Er / rho;
        const Real expected_pressure = gm1 * rho * gas_cv * T + Er / 3.0;
        const Real B = gm1 * rho * gas_cv + 4.0 * Er / (3.0 * T);
        const Real heat_capacity_density = rho * gas_cv + 4.0 * Er / T;
        const Real expected_bulk_modulus =
            gm1 * rho * gas_cv * T + T * B * B / heat_capacity_density;

        Real density_value = rho;
        Real energy_value = expected_energy;
        Real temperature_value, pressure_value, cv, bmod;
        device_eos.FillEos(density_value, temperature_value, energy_value, pressure_value,
                           cv, bmod, temperature | pressure | specific_heat | bulk_modulus);
        failures += !isClose(temperature_value, T, tol);
        failures += !isClose(pressure_value, expected_pressure, tol);
        failures += !isClose(cv, heat_capacity_density / rho, tol);
        failures += !isClose(bmod, expected_bulk_modulus, tol);

        device_eos.DensityEnergyFromPressureTemperature(
            expected_pressure, T, static_cast<Real *>(nullptr), density_value, energy_value);
        failures += !isClose(density_value, rho, tol);
        failures += !isClose(energy_value, expected_energy, tol);

        energy_value = 0.0;
        device_eos.InternalEnergyFromDensityPressure(rho, expected_pressure, energy_value);
        failures += !isClose(energy_value, expected_energy, tol);
      },
      failures);
  CHECK(failures == 0);
}

TEST_CASE("Ideal gas with radiation recovers the gas and cold limits", "[IdealGasRadiation]") {
  constexpr Real gm1 = 0.4;
  constexpr Real cv = 2.0;
  constexpr Real rho = 3.0;
  constexpr Real T = 4.0;
  const singularity::IdealGasRadiation eos(gm1, cv, 0.0);
  CHECK(eos.InternalEnergyFromDensityTemperature(rho, T) == cv * T);
  CHECK(eos.TemperatureFromDensityInternalEnergy(rho, cv * T) == T);
  CHECK(isClose(eos.PressureFromDensityTemperature(rho, T), gm1 * rho * cv * T, 1.e-14));
  CHECK(isClose(eos.BulkModulusFromDensityTemperature(rho, T),
                (1.0 + gm1) * gm1 * rho * cv * T, 1.e-14));

  const singularity::IdealGasRadiation with_radiation(gm1, cv, 1.0);
  CHECK(with_radiation.TemperatureFromDensityInternalEnergy(rho, 0.0) == 0.0);
  CHECK(with_radiation.MinInternalEnergyFromDensity(rho) == 0.0);
  CHECK(isClose(with_radiation.TemperatureFromDensityInternalEnergy(rho, cv * 1.e-30),
                1.e-30, 1.e-14));
}
