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

#ifndef _SINGULARITY_EOS_EOS_EOS_IDEAL_GAS_RADIATION_HPP_
#define _SINGULARITY_EOS_EOS_EOS_IDEAL_GAS_RADIATION_HPP_

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include <ports-of-call/portability.hpp>
#include <singularity-eos/eos/eos_base.hpp>
#include <singularity-utils/robust_utils.hpp>
#include <singularity-utils/root-finding-1d/root_finding.hpp>

namespace singularity {

// An ideal gas and blackbody radiation at a common temperature.
// Energies and heat capacities are per unit gas mass.
class IdealGasRadiation : public eos_base::EosBase<IdealGasRadiation> {
  using MeanAtomicProperties = eos_base::MeanAtomicProperties;

 public:
  IdealGasRadiation() = default;
  PORTABLE_INLINE_FUNCTION
  IdealGasRadiation(Real gm1, Real Cv, Real a_radiation,
                    const MeanAtomicProperties &AZbar = MeanAtomicProperties())
      : gm1_(gm1), Cv_(Cv), a_radiation_(a_radiation), AZbar_(AZbar) {
    CheckParams();
  }

  PORTABLE_INLINE_FUNCTION void CheckParams() const {
    PORTABLE_ALWAYS_REQUIRE(gm1_ > 0.0 && std::isfinite(gm1_), "Gamma must exceed one");
    PORTABLE_ALWAYS_REQUIRE(Cv_ > 0.0 && std::isfinite(Cv_), "Cv must be positive");
    PORTABLE_ALWAYS_REQUIRE(a_radiation_ >= 0.0 && std::isfinite(a_radiation_),
                            "The radiation constant must be nonnegative");
    AZbar_.CheckParams();
  }

  IdealGasRadiation GetOnDevice() { return *this; }
  void Finalize() {}
  static std::string EosType() { return "IdealGasRadiation"; }
  static std::string EosPyType() { return EosType(); }

  static constexpr unsigned long PreferredInput() {
    return thermalqs::density | thermalqs::temperature;
  }

  PORTABLE_INLINE_FUNCTION void PrintParams() const {
    printf("Ideal gas with radiation parameters:\nGamma = %g\nCv = %g\na_radiation = %g\n",
           gm1_ + 1.0, Cv_, a_radiation_);
    AZbar_.PrintParams();
  }

  template <typename Indexer_t = Real *>
  PORTABLE_INLINE_FUNCTION Real InternalEnergyFromDensityTemperature(
      const Real rho, const Real T, Indexer_t &&lambda = nullptr) const {
    return Cv_ * T + RadiationEnergyDensity(T) / rho;
  }

  template <typename Indexer_t = Real *>
  PORTABLE_INLINE_FUNCTION Real TemperatureFromDensityInternalEnergy(
      const Real rho, const Real sie, Indexer_t &&lambda = nullptr) const {
    // Use IdealGas's cold floor for nonpositive energies.
    if (sie <= 0.0) return 0.0;
    const Real gas_limit = sie / Cv_;
    if (a_radiation_ == 0.0) return gas_limit;

    // Normalize by the target energy and the tighter of the gas-only and
    // radiation-only temperature bounds. The scaled temperature lies in [0, 1].
    const Real radiation_limit =
        std::sqrt(std::sqrt(sie)) * std::sqrt(std::sqrt(rho)) /
        std::sqrt(std::sqrt(a_radiation_));
    const Real temperature_scale = std::min(gas_limit, radiation_limit);
    const Real gas_fraction = temperature_scale / gas_limit;
    const Real radiation_ratio = temperature_scale / radiation_limit;
    const Real radiation_fraction = FourthPower(radiation_ratio);
    auto energy = [&](const Real scaled_temperature) {
      return gas_fraction * scaled_temperature +
             radiation_fraction * FourthPower(scaled_temperature);
    };
    Real scaled_temperature;
    const auto status = RootFinding1D::findRoot(energy, 1.0, 0.75, 0.0, 1.0,
                                                robust::EPS(), robust::EPS(),
                                                scaled_temperature);
    PORTABLE_ALWAYS_REQUIRE(status == RootFinding1D::Status::SUCCESS,
                            "IdealGasRadiation temperature inversion failed");
    return temperature_scale * scaled_temperature;
  }

  template <typename Indexer_t = Real *>
  PORTABLE_INLINE_FUNCTION Real PressureFromDensityTemperature(
      const Real rho, const Real T, Indexer_t &&lambda = nullptr) const {
    return rho * GasConstant() * T + RadiationEnergyDensity(T) / 3.0;
  }

  template <typename Indexer_t = Real *>
  PORTABLE_INLINE_FUNCTION Real PressureFromDensityInternalEnergy(
      const Real rho, const Real sie, Indexer_t &&lambda = nullptr) const {
    return PressureFromDensityTemperature(
        rho, TemperatureFromDensityInternalEnergy(rho, sie, lambda), lambda);
  }

  template <typename Indexer_t = Real *>
  PORTABLE_INLINE_FUNCTION Real SpecificHeatFromDensityTemperature(
      const Real rho, const Real T, Indexer_t &&lambda = nullptr) const {
    return Cv_ + RadiationSpecificHeat(rho, T);
  }

  template <typename Indexer_t = Real *>
  PORTABLE_INLINE_FUNCTION Real SpecificHeatFromDensityInternalEnergy(
      const Real rho, const Real sie, Indexer_t &&lambda = nullptr) const {
    return SpecificHeatFromDensityTemperature(
        rho, TemperatureFromDensityInternalEnergy(rho, sie, lambda), lambda);
  }

  template <typename Indexer_t = Real *>
  PORTABLE_INLINE_FUNCTION Real BulkModulusFromDensityTemperature(
      const Real rho, const Real T, Indexer_t &&lambda = nullptr) const {
    const Real radiation_cv = RadiationSpecificHeat(rho, T);
    const Real pressure_derivative = GasConstant() + radiation_cv / 3.0;
    const Real gruneisen = pressure_derivative / (Cv_ + radiation_cv);
    return rho * T * (GasConstant() + pressure_derivative * gruneisen);
  }

  template <typename Indexer_t = Real *>
  PORTABLE_INLINE_FUNCTION Real BulkModulusFromDensityInternalEnergy(
      const Real rho, const Real sie, Indexer_t &&lambda = nullptr) const {
    return BulkModulusFromDensityTemperature(
        rho, TemperatureFromDensityInternalEnergy(rho, sie, lambda), lambda);
  }

  template <typename Indexer_t = Real *>
  PORTABLE_INLINE_FUNCTION Real GruneisenParamFromDensityTemperature(
      const Real rho, const Real T, Indexer_t &&lambda = nullptr) const {
    const Real radiation_cv = RadiationSpecificHeat(rho, T);
    return (GasConstant() + radiation_cv / 3.0) / (Cv_ + radiation_cv);
  }

  template <typename Indexer_t = Real *>
  PORTABLE_INLINE_FUNCTION Real GruneisenParamFromDensityInternalEnergy(
      const Real rho, const Real sie, Indexer_t &&lambda = nullptr) const {
    return GruneisenParamFromDensityTemperature(
        rho, TemperatureFromDensityInternalEnergy(rho, sie, lambda), lambda);
  }

  template <typename Indexer_t = Real *>
  PORTABLE_INLINE_FUNCTION Real EntropyFromDensityTemperature(
      const Real rho, const Real T, Indexer_t &&lambda = nullptr) const {
    const Real reference_density = ATMOSPHERIC_PRESSURE / (GasConstant() * ROOM_TEMPERATURE);
    return Cv_ * std::log(robust::ratio(T, ROOM_TEMPERATURE)) +
           GasConstant() * std::log(robust::ratio(reference_density, rho)) +
           RadiationSpecificHeat(rho, T) / 3.0;
  }

  template <typename Indexer_t = Real *>
  PORTABLE_INLINE_FUNCTION Real EntropyFromDensityInternalEnergy(
      const Real rho, const Real sie, Indexer_t &&lambda = nullptr) const {
    return EntropyFromDensityTemperature(
        rho, TemperatureFromDensityInternalEnergy(rho, sie, lambda), lambda);
  }

  template <typename Indexer_t>
  PORTABLE_INLINE_FUNCTION void DensityEnergyFromPressureTemperature(
      const Real P, const Real T, Indexer_t &&lambda, Real &rho, Real &sie) const {
    const Real gas_pressure = P - RadiationEnergyDensity(T) / 3.0;
    PORTABLE_ALWAYS_REQUIRE(T > 0.0 && gas_pressure > 0.0,
                            "IdealGasRadiation requires T > 0 and P > a_radiation T^4 / 3");
    rho = gas_pressure / (GasConstant() * T);
    sie = InternalEnergyFromDensityTemperature(rho, T, lambda);
  }

  template <typename Indexer_t>
  PORTABLE_INLINE_FUNCTION void PTDerivativesFromPreferred(
      const Real rho, const Real sie, const Real P, const Real T, Indexer_t &&lambda,
      Real &dedP_T, Real &drdP_T, Real &dedT_P, Real &drdT_P) const {
    const Real radiation_cv = RadiationSpecificHeat(rho, T);
    const Real dedrho_T = -RadiationEnergyDensity(T) / (rho * rho);
    drdP_T = 1.0 / (GasConstant() * T);
    drdT_P = -rho * (GasConstant() + radiation_cv / 3.0) * drdP_T;
    dedP_T = dedrho_T * drdP_T;
    dedT_P = Cv_ + radiation_cv + dedrho_T * drdT_P;
  }

  template <typename Indexer_t = Real *>
  PORTABLE_INLINE_FUNCTION void FillEos(Real &rho, Real &T, Real &sie, Real &P, Real &cv,
                                        Real &bmod, const unsigned long output,
                                        Indexer_t &&lambda = nullptr) const {
    using namespace thermalqs;
    if (output & density) {
      PORTABLE_ALWAYS_REQUIRE(!(output & (pressure | temperature)),
                              "IdealGasRadiation requires P and T to recover density");
      Real recovered_energy;
      DensityEnergyFromPressureTemperature(P, T, lambda, rho, recovered_energy);
      if (output & specific_internal_energy) sie = recovered_energy;
    } else if (output & temperature) {
      if (output & specific_internal_energy) {
        PORTABLE_ALWAYS_REQUIRE(!(output & pressure),
                                "IdealGasRadiation requires energy or pressure to recover T");
        sie = this->InternalEnergyFromDensityPressure(rho, P, lambda);
      }
      T = TemperatureFromDensityInternalEnergy(rho, sie, lambda);
    } else if (output & specific_internal_energy) {
      sie = InternalEnergyFromDensityTemperature(rho, T, lambda);
    }
    if (output & pressure) P = PressureFromDensityTemperature(rho, T, lambda);
    if (output & specific_heat) cv = SpecificHeatFromDensityTemperature(rho, T, lambda);
    if (output & bulk_modulus) bmod = BulkModulusFromDensityTemperature(rho, T, lambda);
  }

  template <typename Indexer_t = Real *>
  PORTABLE_INLINE_FUNCTION void ValuesAtReferenceState(
      Real &rho, Real &T, Real &sie, Real &P, Real &cv, Real &bmod, Real &dpde, Real &dvdt,
      Indexer_t &&lambda = nullptr) const {
    T = ROOM_TEMPERATURE;
    rho = ATMOSPHERIC_PRESSURE / (GasConstant() * T);
    FillEos(rho, T, sie, P, cv, bmod,
            thermalqs::specific_internal_energy | thermalqs::pressure |
                thermalqs::specific_heat | thermalqs::bulk_modulus,
            lambda);
    dpde = rho * GruneisenParamFromDensityTemperature(rho, T, lambda);
    dvdt = (GasConstant() + RadiationSpecificHeat(rho, T) / 3.0) /
           (rho * GasConstant() * T);
  }

  using eos_base::EosBase<IdealGasRadiation>::DensityEnergyFromPressureTemperature;
  SG_ADD_BASE_CLASS_USINGS(IdealGasRadiation)
  SG_ADD_DEFAULT_MEAN_ATOMIC_FUNCTIONS(AZbar_)

 private:
  PORTABLE_INLINE_FUNCTION Real GasConstant() const { return gm1_ * Cv_; }

  PORTABLE_INLINE_FUNCTION static Real FourthPower(const Real x) {
    const Real x_squared = x * x;
    return x_squared * x_squared;
  }

  PORTABLE_INLINE_FUNCTION Real RadiationEnergyDensity(const Real T) const {
    return ((a_radiation_ * T) * T) * T * T;
  }

  PORTABLE_INLINE_FUNCTION Real RadiationSpecificHeat(const Real rho, const Real T) const {
    return 4.0 * (((a_radiation_ * T) * T) * T) / rho;
  }

  Real gm1_ = 2.0 / 3.0;
  Real Cv_ = 1.0;
  Real a_radiation_ = 0.0;
  MeanAtomicProperties AZbar_;
};

} // namespace singularity

#endif // _SINGULARITY_EOS_EOS_EOS_IDEAL_GAS_RADIATION_HPP_
