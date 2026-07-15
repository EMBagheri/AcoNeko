// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Eman Bagheri
#ifndef ACONEKO_PERMEABLE_CONTRACT_H
#define ACONEKO_PERMEABLE_CONTRACT_H

#include "aconekoPermeableStream.h"
#include "surfaceGeometry.H"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace aconeko::permeable
{

inline constexpr const char* contractName = "aconeko.permeable_fwh";
inline constexpr const char* contractVersion = "1.0";
inline constexpr const char* openFacesContractVersion = "1.1";
inline constexpr const char* contractRealType = "float64";
inline constexpr const char* contractIndexOrder =
    "surface_id_ascending/surface_specific_v1";
inline constexpr const char* incompressibleDensityPolicy =
    "incompressible_unit";
inline constexpr const char* compressibleDensityPolicy =
    "compressible_actual";

struct ContractMetadata
{
    std::vector<std::int32_t> surfaceIds;
    std::vector<std::int32_t> surfaceTypes;
    std::vector<std::int64_t> surfaceOffsets;

    bool hasSphere{false};
    std::int32_t sphereSurfaceId{-1};
    std::vector<double> sphereCenter;
    double sphereRadius{0.0};
    std::int32_t sphereNPoints{0};

    std::vector<std::int32_t> boxSurfaceIds;
    std::vector<double> boxMinCorners;
    std::vector<double> boxMaxCorners;
    std::vector<std::int32_t> boxResolutions;
    // Empty for closed boxes, the stream then has no box_open_faces attribute
    std::vector<std::int32_t> boxOpenFaces;

    std::string densityPolicy;
    double pressureReference{0.0};
};

struct DoubleView
{
    const double* data{nullptr};
    std::size_t size{0};
};

struct Int32View
{
    const std::int32_t* data{nullptr};
    std::size_t size{0};
};

struct StaticSlab
{
    std::size_t globalCount{0};
    std::size_t offset{0};
    std::size_t count{0};
    DoubleView x;
    DoubleView y;
    DoubleView z;
    DoubleView nx;
    DoubleView ny;
    DoubleView nz;
    DoubleView area;
    Int32View surfaceId;
};

struct DynamicSlab
{
    std::size_t localCount{0};
    DoubleView p;
    DoubleView pDot;
    DoubleView ux;
    DoubleView uy;
    DoubleView uz;
    DoubleView uDotx;
    DoubleView uDoty;
    DoubleView uDotz;
    DoubleView rho;
    DoubleView rhoDot;
    double time{0.0};
    double sampleDt{0.0};
    std::int64_t tstep{0};
};

/* C views of the arrays of a surface geometry */
aconeko_permeable_contract makeContractView(
    const SurfaceGeometry& geometry,
    const char* densityPolicy,
    double pressureReference);

aconeko_permeable_static_slab makeStaticSlabView(
    const SurfaceGeometry& geometry,
    std::size_t offset,
    std::size_t count);

ContractMetadata materializeContract(
    const aconeko_permeable_contract& contract);
StaticSlab materializeStaticSlab(
    const aconeko_permeable_static_slab& slab);
DynamicSlab materializeDynamicSlab(
    const aconeko_permeable_dynamic_slab& slab);

void validateContract(const ContractMetadata& contract);
void validateStaticSlab(
    const ContractMetadata& contract,
    const StaticSlab& slab);
void validateDynamicSlab(
    const DynamicSlab& slab,
    const std::string* densityPolicy = nullptr);

void copyErrorMessage(
    char* destination,
    std::size_t capacity,
    std::string_view message) noexcept;

} // namespace aconeko::permeable

#endif
