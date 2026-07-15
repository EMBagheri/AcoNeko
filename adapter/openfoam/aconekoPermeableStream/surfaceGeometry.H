// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Eman Bagheri
#ifndef ACONEKO_PERMEABLE_SURFACE_GEOMETRY_H
#define ACONEKO_PERMEABLE_SURFACE_GEOMETRY_H

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace aconeko::permeable
{

inline constexpr std::int32_t surfaceTypeSphere = 1;
inline constexpr std::int32_t surfaceTypeBox = 2;
inline constexpr const char* cellCenteredMidpoint =
    "cell_centered_midpoint";
inline constexpr std::int32_t boxFaceXMin = INT32_C(1) << 0;
inline constexpr std::int32_t boxFaceXMax = INT32_C(1) << 1;
inline constexpr std::int32_t boxFaceYMin = INT32_C(1) << 2;
inline constexpr std::int32_t boxFaceYMax = INT32_C(1) << 3;
inline constexpr std::int32_t boxFaceZMin = INT32_C(1) << 4;
inline constexpr std::int32_t boxFaceZMax = INT32_C(1) << 5;
inline constexpr std::int32_t allBoxFaces =
    boxFaceXMin | boxFaceXMax | boxFaceYMin | boxFaceYMax
    | boxFaceZMin | boxFaceZMax;

struct SphereSpec
{
    std::int32_t surfaceId{-1};
    std::array<double, 3> center{};
    double radius{0.0};
    std::int32_t nPoints{0};
};

struct BoxSpec
{
    std::int32_t surfaceId{-1};
    std::array<double, 3> minCorner{};
    std::array<double, 3> maxCorner{};
    std::array<std::int32_t, 3> nCells{};
    std::string quadrature{cellCenteredMidpoint};
    // Mask of the faces left out, bit 0 for x_min to bit 5 for z_max.
    std::int32_t openFaces{0};
};

struct SurfaceSetSpec
{
    std::optional<SphereSpec> sphere;
    std::vector<BoxSpec> boxes;
};

// Points, normals and areas of the surfaces in surface order. The other
// arrays are stream metadata.
struct SurfaceGeometry
{
    std::vector<double> x;
    std::vector<double> y;
    std::vector<double> z;
    std::vector<double> nx;
    std::vector<double> ny;
    std::vector<double> nz;
    std::vector<double> area;
    std::vector<std::int32_t> pointSurfaceId;

    std::vector<std::int32_t> surfaceIds;
    std::vector<std::int32_t> surfaceTypes;
    std::vector<std::int64_t> surfaceOffsets;

    std::optional<SphereSpec> sphere;
    std::vector<std::int32_t> sphereBandCounts;
    std::optional<double> sphereMeanSpacing;

    // Boxes and their flattened arrays in ascending surface id order.
    std::vector<BoxSpec> boxes;
    std::vector<std::int32_t> boxSurfaceIds;
    std::vector<double> boxMinCorners;
    std::vector<double> boxMaxCorners;
    std::vector<std::int32_t> boxResolutions;
    std::vector<std::int32_t> boxOpenFaces;
};

// Checks the sphere and box entries, throws std::invalid_argument on an
// invalid entry.
void validateSurfaceSpec(const SurfaceSetSpec& specification);

// Builds the points of the sphere and the boxes in ascending surface id order.
SurfaceGeometry buildSurfaceGeometry(const SurfaceSetSpec& specification);

} // namespace aconeko::permeable

#endif
