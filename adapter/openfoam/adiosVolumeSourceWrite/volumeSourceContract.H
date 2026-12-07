// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Eman Bagheri
#ifndef ACONEKO_OPENFOAM_VOLUME_SOURCE_CONTRACT_H
#define ACONEKO_OPENFOAM_VOLUME_SOURCE_CONTRACT_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace aconeko::volume
{

inline constexpr const char* contractName = "aconeko.volume_source";
inline constexpr std::int64_t contractMajor = 1;
inline constexpr std::int64_t contractMinor = 1;
inline constexpr const char* elementType = "one_point";
inline constexpr const char* producerKind = "openfoam";
inline constexpr const char* sourceKind = "lighthill_pressure_rhs";
inline constexpr const char* equationForm =
    "c0^-2*d2(p^a)/dt2-laplacian(p^a)=div(div(T_windowed))";
inline constexpr const char* unknownKind = "acoustic_pressure";
inline constexpr const char* sourceUnits = "Pa/m²";
inline constexpr const char* derivativeLocus =
    "producer_native_discretization";
inline constexpr const char* windowApplication =
    "window_T_before_both_lighthill_divergences";
inline constexpr const char* layoutOrder = "element_gid,k,j,i";
inline constexpr const char* regionPolicy =
    "complete-element-fully-inside";
inline constexpr std::int32_t regionBox = 1;
inline constexpr std::int32_t regionSphere = 2;

struct Region
{
    std::int32_t type{0};
    std::int32_t id{-1};
    std::array<double, 3> boxMin{};
    std::array<double, 3> boxMax{};
    std::array<double, 3> sphereCenter{};
    double sphereRadius{0.0};
    std::array<double, 3> windowCore{};
    std::array<double, 3> windowWidth{};

    bool contains(const std::array<double, 3>& point) const;
    double windowValue(const std::array<double, 3>& point) const;
};

struct CanonicalStaticData
{
    std::vector<std::int64_t> elementGid;
    std::vector<std::int64_t> pointGid;
    std::vector<double> x;
    std::vector<double> y;
    std::vector<double> z;
    std::vector<double> volume;
    std::vector<double> window;

    std::vector<std::int32_t> regionType;
    std::vector<std::int32_t> regionId;
    std::vector<double> boxMin;
    std::vector<double> boxMax;
    std::vector<double> sphereCenter;
    std::vector<double> sphereRadius;
    std::vector<double> windowCore;
    std::vector<double> windowWidth;
    std::vector<std::int64_t> regionElementOffsets;
    std::vector<std::int64_t> regionElementGid;
    std::array<std::int32_t, 3> derivativeStencilLayers{{0, 0, 0}};
};

double canonicalNan();
double combinedWindowValue
(
    const std::vector<Region>& regions,
    const std::array<double, 3>& point
);

std::string meshFingerprint(const CanonicalStaticData& data);
std::string windowFingerprint
(
    const CanonicalStaticData& data,
    const std::vector<Region>& regions
);

std::uint64_t crc64Ecma182(const void* data, std::size_t size);

std::uint64_t lighthillElementCrc64
(
    double source,
    const std::array<double, 3>& h,
    double integralSource,
    const std::array<double, 3>& integralH,
    const std::array<double, 3>* sourceGradient,
    const std::array<std::array<double, 3>, 3>* hGradients
);

} // namespace aconeko::volume

#endif
