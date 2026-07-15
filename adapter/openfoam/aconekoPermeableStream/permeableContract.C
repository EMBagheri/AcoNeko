// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Eman Bagheri
#include "permeableContract.H"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace aconeko::permeable
{
namespace
{

static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559,
    "the permeable stream contract requires IEEE-754 binary64 doubles");
static_assert(sizeof(std::int32_t) == 4 && sizeof(std::int64_t) == 8,
    "the permeable stream contract requires fixed-width integer types");

std::size_t checkedSize(const std::uint64_t value, const char* label)
{
    if (value > static_cast<std::uint64_t>(
            std::numeric_limits<std::size_t>::max()))
    {
        throw std::invalid_argument(
            std::string(label) + " exceeds the addressable array size");
    }
    return static_cast<std::size_t>(value);
}

template<class Value>
std::vector<Value> copyValues(
    const Value* data,
    const std::uint64_t rawSize,
    const char* label)
{
    const auto size = checkedSize(rawSize, label);
    if (size == 0)
    {
        return {};
    }
    if (data == nullptr)
    {
        throw std::invalid_argument(
            std::string(label) + " pointer is null for "
            + std::to_string(size) + " values");
    }
    return std::vector<Value>(data, data + size);
}

DoubleView doubleView(const aconeko_permeable_double_view view)
{
    return {view.data, checkedSize(view.size, "double buffer size")};
}

Int32View int32View(const aconeko_permeable_int32_view view)
{
    return {view.data, checkedSize(view.size, "int32 buffer size")};
}

template<class Value>
const Value* slabData(
    const std::vector<Value>& values,
    const std::size_t offset,
    const std::size_t count)
{
    return count == 0 ? nullptr : values.data() + offset;
}

template<class Value>
void requireSize(
    const Value& view,
    const std::size_t expected,
    const std::string& label)
{
    if (view.size != expected)
    {
        throw std::invalid_argument(
            label + " has " + std::to_string(view.size)
            + " values, expected " + std::to_string(expected));
    }
    if (expected != 0 && view.data == nullptr)
    {
        throw std::invalid_argument(
            label + " pointer is null for " + std::to_string(expected)
            + " values");
    }
}

void validateFiniteField(
    const DoubleView view,
    const std::size_t expected,
    const char* name)
{
    const std::string label = std::string("dynamic field '") + name + "'";
    requireSize(view, expected, label);
    for (std::size_t index = 0; index < expected; ++index)
    {
        if (!std::isfinite(view.data[index]))
        {
            throw std::invalid_argument(
                label + " contains a non-finite value at local index "
                + std::to_string(index));
        }
    }
}

std::int64_t checkedBoxPointCount(
    const std::int32_t nx,
    const std::int32_t ny,
    const std::int32_t nz,
    const std::int32_t openFaces,
    const std::size_t boxIndex)
{
    if (nx <= 0 || ny <= 0 || nz <= 0)
    {
        throw std::invalid_argument(
            "box_resolutions for box " + std::to_string(boxIndex)
            + " must contain three positive int32 values");
    }
    if (openFaces < 0 || (openFaces & ~allBoxFaces) != 0)
    {
        throw std::invalid_argument(
            "box_open_faces for box " + std::to_string(boxIndex)
            + " may contain only bits 0 through 5");
    }
    if (openFaces == allBoxFaces)
    {
        throw std::invalid_argument(
            "box_open_faces for box " + std::to_string(boxIndex)
            + " must keep at least one face");
    }
    const auto x = static_cast<std::uint64_t>(nx);
    const auto y = static_cast<std::uint64_t>(ny);
    const auto z = static_cast<std::uint64_t>(nz);
    const auto xy = x * y;
    const auto xz = x * z;
    const auto yz = y * z;
    const auto maximum = static_cast<std::uint64_t>(
        std::numeric_limits<std::int64_t>::max());
    const std::array<std::uint64_t, 6> faceCounts{yz, yz, xz, xz, xy, xy};
    std::uint64_t pointCount = 0;
    for (std::size_t face = 0; face < faceCounts.size(); ++face)
    {
        if ((openFaces & (INT32_C(1) << face)) == 0)
        {
            if (faceCounts[face] > maximum - pointCount)
            {
                throw std::invalid_argument(
                    "box point count overflows int64 for box "
                    + std::to_string(boxIndex));
            }
            pointCount += faceCounts[face];
        }
    }
    return static_cast<std::int64_t>(pointCount);
}

std::size_t surfacePosition(
    const ContractMetadata& contract,
    const std::size_t globalIndex)
{
    const auto position = std::upper_bound(
        contract.surfaceOffsets.begin() + 1,
        contract.surfaceOffsets.end(),
        static_cast<std::int64_t>(globalIndex));
    return static_cast<std::size_t>(
        position - (contract.surfaceOffsets.begin() + 1));
}

} // namespace

aconeko_permeable_contract makeContractView(
    const SurfaceGeometry& geometry,
    const char* densityPolicy,
    const double pressureReference)
{
    aconeko_permeable_contract view{};
    view.surface_ids = {
        geometry.surfaceIds.data(),
        static_cast<std::uint64_t>(geometry.surfaceIds.size())};
    view.surface_types = {
        geometry.surfaceTypes.data(),
        static_cast<std::uint64_t>(geometry.surfaceTypes.size())};
    view.surface_offsets = {
        geometry.surfaceOffsets.data(),
        static_cast<std::uint64_t>(geometry.surfaceOffsets.size())};

    view.has_sphere = geometry.sphere ? 1 : 0;
    if (geometry.sphere)
    {
        view.sphere_surface_id = geometry.sphere->surfaceId;
        view.sphere_center = {
            geometry.sphere->center.data(), geometry.sphere->center.size()};
        view.sphere_radius = geometry.sphere->radius;
        view.sphere_n_points = geometry.sphere->nPoints;
    }

    view.box_count = static_cast<std::uint64_t>(geometry.boxes.size());
    view.box_surface_ids = {
        geometry.boxSurfaceIds.data(),
        static_cast<std::uint64_t>(geometry.boxSurfaceIds.size())};
    view.box_min_corners = {
        geometry.boxMinCorners.data(),
        static_cast<std::uint64_t>(geometry.boxMinCorners.size())};
    view.box_max_corners = {
        geometry.boxMaxCorners.data(),
        static_cast<std::uint64_t>(geometry.boxMaxCorners.size())};
    view.box_resolutions = {
        geometry.boxResolutions.data(),
        static_cast<std::uint64_t>(geometry.boxResolutions.size())};
    if (std::any_of(
            geometry.boxOpenFaces.begin(),
            geometry.boxOpenFaces.end(),
            [](const std::int32_t mask) { return mask != 0; }))
    {
        view.box_open_faces = {
            geometry.boxOpenFaces.data(),
            static_cast<std::uint64_t>(geometry.boxOpenFaces.size())};
    }
    view.density_policy = densityPolicy;
    view.pressure_reference = pressureReference;
    return view;
}

aconeko_permeable_static_slab makeStaticSlabView(
    const SurfaceGeometry& geometry,
    const std::size_t offset,
    const std::size_t count)
{
    const auto globalCount = geometry.x.size();
    if (offset > globalCount || count > globalCount - offset)
    {
        throw std::invalid_argument(
            "static slab offset/count lies outside the surface geometry");
    }
    const auto requireGlobalSize = [globalCount](const auto& values)
    {
        if (values.size() != globalCount)
        {
            throw std::invalid_argument(
                "surface geometry arrays have inconsistent sizes");
        }
    };
    requireGlobalSize(geometry.y);
    requireGlobalSize(geometry.z);
    requireGlobalSize(geometry.nx);
    requireGlobalSize(geometry.ny);
    requireGlobalSize(geometry.nz);
    requireGlobalSize(geometry.area);
    requireGlobalSize(geometry.pointSurfaceId);

    aconeko_permeable_static_slab slab{};
    slab.global_count = static_cast<std::uint64_t>(globalCount);
    slab.offset = static_cast<std::uint64_t>(offset);
    slab.count = static_cast<std::uint64_t>(count);
    slab.x = {slabData(geometry.x, offset, count), count};
    slab.y = {slabData(geometry.y, offset, count), count};
    slab.z = {slabData(geometry.z, offset, count), count};
    slab.nx = {slabData(geometry.nx, offset, count), count};
    slab.ny = {slabData(geometry.ny, offset, count), count};
    slab.nz = {slabData(geometry.nz, offset, count), count};
    slab.area = {slabData(geometry.area, offset, count), count};
    slab.surface_id = {
        slabData(geometry.pointSurfaceId, offset, count), count};
    return slab;
}

ContractMetadata materializeContract(
    const aconeko_permeable_contract& contract)
{
    if (contract.has_sphere != 0 && contract.has_sphere != 1)
    {
        throw std::invalid_argument("has_sphere must be zero or one");
    }
    if (contract.box_count > 3)
    {
        throw std::invalid_argument("box_count must be between zero and three");
    }
    if (contract.density_policy == nullptr)
    {
        throw std::invalid_argument("density_policy pointer is null");
    }

    ContractMetadata metadata;
    metadata.surfaceIds = copyValues(
        contract.surface_ids.data,
        contract.surface_ids.size,
        "surface_ids");
    metadata.surfaceTypes = copyValues(
        contract.surface_types.data,
        contract.surface_types.size,
        "surface_types");
    metadata.surfaceOffsets = copyValues(
        contract.surface_offsets.data,
        contract.surface_offsets.size,
        "surface_offsets");
    metadata.hasSphere = contract.has_sphere == 1;
    metadata.sphereSurfaceId = contract.sphere_surface_id;
    metadata.sphereRadius = contract.sphere_radius;
    metadata.sphereNPoints = contract.sphere_n_points;
    if (metadata.hasSphere)
    {
        metadata.sphereCenter = copyValues(
            contract.sphere_center.data,
            contract.sphere_center.size,
            "sphere_center");
    }
    else if (contract.sphere_center.size != 0)
    {
        throw std::invalid_argument(
            "sphere_center must be empty when has_sphere is zero");
    }

    const auto boxCount = checkedSize(contract.box_count, "box_count");
    metadata.boxSurfaceIds = copyValues(
        contract.box_surface_ids.data,
        contract.box_surface_ids.size,
        "box_surface_ids");
    metadata.boxMinCorners = copyValues(
        contract.box_min_corners.data,
        contract.box_min_corners.size,
        "box_min_corners");
    metadata.boxMaxCorners = copyValues(
        contract.box_max_corners.data,
        contract.box_max_corners.size,
        "box_max_corners");
    metadata.boxResolutions = copyValues(
        contract.box_resolutions.data,
        contract.box_resolutions.size,
        "box_resolutions");
    metadata.boxOpenFaces = copyValues(
        contract.box_open_faces.data,
        contract.box_open_faces.size,
        "box_open_faces");
    if (metadata.boxSurfaceIds.size() != boxCount)
    {
        throw std::invalid_argument(
            "box_surface_ids size does not match box_count");
    }
    metadata.densityPolicy = contract.density_policy;
    metadata.pressureReference = contract.pressure_reference;
    return metadata;
}

StaticSlab materializeStaticSlab(
    const aconeko_permeable_static_slab& slab)
{
    StaticSlab result;
    result.globalCount = checkedSize(slab.global_count, "static global_count");
    result.offset = checkedSize(slab.offset, "static offset");
    result.count = checkedSize(slab.count, "static count");
    result.x = doubleView(slab.x);
    result.y = doubleView(slab.y);
    result.z = doubleView(slab.z);
    result.nx = doubleView(slab.nx);
    result.ny = doubleView(slab.ny);
    result.nz = doubleView(slab.nz);
    result.area = doubleView(slab.area);
    result.surfaceId = int32View(slab.surface_id);
    return result;
}

DynamicSlab materializeDynamicSlab(
    const aconeko_permeable_dynamic_slab& slab)
{
    DynamicSlab result;
    result.localCount = checkedSize(slab.local_count, "dynamic local_count");
    result.p = doubleView(slab.p);
    result.pDot = doubleView(slab.p_dot);
    result.ux = doubleView(slab.u_x);
    result.uy = doubleView(slab.u_y);
    result.uz = doubleView(slab.u_z);
    result.uDotx = doubleView(slab.u_dot_x);
    result.uDoty = doubleView(slab.u_dot_y);
    result.uDotz = doubleView(slab.u_dot_z);
    result.rho = doubleView(slab.rho);
    result.rhoDot = doubleView(slab.rho_dot);
    result.time = slab.time;
    result.sampleDt = slab.sample_dt;
    result.tstep = slab.tstep;
    return result;
}

void validateContract(const ContractMetadata& contract)
{
    const auto surfaceCount = contract.surfaceIds.size();
    if (surfaceCount < 1 || surfaceCount > 4)
    {
        throw std::invalid_argument("surface_count must be between one and four");
    }
    if (contract.surfaceTypes.size() != surfaceCount)
    {
        throw std::invalid_argument(
            "surface_types size does not match surface_count");
    }
    if (contract.surfaceOffsets.size() != surfaceCount + 1)
    {
        throw std::invalid_argument(
            "surface_offsets size must equal surface_count + 1");
    }
    if (contract.surfaceOffsets.front() != 0)
    {
        throw std::invalid_argument("surface_offsets must begin at zero");
    }
    for (std::size_t index = 0; index < surfaceCount; ++index)
    {
        if (contract.surfaceIds[index] < 0)
        {
            throw std::invalid_argument(
                "surface_ids must contain nonnegative int32 values");
        }
        if (index != 0
            && contract.surfaceIds[index - 1] >= contract.surfaceIds[index])
        {
            throw std::invalid_argument(
                "surface_ids must be strictly increasing");
        }
        if (contract.surfaceTypes[index] != surfaceTypeSphere
            && contract.surfaceTypes[index] != surfaceTypeBox)
        {
            throw std::invalid_argument(
                "surface_types must contain only 1 (sphere) or 2 (box)");
        }
        if (contract.surfaceOffsets[index] < 0
            || contract.surfaceOffsets[index + 1]
                <= contract.surfaceOffsets[index])
        {
            throw std::invalid_argument(
                "surface_offsets must contain strictly increasing boundaries");
        }
    }

    const auto sphereCount = static_cast<std::size_t>(std::count(
        contract.surfaceTypes.begin(),
        contract.surfaceTypes.end(),
        surfaceTypeSphere));
    if (sphereCount > 1 || contract.hasSphere != (sphereCount == 1))
    {
        throw std::invalid_argument(
            "sphere metadata presence must match surface_types");
    }
    if (contract.hasSphere)
    {
        const auto spherePosition = static_cast<std::size_t>(std::find(
            contract.surfaceTypes.begin(),
            contract.surfaceTypes.end(),
            surfaceTypeSphere) - contract.surfaceTypes.begin());
        if (contract.sphereSurfaceId != contract.surfaceIds[spherePosition])
        {
            throw std::invalid_argument(
                "sphere_surface_id must match the sphere surface entry");
        }
        if (contract.sphereCenter.size() != 3
            || !std::all_of(
                contract.sphereCenter.begin(),
                contract.sphereCenter.end(),
                [](const double value) { return std::isfinite(value); }))
        {
            throw std::invalid_argument(
                "sphere_center must contain exactly three finite values");
        }
        if (!std::isfinite(contract.sphereRadius)
            || contract.sphereRadius <= 0.0)
        {
            throw std::invalid_argument(
                "sphere_radius must be finite and positive");
        }
        if (contract.sphereNPoints < 32)
        {
            throw std::invalid_argument("sphere_n_points must be at least 32");
        }
        const auto pointCount =
            contract.surfaceOffsets[spherePosition + 1]
            - contract.surfaceOffsets[spherePosition];
        if (pointCount != contract.sphereNPoints)
        {
            throw std::invalid_argument(
                "sphere_n_points does not match its surface_offsets range");
        }
    }

    const auto boxCount = static_cast<std::size_t>(std::count(
        contract.surfaceTypes.begin(),
        contract.surfaceTypes.end(),
        surfaceTypeBox));
    if (boxCount > 3 || contract.boxSurfaceIds.size() != boxCount
        || contract.boxMinCorners.size() != 3 * boxCount
        || contract.boxMaxCorners.size() != 3 * boxCount
        || contract.boxResolutions.size() != 3 * boxCount
        || (!contract.boxOpenFaces.empty()
            && contract.boxOpenFaces.size() != boxCount))
    {
        throw std::invalid_argument(
            "box metadata shapes must match the box entries in surface_types");
    }
    if (!contract.boxOpenFaces.empty()
        && std::none_of(
            contract.boxOpenFaces.begin(),
            contract.boxOpenFaces.end(),
            [](const std::int32_t mask) { return mask != 0; }))
    {
        throw std::invalid_argument(
            "box_open_faces must contain at least one nonzero face mask");
    }
    std::size_t boxIndex = 0;
    for (std::size_t surfaceIndex = 0;
         surfaceIndex < surfaceCount;
         ++surfaceIndex)
    {
        if (contract.surfaceTypes[surfaceIndex] != surfaceTypeBox)
        {
            continue;
        }
        if (contract.boxSurfaceIds[boxIndex]
            != contract.surfaceIds[surfaceIndex])
        {
            throw std::invalid_argument(
                "box_surface_ids must match box entries in surface_ids");
        }
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            const auto flatIndex = 3 * boxIndex + axis;
            const double minimum = contract.boxMinCorners[flatIndex];
            const double maximum = contract.boxMaxCorners[flatIndex];
            if (!std::isfinite(minimum) || !std::isfinite(maximum)
                || minimum >= maximum)
            {
                throw std::invalid_argument(
                    "box corners must be finite with min_corner below max_corner");
            }
        }
        const auto pointCount = checkedBoxPointCount(
            contract.boxResolutions[3 * boxIndex],
            contract.boxResolutions[3 * boxIndex + 1],
            contract.boxResolutions[3 * boxIndex + 2],
            contract.boxOpenFaces.empty()
                ? 0
                : contract.boxOpenFaces[boxIndex],
            boxIndex);
        const auto offsetCount =
            contract.surfaceOffsets[surfaceIndex + 1]
            - contract.surfaceOffsets[surfaceIndex];
        if (pointCount != offsetCount)
        {
            throw std::invalid_argument(
                "box_resolutions do not match the box surface_offsets range");
        }
        ++boxIndex;
    }

    if (contract.densityPolicy != incompressibleDensityPolicy
        && contract.densityPolicy != compressibleDensityPolicy)
    {
        throw std::invalid_argument(
            "density_policy must be 'incompressible_unit' or "
            "'compressible_actual'");
    }
    if (!std::isfinite(contract.pressureReference))
    {
        throw std::invalid_argument("pressure_reference must be finite");
    }
}

void validateStaticSlab(
    const ContractMetadata& contract,
    const StaticSlab& slab)
{
    validateContract(contract);
    const auto contractGlobalCount = static_cast<std::size_t>(
        contract.surfaceOffsets.back());
    if (slab.globalCount != contractGlobalCount)
    {
        throw std::invalid_argument(
            "static global_count does not match surface_offsets");
    }
    if (slab.offset > slab.globalCount
        || slab.count > slab.globalCount - slab.offset)
    {
        throw std::invalid_argument(
            "static slab offset/count lies outside global_count");
    }
    requireSize(slab.x, slab.count, "static field 'x'");
    requireSize(slab.y, slab.count, "static field 'y'");
    requireSize(slab.z, slab.count, "static field 'z'");
    requireSize(slab.nx, slab.count, "static field 'nx'");
    requireSize(slab.ny, slab.count, "static field 'ny'");
    requireSize(slab.nz, slab.count, "static field 'nz'");
    requireSize(slab.area, slab.count, "static field 'area'");
    requireSize(slab.surfaceId, slab.count, "static field 'surface_id'");

    for (std::size_t localIndex = 0; localIndex < slab.count; ++localIndex)
    {
        if (!std::isfinite(slab.x.data[localIndex])
            || !std::isfinite(slab.y.data[localIndex])
            || !std::isfinite(slab.z.data[localIndex])
            || !std::isfinite(slab.nx.data[localIndex])
            || !std::isfinite(slab.ny.data[localIndex])
            || !std::isfinite(slab.nz.data[localIndex])
            || !std::isfinite(slab.area.data[localIndex]))
        {
            throw std::invalid_argument(
                "static geometry contains a non-finite value at local index "
                + std::to_string(localIndex));
        }
        if (slab.area.data[localIndex] <= 0.0)
        {
            throw std::invalid_argument(
                "static area must be positive at local index "
                + std::to_string(localIndex));
        }
        const double normalMagnitude = std::sqrt(
            slab.nx.data[localIndex] * slab.nx.data[localIndex]
            + slab.ny.data[localIndex] * slab.ny.data[localIndex]
            + slab.nz.data[localIndex] * slab.nz.data[localIndex]);
        if (std::abs(normalMagnitude - 1.0) > 1.0e-12)
        {
            throw std::invalid_argument(
                "static normal must have unit magnitude at local index "
                + std::to_string(localIndex));
        }
        const auto globalIndex = slab.offset + localIndex;
        const auto expectedId =
            contract.surfaceIds[surfacePosition(contract, globalIndex)];
        if (slab.surfaceId.data[localIndex] != expectedId)
        {
            throw std::invalid_argument(
                "static surface_id does not match surface_offsets at global index "
                + std::to_string(globalIndex));
        }
    }
}

void validateDynamicSlab(
    const DynamicSlab& slab,
    const std::string* densityPolicy)
{
    validateFiniteField(slab.p, slab.localCount, "p");
    validateFiniteField(slab.pDot, slab.localCount, "p_dot");
    validateFiniteField(slab.ux, slab.localCount, "u_x");
    validateFiniteField(slab.uy, slab.localCount, "u_y");
    validateFiniteField(slab.uz, slab.localCount, "u_z");
    validateFiniteField(slab.uDotx, slab.localCount, "u_dot_x");
    validateFiniteField(slab.uDoty, slab.localCount, "u_dot_y");
    validateFiniteField(slab.uDotz, slab.localCount, "u_dot_z");
    validateFiniteField(slab.rho, slab.localCount, "rho");
    validateFiniteField(slab.rhoDot, slab.localCount, "rho_dot");

    for (std::size_t index = 0; index < slab.localCount; ++index)
    {
        if (slab.rho.data[index] <= 0.0)
        {
            throw std::invalid_argument(
                "dynamic field 'rho' must be positive at local index "
                + std::to_string(index));
        }
        if (densityPolicy != nullptr
            && *densityPolicy == incompressibleDensityPolicy
            && (slab.rho.data[index] != 1.0
                || slab.rhoDot.data[index] != 0.0))
        {
            throw std::invalid_argument(
                "incompressible_unit requires rho=1 and rho_dot=0 at local index "
                + std::to_string(index));
        }
    }
    if (!std::isfinite(slab.time))
    {
        throw std::invalid_argument("dynamic time must be finite");
    }
    if (!std::isfinite(slab.sampleDt) || slab.sampleDt <= 0.0)
    {
        throw std::invalid_argument(
            "dynamic sample_dt must be finite and positive");
    }
    constexpr std::int64_t maximumExactFloat64Integer =
        static_cast<std::int64_t>(1) << 53;
    if (slab.tstep < 0 || slab.tstep > maximumExactFloat64Integer)
    {
        throw std::invalid_argument(
            "dynamic tstep must be nonnegative and exactly representable as float64");
    }
}

void copyErrorMessage(
    char* destination,
    const std::size_t capacity,
    const std::string_view message) noexcept
{
    if (destination == nullptr || capacity == 0)
    {
        return;
    }
    const auto count = std::min(capacity - 1, message.size());
    std::memcpy(destination, message.data(), count);
    destination[count] = '\0';
}

} // namespace aconeko::permeable

extern "C" const char* aconeko_permeable_status_string(
    const aconeko_permeable_status status) noexcept
{
    switch (status)
    {
        case ACONEKO_PERMEABLE_OK:
            return "ok";
        case ACONEKO_PERMEABLE_INVALID_ARGUMENT:
            return "invalid_argument";
        case ACONEKO_PERMEABLE_INVALID_STATE:
            return "invalid_state";
        case ACONEKO_PERMEABLE_MPI_ERROR:
            return "mpi_error";
        case ACONEKO_PERMEABLE_ADIOS2_ERROR:
            return "adios2_error";
        case ACONEKO_PERMEABLE_INTERNAL_ERROR:
            return "internal_error";
    }
    return "unknown_status";
}

extern "C" aconeko_permeable_status
aconeko_permeable_validate_dynamic_slab(
    const aconeko_permeable_dynamic_slab* slab,
    char* errorMessage,
    const size_t errorMessageCapacity) noexcept
{
    using aconeko::permeable::copyErrorMessage;
    copyErrorMessage(errorMessage, errorMessageCapacity, "");
    if (slab == nullptr)
    {
        copyErrorMessage(
            errorMessage, errorMessageCapacity,
            "dynamic slab pointer is null");
        return ACONEKO_PERMEABLE_INVALID_ARGUMENT;
    }
    try
    {
        const auto materialized =
            aconeko::permeable::materializeDynamicSlab(*slab);
        aconeko::permeable::validateDynamicSlab(materialized);
        return ACONEKO_PERMEABLE_OK;
    }
    catch (const std::invalid_argument& error)
    {
        copyErrorMessage(errorMessage, errorMessageCapacity, error.what());
        return ACONEKO_PERMEABLE_INVALID_ARGUMENT;
    }
    catch (const std::exception& error)
    {
        copyErrorMessage(errorMessage, errorMessageCapacity, error.what());
        return ACONEKO_PERMEABLE_INTERNAL_ERROR;
    }
    catch (...)
    {
        copyErrorMessage(
            errorMessage, errorMessageCapacity,
            "unknown exception while validating dynamic slab");
        return ACONEKO_PERMEABLE_INTERNAL_ERROR;
    }
}
