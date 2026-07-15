// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Eman Bagheri
#include "surfaceGeometry.H"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace aconeko::permeable
{
namespace
{

static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559,
    "the permeable surface contract requires IEEE-754 binary64 doubles");
static_assert(sizeof(std::int32_t) == 4 && sizeof(std::int64_t) == 8,
    "the permeable surface contract requires 32/64-bit fixed-width integers");

bool finiteVector(const std::array<double, 3>& value)
{
    return std::all_of(value.begin(), value.end(), [](const double component)
    {
        return std::isfinite(component);
    });
}

std::string boxLabel(const std::size_t index)
{
    return "boxes[" + std::to_string(index) + "]";
}

std::int64_t checkedBoxPointCount(const BoxSpec& box, const std::size_t index)
{
    if (box.openFaces < 0 || (box.openFaces & ~allBoxFaces) != 0)
    {
        throw std::invalid_argument(
            boxLabel(index)
            + ".open_faces mask may contain only bits 0 through 5");
    }
    if (box.openFaces == allBoxFaces)
    {
        throw std::invalid_argument(
            boxLabel(index) + ".open_faces must keep at least one face");
    }
    const auto nx = static_cast<std::int64_t>(box.nCells[0]);
    const auto ny = static_cast<std::int64_t>(box.nCells[1]);
    const auto nz = static_cast<std::int64_t>(box.nCells[2]);
    const auto limit = std::numeric_limits<std::int64_t>::max();

    const auto xy = nx * ny;
    const auto xz = nx * nz;
    const auto yz = ny * nz;
    const std::array<std::int64_t, 6> faceCounts{yz, yz, xz, xz, xy, xy};
    std::int64_t pointCount = 0;
    for (std::size_t face = 0; face < faceCounts.size(); ++face)
    {
        if ((box.openFaces & (INT32_C(1) << face)) == 0)
        {
            if (faceCounts[face] > limit - pointCount)
            {
                throw std::invalid_argument(
                    boxLabel(index)
                    + " point count exceeds the addressable array size");
            }
            pointCount += faceCounts[face];
        }
    }
    return pointCount;
}

void checkSurfaceId(const std::int32_t surfaceId, const std::string& label)
{
    if (surfaceId < 0)
    {
        throw std::invalid_argument(
            label + ".surface_id must be a nonnegative int32");
    }
}

struct OrderedSurface
{
    std::int32_t surfaceId;
    std::int32_t surfaceType;
    const SphereSpec* sphere;
    const BoxSpec* box;
    std::size_t boxInputIndex;
    std::int64_t pointCount;
};

std::vector<OrderedSurface> orderedSurfaces(const SurfaceSetSpec& specification)
{
    std::vector<OrderedSurface> ordered;
    ordered.reserve((specification.sphere ? 1U : 0U) + specification.boxes.size());
    if (specification.sphere)
    {
        ordered.push_back(
            {specification.sphere->surfaceId, surfaceTypeSphere,
             &*specification.sphere, nullptr, 0,
             static_cast<std::int64_t>(specification.sphere->nPoints)});
    }
    for (std::size_t index = 0; index < specification.boxes.size(); ++index)
    {
        const auto& box = specification.boxes[index];
        ordered.push_back(
            {box.surfaceId, surfaceTypeBox, nullptr, &box, index,
             checkedBoxPointCount(box, index)});
    }
    std::stable_sort(
        ordered.begin(), ordered.end(),
        [](const OrderedSurface& left, const OrderedSurface& right)
        {
            return left.surfaceId < right.surfaceId;
        });
    return ordered;
}

void reserveGeometry(SurfaceGeometry& geometry, const std::size_t pointCount)
{
    geometry.x.reserve(pointCount);
    geometry.y.reserve(pointCount);
    geometry.z.reserve(pointCount);
    geometry.nx.reserve(pointCount);
    geometry.ny.reserve(pointCount);
    geometry.nz.reserve(pointCount);
    geometry.area.reserve(pointCount);
    geometry.pointSurfaceId.reserve(pointCount);
}

void appendPoint(
    SurfaceGeometry& geometry,
    const std::array<double, 3>& point,
    const std::array<double, 3>& normal,
    const double area,
    const std::int32_t surfaceId)
{
    geometry.x.push_back(point[0]);
    geometry.y.push_back(point[1]);
    geometry.z.push_back(point[2]);
    geometry.nx.push_back(normal[0]);
    geometry.ny.push_back(normal[1]);
    geometry.nz.push_back(normal[2]);
    geometry.area.push_back(area);
    geometry.pointSurfaceId.push_back(surfaceId);
}

double compensatedSum(
    const std::vector<double>& values,
    const std::size_t first,
    const std::size_t last)
{
    double total = 0.0;
    double correction = 0.0;
    for (std::size_t index = first; index < last; ++index)
    {
        const double correctedValue = values[index] - correction;
        const double nextTotal = total + correctedValue;
        correction = (nextTotal - total) - correctedValue;
        total = nextTotal;
    }
    return total;
}

void checkArea(
    const SurfaceGeometry& geometry,
    const std::size_t first,
    const double expected,
    const char* label)
{
    const double actual = compensatedSum(geometry.area, first, geometry.area.size());
    if (std::abs(actual - expected) / std::abs(expected) > 1.0e-12)
    {
        throw std::runtime_error(
            std::string(label) + " quadrature weights do not sum to the analytic area");
    }
}

void appendSphere(
    const SphereSpec& sphere,
    SurfaceGeometry& geometry)
{
    const std::size_t first = geometry.x.size();
    const double pi = std::acos(-1.0);
    const double radiusSquared = sphere.radius * sphere.radius;
    const double targetDtheta =
        std::sqrt(4.0 * pi / static_cast<double>(sphere.nPoints));
    const std::int32_t nBands = std::max<std::int32_t>(
        1,
        static_cast<std::int32_t>(
            std::floor(pi / targetDtheta + 0.5)));
    const double dtheta = pi / static_cast<double>(nBands);
    const double bandScale = 2.0 * pi * radiusSquared;
    const double sphereArea = 4.0 * pi * radiusSquared;

    std::vector<double> bandArea(static_cast<std::size_t>(nBands));
    std::vector<double> fractional(static_cast<std::size_t>(nBands));
    std::vector<std::int32_t> bandCounts(static_cast<std::size_t>(nBands));
    std::vector<std::int32_t> order(static_cast<std::size_t>(nBands));
    std::int64_t allocated = 0;
    for (std::int32_t band = 0; band < nBands; ++band)
    {
        const double theta0 = static_cast<double>(band) * dtheta;
        const double theta1 = static_cast<double>(band + 1) * dtheta;
        bandArea[static_cast<std::size_t>(band)] =
            bandScale * (std::cos(theta0) - std::cos(theta1));
        const double idealCount =
            static_cast<double>(sphere.nPoints)
            * bandArea[static_cast<std::size_t>(band)] / sphereArea;
        const auto count = static_cast<std::int32_t>(std::floor(idealCount));
        bandCounts[static_cast<std::size_t>(band)] = count;
        fractional[static_cast<std::size_t>(band)] =
            idealCount - static_cast<double>(count);
        order[static_cast<std::size_t>(band)] = band;
        allocated += count;
    }

    std::stable_sort(
        order.begin(), order.end(),
        [&fractional](const std::int32_t left, const std::int32_t right)
        {
            if (fractional[static_cast<std::size_t>(left)]
                == fractional[static_cast<std::size_t>(right)])
            {
                return left < right;
            }
            return fractional[static_cast<std::size_t>(left)]
                > fractional[static_cast<std::size_t>(right)];
        });
    const std::int64_t deficit =
        static_cast<std::int64_t>(sphere.nPoints) - allocated;
    if (deficit < 0 || deficit > nBands)
    {
        throw std::runtime_error("equal-area sphere remainder allocation failed");
    }
    for (std::int64_t index = 0; index < deficit; ++index)
    {
        ++bandCounts[static_cast<std::size_t>(order[static_cast<std::size_t>(index)])];
    }
    if (std::accumulate(bandCounts.begin(), bandCounts.end(), std::int64_t{0})
            != sphere.nPoints
        || std::any_of(
            bandCounts.begin(), bandCounts.end(),
            [](const std::int32_t count) { return count <= 0; }))
    {
        throw std::runtime_error("equal-area sphere azimuth allocation failed");
    }

    for (std::int32_t band = 0; band < nBands; ++band)
    {
        const auto count = bandCounts[static_cast<std::size_t>(band)];
        const double theta = (static_cast<double>(band) + 0.5) * dtheta;
        const double dphi = 2.0 * pi / static_cast<double>(count);
        const double phi0 =
            0.5 * dphi * static_cast<double>((band + 1) % 2);
        const double sinTheta = std::sin(theta);
        const double cosTheta = std::cos(theta);
        const double pointArea =
            bandArea[static_cast<std::size_t>(band)] / static_cast<double>(count);
        for (std::int32_t azimuth = 0; azimuth < count; ++azimuth)
        {
            const double phi =
                phi0 + static_cast<double>(azimuth) * dphi;
            const std::array<double, 3> normal{
                sinTheta * std::cos(phi),
                sinTheta * std::sin(phi),
                cosTheta};
            const std::array<double, 3> point{
                sphere.center[0] + sphere.radius * normal[0],
                sphere.center[1] + sphere.radius * normal[1],
                sphere.center[2] + sphere.radius * normal[2]};
            appendPoint(geometry, point, normal, pointArea, sphere.surfaceId);
        }
    }
    if (geometry.x.size() - first != static_cast<std::size_t>(sphere.nPoints))
    {
        throw std::runtime_error("equal-area sphere point construction failed");
    }
    checkArea(geometry, first, sphereArea, "sphere");
    geometry.sphereBandCounts = std::move(bandCounts);
    geometry.sphereMeanSpacing =
        std::sqrt(sphereArea / static_cast<double>(sphere.nPoints));
}

void appendBoxFace(
    const BoxSpec& box,
    const std::array<double, 3>& spacing,
    const std::size_t axis,
    const int side,
    const std::size_t outerAxis,
    const std::size_t innerAxis,
    const std::int32_t nOuter,
    const std::int32_t nInner,
    SurfaceGeometry& geometry)
{
    for (std::int32_t outer = 0; outer < nOuter; ++outer)
    {
        for (std::int32_t inner = 0; inner < nInner; ++inner)
        {
            std::array<double, 3> point = box.minCorner;
            point[axis] = side < 0 ? box.minCorner[axis] : box.maxCorner[axis];
            point[outerAxis] +=
                (static_cast<double>(outer) + 0.5) * spacing[outerAxis];
            point[innerAxis] +=
                (static_cast<double>(inner) + 0.5) * spacing[innerAxis];
            std::array<double, 3> normal{};
            normal[axis] = static_cast<double>(side);
            const double pointArea = spacing[outerAxis] * spacing[innerAxis];
            appendPoint(geometry, point, normal, pointArea, box.surfaceId);
        }
    }
}

void appendBox(const BoxSpec& box, SurfaceGeometry& geometry)
{
    const std::size_t first = geometry.x.size();
    std::array<double, 3> lengths{};
    std::array<double, 3> spacing{};
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        lengths[axis] = box.maxCorner[axis] - box.minCorner[axis];
        spacing[axis] = lengths[axis] / static_cast<double>(box.nCells[axis]);
    }

    struct Face
    {
        std::int32_t bit;
        std::size_t axis;
        int side;
        std::size_t outerAxis;
        std::size_t innerAxis;
        std::int32_t nOuter;
        std::int32_t nInner;
        double analyticArea;
    };
    const std::array<Face, 6> faces{{
        {boxFaceXMin, 0, -1, 1, 2, box.nCells[1], box.nCells[2], lengths[1] * lengths[2]},
        {boxFaceXMax, 0, +1, 1, 2, box.nCells[1], box.nCells[2], lengths[1] * lengths[2]},
        {boxFaceYMin, 1, -1, 0, 2, box.nCells[0], box.nCells[2], lengths[0] * lengths[2]},
        {boxFaceYMax, 1, +1, 0, 2, box.nCells[0], box.nCells[2], lengths[0] * lengths[2]},
        {boxFaceZMin, 2, -1, 0, 1, box.nCells[0], box.nCells[1], lengths[0] * lengths[1]},
        {boxFaceZMax, 2, +1, 0, 1, box.nCells[0], box.nCells[1], lengths[0] * lengths[1]}
    }};
    double expectedArea = 0.0;
    for (const auto& face : faces)
    {
        if ((box.openFaces & face.bit) == 0)
        {
            appendBoxFace(
                box,
                spacing,
                face.axis,
                face.side,
                face.outerAxis,
                face.innerAxis,
                face.nOuter,
                face.nInner,
                geometry);
            expectedArea += face.analyticArea;
        }
    }

    const auto expectedCount = checkedBoxPointCount(box, 0);
    if (geometry.x.size() - first != static_cast<std::size_t>(expectedCount))
    {
        throw std::runtime_error("midpoint box point construction failed");
    }
    checkArea(geometry, first, expectedArea, "box");
}

void validateGeometry(const SurfaceGeometry& geometry)
{
    const std::size_t size = geometry.x.size();
    const auto sameSize = [size](const auto& values)
    {
        return values.size() == size;
    };
    if (!sameSize(geometry.y) || !sameSize(geometry.z)
        || !sameSize(geometry.nx) || !sameSize(geometry.ny)
        || !sameSize(geometry.nz) || !sameSize(geometry.area)
        || !sameSize(geometry.pointSurfaceId))
    {
        throw std::runtime_error("permeable surface geometry array sizes differ");
    }
    for (std::size_t index = 0; index < size; ++index)
    {
        if (!std::isfinite(geometry.x[index])
            || !std::isfinite(geometry.y[index])
            || !std::isfinite(geometry.z[index])
            || !std::isfinite(geometry.nx[index])
            || !std::isfinite(geometry.ny[index])
            || !std::isfinite(geometry.nz[index])
            || !std::isfinite(geometry.area[index]))
        {
            throw std::runtime_error("permeable surface geometry contains nonfinite values");
        }
        if (geometry.area[index] <= 0.0)
        {
            throw std::runtime_error(
                "permeable surface quadrature weights must be positive");
        }
        const double magnitude = std::sqrt(
            geometry.nx[index] * geometry.nx[index]
            + geometry.ny[index] * geometry.ny[index]
            + geometry.nz[index] * geometry.nz[index]);
        if (std::abs(magnitude - 1.0) > 1.0e-12)
        {
            throw std::runtime_error(
                "permeable surface normals must have unit magnitude");
        }
    }
}

} // namespace

void validateSurfaceSpec(const SurfaceSetSpec& specification)
{
    if (!specification.sphere && specification.boxes.empty())
    {
        throw std::invalid_argument(
            "surfaces must contain a sphere and/or at least one box");
    }
    if (specification.boxes.size() > 3)
    {
        throw std::invalid_argument(
            "surfaces.boxes may contain at most three boxes");
    }
    if (specification.sphere)
    {
        const auto& sphere = *specification.sphere;
        checkSurfaceId(sphere.surfaceId, "sphere");
        if (sphere.nPoints < 32)
        {
            throw std::invalid_argument(
                "sphere.n_points must be an integer >= 32");
        }
        if (!finiteVector(sphere.center))
        {
            throw std::invalid_argument(
                "sphere.center must contain exactly three finite numbers");
        }
        if (!std::isfinite(sphere.radius) || sphere.radius <= 0.0)
        {
            throw std::invalid_argument(
                "sphere.radius must be finite and positive");
        }
    }
    for (std::size_t index = 0; index < specification.boxes.size(); ++index)
    {
        const auto& box = specification.boxes[index];
        const auto label = boxLabel(index);
        checkSurfaceId(box.surfaceId, label);
        if (!finiteVector(box.minCorner))
        {
            throw std::invalid_argument(
                label + ".min_corner must contain exactly three finite numbers");
        }
        if (!finiteVector(box.maxCorner))
        {
            throw std::invalid_argument(
                label + ".max_corner must contain exactly three finite numbers");
        }
        if (std::any_of(
            box.nCells.begin(), box.nCells.end(),
            [](const std::int32_t count) { return count < 1; }))
        {
            throw std::invalid_argument(
                label + ".n_cells must contain exactly three positive integers");
        }
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            if (box.minCorner[axis] >= box.maxCorner[axis])
            {
                throw std::invalid_argument(
                    label + ".min_corner must be strictly below max_corner");
            }
        }
        if (box.quadrature != cellCenteredMidpoint)
        {
            throw std::invalid_argument(
                label + ".quadrature must be 'cell_centered_midpoint'");
        }
        static_cast<void>(checkedBoxPointCount(box, index));
    }

    const auto ordered = orderedSurfaces(specification);
    for (std::size_t index = 1; index < ordered.size(); ++index)
    {
        if (ordered[index - 1].surfaceId == ordered[index].surfaceId)
        {
            throw std::invalid_argument("surface_id values must be unique");
        }
    }
}

SurfaceGeometry buildSurfaceGeometry(const SurfaceSetSpec& specification)
{
    validateSurfaceSpec(specification);
    const auto ordered = orderedSurfaces(specification);

    std::int64_t totalPoints = 0;
    for (const auto& surface : ordered)
    {
        if (surface.pointCount
            > std::numeric_limits<std::int64_t>::max() - totalPoints)
        {
            throw std::invalid_argument("permeable surface point-count sum overflow");
        }
        totalPoints += surface.pointCount;
    }
    if (static_cast<std::uint64_t>(totalPoints)
        > static_cast<std::uint64_t>(
            std::numeric_limits<std::size_t>::max() / sizeof(double)))
    {
        throw std::invalid_argument(
            "permeable surface point count exceeds addressable size");
    }

    SurfaceGeometry geometry;
    reserveGeometry(geometry, static_cast<std::size_t>(totalPoints));
    geometry.surfaceOffsets.reserve(ordered.size() + 1);
    geometry.surfaceOffsets.push_back(0);
    geometry.surfaceIds.reserve(ordered.size());
    geometry.surfaceTypes.reserve(ordered.size());

    for (const auto& surface : ordered)
    {
        geometry.surfaceIds.push_back(surface.surfaceId);
        geometry.surfaceTypes.push_back(surface.surfaceType);
        if (surface.sphere)
        {
            geometry.sphere = *surface.sphere;
            appendSphere(*surface.sphere, geometry);
        }
        else
        {
            geometry.boxes.push_back(*surface.box);
            geometry.boxSurfaceIds.push_back(surface.box->surfaceId);
            geometry.boxMinCorners.insert(
                geometry.boxMinCorners.end(),
                surface.box->minCorner.begin(), surface.box->minCorner.end());
            geometry.boxMaxCorners.insert(
                geometry.boxMaxCorners.end(),
                surface.box->maxCorner.begin(), surface.box->maxCorner.end());
            geometry.boxResolutions.insert(
                geometry.boxResolutions.end(),
                surface.box->nCells.begin(), surface.box->nCells.end());
            geometry.boxOpenFaces.push_back(surface.box->openFaces);
            appendBox(*surface.box, geometry);
        }
        geometry.surfaceOffsets.push_back(
            static_cast<std::int64_t>(geometry.x.size()));
    }
    validateGeometry(geometry);
    return geometry;
}

} // namespace aconeko::permeable
