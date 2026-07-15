// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Eman Bagheri
#ifndef ACONEKO_OPENFOAM_DECOMPOSED_LAYOUT_H
#define ACONEKO_OPENFOAM_DECOMPOSED_LAYOUT_H

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace aconeko::openfoam
{

// Values per sampled point: p, Ux, Uy, Uz and rho.
inline constexpr std::size_t sampledComponentCount = 5;

struct ExchangePlan
{
    std::size_t globalCount{0};
    std::size_t slabOffset{0};
    std::size_t slabCount{0};
    int rank{0};
    int rankCount{1};

    // Global indices of the points sampled on this rank, ascending.
    std::vector<std::size_t> ownedGlobalIndices;

    // Point counts and displacements per rank, times sampledComponentCount for
    // the values.
    std::vector<int> sendPointCounts;
    std::vector<int> sendPointDisplacements;
    std::vector<int> receivePointCounts;
    std::vector<int> receivePointDisplacements;

    // Send order of the owned points and slab position of the received points.
    std::vector<std::size_t> sendOwnedIndices;
    std::vector<std::size_t> receiveSlabIndices;
};

inline std::size_t floorBoundary
(
    const std::size_t globalCount,
    const int boundary,
    const int rankCount
)
{
    if (rankCount < 1 || boundary < 0 || boundary > rankCount)
    {
        throw std::invalid_argument("invalid rank boundary");
    }
    const auto ranks = static_cast<std::size_t>(rankCount);
    const auto position = static_cast<std::size_t>(boundary);
    return (globalCount / ranks) * position
         + ((globalCount % ranks) * position) / ranks;
}

inline int localOwnerCandidate
(
    const long long localCell,
    const int rank,
    const int rankCount
)
{
    if (rankCount < 1 || rank < 0 || rank >= rankCount)
    {
        throw std::invalid_argument("invalid owner-candidate rank layout");
    }

    // This rank if a local cell holds the point, else rankCount for the minimum
    // over all ranks
    return localCell >= 0 ? rank : rankCount;
}

inline int lowestRankOwner(const std::vector<long long>& localCells)
{
    if (localCells.empty()
        || localCells.size()
            > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    {
        throw std::invalid_argument("owner candidate list has invalid size");
    }
    const int rankCount = static_cast<int>(localCells.size());
    int owner = rankCount;
    for (int rank = 0; rank < rankCount; ++rank)
    {
        owner = std::min
        (
            owner,
            localOwnerCandidate
            (
                localCells[static_cast<std::size_t>(rank)],
                rank,
                rankCount
            )
        );
    }
    return owner;
}

inline ExchangePlan buildExchangePlan
(
    const std::vector<int>& ownerRankByPoint,
    const int rank,
    const int rankCount
)
{
    if (rankCount < 1 || rank < 0 || rank >= rankCount)
    {
        throw std::invalid_argument("invalid exchange-plan rank layout");
    }
    if (ownerRankByPoint.size()
        > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    {
        throw std::invalid_argument("exchange plan exceeds MPI int counts");
    }

    ExchangePlan plan;
    plan.globalCount = ownerRankByPoint.size();
    plan.rank = rank;
    plan.rankCount = rankCount;
    plan.slabOffset = floorBoundary(plan.globalCount, rank, rankCount);
    const std::size_t slabStop =
        floorBoundary(plan.globalCount, rank + 1, rankCount);
    plan.slabCount = slabStop - plan.slabOffset;

    std::vector<int> targetRankByPoint(plan.globalCount, -1);
    for (int target = 0; target < rankCount; ++target)
    {
        const std::size_t begin =
            floorBoundary(plan.globalCount, target, rankCount);
        const std::size_t end =
            floorBoundary(plan.globalCount, target + 1, rankCount);
        for (std::size_t globalIndex = begin; globalIndex < end; ++globalIndex)
        {
            targetRankByPoint[globalIndex] = target;
        }
    }

    for (std::size_t globalIndex = 0;
         globalIndex < plan.globalCount;
         ++globalIndex)
    {
        const int owner = ownerRankByPoint[globalIndex];
        if (owner < 0 || owner >= rankCount)
        {
            throw std::invalid_argument
            (
                "exchange plan contains an invalid point owner"
            );
        }
        if (targetRankByPoint[globalIndex] < 0)
        {
            throw std::logic_error("floor slabs do not cover the global range");
        }
        if (owner == rank)
        {
            plan.ownedGlobalIndices.push_back(globalIndex);
        }
    }

    plan.sendPointCounts.assign(static_cast<std::size_t>(rankCount), 0);
    plan.receivePointCounts.assign(static_cast<std::size_t>(rankCount), 0);
    for (const std::size_t globalIndex : plan.ownedGlobalIndices)
    {
        ++plan.sendPointCounts
        [
            static_cast<std::size_t>(targetRankByPoint[globalIndex])
        ];
    }
    for (std::size_t globalIndex = plan.slabOffset;
         globalIndex < slabStop;
         ++globalIndex)
    {
        ++plan.receivePointCounts
        [
            static_cast<std::size_t>(ownerRankByPoint[globalIndex])
        ];
    }

    const auto prefix = [](const std::vector<int>& counts)
    {
        std::vector<int> displacements(counts.size(), 0);
        int running = 0;
        for (std::size_t index = 0; index < counts.size(); ++index)
        {
            displacements[index] = running;
            if (counts[index] > std::numeric_limits<int>::max() - running)
            {
                throw std::invalid_argument
                (
                    "exchange plan displacement exceeds MPI int range"
                );
            }
            running += counts[index];
        }
        return displacements;
    };
    plan.sendPointDisplacements = prefix(plan.sendPointCounts);
    plan.receivePointDisplacements = prefix(plan.receivePointCounts);

    plan.sendOwnedIndices.resize(plan.ownedGlobalIndices.size());
    std::vector<int> sendCursor = plan.sendPointDisplacements;
    for (std::size_t ownedIndex = 0;
         ownedIndex < plan.ownedGlobalIndices.size();
         ++ownedIndex)
    {
        const int target = targetRankByPoint
        [
            plan.ownedGlobalIndices[ownedIndex]
        ];
        plan.sendOwnedIndices
        [
            static_cast<std::size_t>
            (
                sendCursor[static_cast<std::size_t>(target)]++
            )
        ] = ownedIndex;
    }

    plan.receiveSlabIndices.resize(plan.slabCount);
    std::vector<int> receiveCursor = plan.receivePointDisplacements;
    for (std::size_t globalIndex = plan.slabOffset;
         globalIndex < slabStop;
         ++globalIndex)
    {
        const int owner = ownerRankByPoint[globalIndex];
        plan.receiveSlabIndices
        [
            static_cast<std::size_t>
            (
                receiveCursor[static_cast<std::size_t>(owner)]++
            )
        ] = globalIndex - plan.slabOffset;
    }

    return plan;
}

inline void packOwnedRecords
(
    const ExchangePlan& plan,
    const std::size_t componentCount,
    const double* ownedRecords,
    double* packedRecords
)
{
    if (componentCount == 0)
    {
        throw std::invalid_argument("record component count must be positive");
    }
    if (plan.sendOwnedIndices.empty())
    {
        return;
    }
    if (ownedRecords == nullptr || packedRecords == nullptr)
    {
        throw std::invalid_argument("non-empty owner packing requires buffers");
    }

    for (std::size_t packedIndex = 0;
         packedIndex < plan.sendOwnedIndices.size();
         ++packedIndex)
    {
        const std::size_t ownedIndex = plan.sendOwnedIndices[packedIndex];
        std::copy_n
        (
            ownedRecords + componentCount * ownedIndex,
            componentCount,
            packedRecords + componentCount * packedIndex
        );
    }
}

inline void assembleReceivedRecords
(
    const ExchangePlan& plan,
    const std::size_t componentCount,
    const double* receivedRecords,
    double* slabRecords
)
{
    if (componentCount == 0)
    {
        throw std::invalid_argument("record component count must be positive");
    }
    if (plan.receiveSlabIndices.empty())
    {
        return;
    }
    if (receivedRecords == nullptr || slabRecords == nullptr)
    {
        throw std::invalid_argument("non-empty slab assembly requires buffers");
    }

    for (std::size_t receivedIndex = 0;
         receivedIndex < plan.receiveSlabIndices.size();
         ++receivedIndex)
    {
        const std::size_t slabIndex = plan.receiveSlabIndices[receivedIndex];
        std::copy_n
        (
            receivedRecords + componentCount * receivedIndex,
            componentCount,
            slabRecords + componentCount * slabIndex
        );
    }
}

} // namespace aconeko::openfoam

#endif
