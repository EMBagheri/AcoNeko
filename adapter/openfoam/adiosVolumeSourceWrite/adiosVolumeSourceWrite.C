// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Eman Bagheri
/*---------------------------------------------------------------------------*\
    aconeko OpenFOAM Lighthill volume-source function object
\*---------------------------------------------------------------------------*/

#include "adiosVolumeSourceWrite.H"

#include "ITstream.H"
#include "OStringStream.H"
#include "Pstream.H"
#include "PtrList.H"
#include "Time.H"
#include "UPstream.H"
#include "addToRunTimeSelectionTable.H"
#include "dimensionSets.H"
#include "fvcDiv.H"
#include "fvcGrad.H"
#include "labelIOList.H"
#include "surfaceInterpolate.H"
#include "surfaceFields.H"
#include "volFields.H"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace Foam
{
namespace functionObjects
{
    defineTypeNameAndDebug(adiosVolumeSourceWrite, 0);
    addToRunTimeSelectionTable
    (
        functionObject,
        adiosVolumeSourceWrite,
        dictionary
    );
}
}

namespace
{

std::string lowerCase(const Foam::word& value)
{
    std::string result(value.c_str());
    std::transform
    (
        result.begin(),
        result.end(),
        result.begin(),
        [](const unsigned char character)
        {
            return static_cast<char>(std::tolower(character));
        }
    );
    return result;
}

Foam::string immutableDictionaryText(const Foam::dictionary& dict)
{
    Foam::dictionary immutable(dict);
    immutable.remove("log");
    Foam::OStringStream stream;
    immutable.write(stream, false);
    return stream.str();
}

void validateKeys
(
    const Foam::dictionary& dict,
    const std::set<std::string>& allowed,
    const char* label
)
{
    for (const Foam::word& keyword : dict.toc())
    {
        if (allowed.find(keyword.c_str()) == allowed.end())
        {
            FatalIOErrorInFunction(dict)
                << label << " contains unsupported entry '" << keyword << "'"
                << exit(Foam::FatalIOError);
        }
    }
}

std::array<double, 3> toArray(const Foam::vector& value)
{
    return {{double(value.x()), double(value.y()), double(value.z())}};
}

std::string mpiDiagnostic(const int status)
{
    std::array<char, MPI_MAX_ERROR_STRING> buffer{};
    int length = 0;
    if
    (
        MPI_Error_string(status, buffer.data(), &length) != MPI_SUCCESS
     || length <= 0
    )
    {
        return "MPI error code " + std::to_string(status);
    }
    return std::string(buffer.data(), static_cast<std::size_t>(length));
}

void checkMpi(const int status, const char* operation)
{
    if (status != MPI_SUCCESS)
    {
        FatalErrorInFunction
            << operation << " failed: " << mpiDiagnostic(status)
            << exit(Foam::FatalError);
    }
}

std::size_t floorBoundary
(
    const std::size_t count,
    const int boundary,
    const int rankCount
)
{
    const std::size_t ranks = static_cast<std::size_t>(rankCount);
    const std::size_t position = static_cast<std::size_t>(boundary);
    return (count / ranks) * position + ((count % ranks) * position) / ranks;
}

int writerRankForIndex
(
    const std::size_t index,
    const std::size_t count,
    const int rankCount
)
{
    for (int rank = 0; rank < rankCount; ++rank)
    {
        if (index < floorBoundary(count, rank + 1, rankCount))
        {
            return rank;
        }
    }
    throw std::logic_error("canonical index is outside the writer partition");
}

std::vector<int> displacements(const std::vector<int>& counts)
{
    std::vector<int> result(counts.size(), 0);
    int running = 0;
    for (std::size_t index = 0; index < counts.size(); ++index)
    {
        result[index] = running;
        if (counts[index] > std::numeric_limits<int>::max() - running)
        {
            throw std::invalid_argument("MPI displacement exceeds int range");
        }
        running += counts[index];
    }
    return result;
}

template<class Value>
Value* mpiBuffer(std::vector<Value>& values, Value& empty)
{
    return values.empty() ? &empty : values.data();
}

template<class Value>
const Value* mpiBuffer(const std::vector<Value>& values, const Value& empty)
{
    return values.empty() ? &empty : values.data();
}

std::string schemeText(Foam::ITstream& scheme)
{
    Foam::OStringStream stream;
    bool first = true;
    for (const Foam::token& token : scheme.tokens())
    {
        if (!first)
        {
            stream << ' ';
        }
        stream << token;
        first = false;
    }
    std::string result(stream.str().c_str());
    if
    (
        result.size() >= 2
     && result.front() == '"'
     && result.back() == '"'
    )
    {
        result = result.substr(1, result.size() - 2);
    }
    return result;
}

bool finiteTriple(const std::array<double, 3>& values)
{
    return std::all_of
    (
        values.begin(),
        values.end(),
        [](const double value) { return std::isfinite(value); }
    );
}

} // End anonymous namespace


void Foam::functionObjects::adiosVolumeSourceWrite::parseInitialDictionary
(
    const dictionary& dict
)
{
    static const std::set<std::string> topLevelKeys
    {
        "type", "libs", "enabled", "errors", "log", "useNamePrefix",
        "region", "timeStart", "timeEnd", "executeControl",
        "executeInterval", "writeControl", "writeInterval", "velocityField",
        "meanVelocityProductField", "rho0", "c0", "expectedDynamicSteps",
        "sourceDt", "timeOrigin", "fixedDtTolerance", "emitGradients",
        "file", "dryRun",
        "regions"
    };
    validateKeys(dict, topLevelKeys, "adiosVolumeSourceWrite dictionary");
    if (functionObject::postProcess)
    {
        FatalIOErrorInFunction(dict)
            << type() << " writes the source during the run and cannot run in post-processing mode"
            << exit(FatalIOError);
    }

    const word executeControl = dict.get<word>("executeControl");
    const label executeInterval = dict.get<label>("executeInterval");
    const word writeControl = dict.get<word>("writeControl");
    const label writeInterval = dict.get<label>("writeInterval");
    if
    (
        executeControl != "timeStep"
     || executeInterval != 1
     || writeControl != "timeStep"
     || writeInterval < 1
    )
    {
        FatalIOErrorInFunction(dict)
            << "volume-source needs executeControl timeStep, "
            << "executeInterval 1, writeControl timeStep and a positive "
            << "writeInterval, got " << executeControl << ' '
            << executeInterval << ' ' << writeControl << ' ' << writeInterval
            << exit(FatalIOError);
    }

    velocityFieldName_ = dict.getOrDefault<word>("velocityField", "U");
    meanVelocityProductFieldName_ = dict.getOrDefault<word>
    (
        "meanVelocityProductField",
        "UPrime2Mean"
    );
    rho0_ = dict.get<scalar>("rho0");
    c0_ = dict.get<scalar>("c0");
    expectedDynamicSteps_ = dict.get<label>("expectedDynamicSteps");
    sourceDt_ = dict.get<scalar>("sourceDt");
    timeOrigin_ = dict.getOrDefault<scalar>("timeOrigin", 0.0);
    fixedDtTolerance_ = dict.getOrDefault<scalar>
    (
        "fixedDtTolerance",
        1.0e-13
    );
    emitGradients_ = dict.getOrDefault<bool>("emitGradients", true);
    dryRun_ = dict.getOrDefault<bool>("dryRun", false);
    if
    (
        !std::isfinite(double(rho0_))
     || rho0_ <= 0
     || !std::isfinite(double(c0_))
     || c0_ <= 0
     || expectedDynamicSteps_ < 1
     || !std::isfinite(double(sourceDt_))
     || sourceDt_ <= 0
     || !std::isfinite(double(timeOrigin_))
     || !std::isfinite(double(fixedDtTolerance_))
     || fixedDtTolerance_ <= 0
    )
    {
        FatalIOErrorInFunction(dict)
            << "rho0, c0, expectedDynamicSteps, sourceDt and fixedDtTolerance must be "
            << "finite and positive, timeOrigin finite"
            << exit(FatalIOError);
    }

    outputFile_ = dict.getOrDefault<fileName>("file", "volume_source.bp");
    outputFile_.expand();
    if (outputFile_.empty())
    {
        FatalIOErrorInFunction(dict)
            << "file must name the ADIOS2 BP file to write"
            << exit(FatalIOError);
    }

    if (!dict.found("regions", keyType::LITERAL))
    {
        FatalIOErrorInFunction(dict)
            << "regions must be a nonempty list of box/sphere dictionaries"
            << exit(FatalIOError);
    }
    PtrList<dictionary> regionDictionaries(dict.lookup("regions"));
    if (regionDictionaries.empty())
    {
        FatalIOErrorInFunction(dict)
            << "regions must contain at least one box or sphere"
            << exit(FatalIOError);
    }
    regions_.clear();
    regions_.reserve(static_cast<std::size_t>(regionDictionaries.size()));
    std::set<std::int32_t> ids;
    forAll(regionDictionaries, regionIndex)
    {
        const dictionary& regionDict = regionDictionaries[regionIndex];
        const word kind = regionDict.get<word>("type");
        aconeko::volume::Region region;
        const label rawId = regionDict.get<label>("regionId");
        if
        (
            rawId < 0
         || static_cast<std::uint64_t>(rawId)
            > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())
        )
        {
            FatalIOErrorInFunction(regionDict)
                << "regionId must be a nonnegative int32, got " << rawId
                << exit(FatalIOError);
        }
        region.id = static_cast<std::int32_t>(rawId);
        if (!ids.insert(region.id).second)
        {
            FatalIOErrorInFunction(regionDict)
                << "duplicate regionId " << region.id
                << exit(FatalIOError);
        }

        if (lowerCase(kind) == "box")
        {
            validateKeys
            (
                regionDict,
                {
                    "type", "regionId", "minCorner", "maxCorner",
                    "windowCore", "windowWidth"
                },
                "box region"
            );
            region.type = aconeko::volume::regionBox;
            region.boxMin = toArray(regionDict.get<vector>("minCorner"));
            region.boxMax = toArray(regionDict.get<vector>("maxCorner"));
            region.windowCore = toArray(regionDict.get<vector>("windowCore"));
            region.windowWidth = toArray(regionDict.get<vector>("windowWidth"));
            if
            (
                !finiteTriple(region.boxMin)
             || !finiteTriple(region.boxMax)
             || !finiteTriple(region.windowCore)
             || !finiteTriple(region.windowWidth)
            )
            {
                FatalIOErrorInFunction(regionDict)
                    << "box geometry/window values must be finite"
                    << exit(FatalIOError);
            }
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                const double halfExtent =
                    0.5 * (region.boxMax[axis] - region.boxMin[axis]);
                if
                (
                    region.boxMin[axis] >= region.boxMax[axis]
                 || region.windowCore[axis] < 0.0
                 || region.windowWidth[axis] <= 0.0
                 || region.windowCore[axis] + region.windowWidth[axis]
                    > halfExtent
                )
                {
                    FatalIOErrorInFunction(regionDict)
                        << "box bounds and half-Hann core/width are inconsistent"
                        << exit(FatalIOError);
                }
            }
        }
        else if (lowerCase(kind) == "sphere")
        {
            validateKeys
            (
                regionDict,
                {
                    "type", "regionId", "center", "radius",
                    "windowCore", "windowWidth"
                },
                "sphere region"
            );
            region.type = aconeko::volume::regionSphere;
            region.sphereCenter = toArray(regionDict.get<vector>("center"));
            region.sphereRadius = double(regionDict.get<scalar>("radius"));
            const double core = double(regionDict.get<scalar>("windowCore"));
            const double width = double(regionDict.get<scalar>("windowWidth"));
            region.windowCore = {{core, core, core}};
            region.windowWidth = {{width, width, width}};
            if
            (
                !finiteTriple(region.sphereCenter)
             || !std::isfinite(region.sphereRadius)
             || region.sphereRadius <= 0.0
             || !std::isfinite(core)
             || core < 0.0
             || !std::isfinite(width)
             || width <= 0.0
             || core + width > region.sphereRadius
            )
            {
                FatalIOErrorInFunction(regionDict)
                    << "sphere geometry/window values are inconsistent"
                    << exit(FatalIOError);
            }
        }
        else
        {
            FatalIOErrorInFunction(regionDict)
                << "region type must be 'box' or 'sphere', got '" << kind << "'"
                << exit(FatalIOError);
        }
        regions_.push_back(region);
    }
    std::sort
    (
        regions_.begin(),
        regions_.end(),
        [](const auto& left, const auto& right) { return left.id < right.id; }
    );
}


void Foam::functionObjects::adiosVolumeSourceWrite::initialiseMpi
(
    const dictionary& dict
)
{
    int initialised = 0;
    int finalised = 0;
    checkMpi(MPI_Initialized(&initialised), "MPI_Initialized(volume source)");
    checkMpi(MPI_Finalized(&finalised), "MPI_Finalized(volume source)");
    if (initialised == 0)
    {
        if (!UPstream::initNull())
        {
            FatalIOErrorInFunction(dict)
                << "failed to initialize MPI for the serial volume producer"
                << exit(FatalIOError);
        }
        checkMpi(MPI_Initialized(&initialised), "MPI_Initialized(after initNull)");
    }
    if (initialised == 0 || finalised != 0)
    {
        FatalIOErrorInFunction(dict)
            << "volume producer requires initialized, non-finalized MPI"
            << exit(FatalIOError);
    }
    checkMpi(MPI_Comm_rank(MPI_COMM_WORLD, &rank_), "MPI_Comm_rank(volume source)");
    checkMpi(MPI_Comm_size(MPI_COMM_WORLD, &rankCount_), "MPI_Comm_size(volume source)");
    mpiCollectives_ = rankCount_ > 1;
    if (UPstream::parRun())
    {
        const bool singleWorld =
            UPstream::allWorlds().size() <= 1
         && UPstream::sameProcs(UPstream::worldComm, UPstream::commGlobal());
        const bool matching =
            UPstream::nProcs(UPstream::worldComm) == rankCount_
         && UPstream::myProcNo(UPstream::worldComm) == rank_;
        if (!singleWorld || !matching)
        {
            FatalIOErrorInFunction(dict)
                << "volume-source requires one OpenFOAM world matching "
                << "MPI_COMM_WORLD"
                << exit(FatalIOError);
        }
    }
}


void Foam::functionObjects::adiosVolumeSourceWrite::validateFields
(
    const dictionary& dict
) const
{
    if (!mesh_.foundObject<volVectorField>(velocityFieldName_))
    {
        FatalIOErrorInFunction(dict)
            << "velocity field '" << velocityFieldName_
            << "' is not registered as a volVectorField"
            << exit(FatalIOError);
    }
    if (!mesh_.foundObject<volSymmTensorField>(meanVelocityProductFieldName_))
    {
        FatalIOErrorInFunction(dict)
            << "mean velocity-product field '" << meanVelocityProductFieldName_
            << "' is not registered as a volSymmTensorField"
            << exit(FatalIOError);
    }
    const volVectorField& velocity =
        mesh_.lookupObject<volVectorField>(velocityFieldName_);
    const volSymmTensorField& meanProduct =
        mesh_.lookupObject<volSymmTensorField>(meanVelocityProductFieldName_);
    if (velocity.dimensions() != dimVelocity)
    {
        FatalIOErrorInFunction(dict)
            << "velocity field dimensions are " << velocity.dimensions()
            << ", expected " << dimVelocity << exit(FatalIOError);
    }
    if (meanProduct.dimensions() != sqr(dimVelocity))
    {
        FatalIOErrorInFunction(dict)
            << "mean velocity-product dimensions are " << meanProduct.dimensions()
            << ", expected " << sqr(dimVelocity) << exit(FatalIOError);
    }
}


void Foam::functionObjects::adiosVolumeSourceWrite::selectCells
(
    const dictionary& dict
)
{
    std::vector<std::int64_t> serialGids(static_cast<std::size_t>(mesh_.nCells()));
    if (UPstream::parRun())
    {
        labelIOList cellAddressing
        (
            IOobject
            (
                "cellProcAddressing",
                mesh_.facesInstance(),
                polyMesh::meshSubDir,
                mesh_,
                IOobject::MUST_READ,
                IOobject::NO_WRITE
            )
        );
        if (cellAddressing.size() != mesh_.nCells())
        {
            FatalIOErrorInFunction(dict)
                << "cellProcAddressing size " << cellAddressing.size()
                << " does not match local mesh cells " << mesh_.nCells()
                << exit(FatalIOError);
        }
        forAll(cellAddressing, celli)
        {
            if (cellAddressing[celli] < 0)
            {
                FatalIOErrorInFunction(dict)
                    << "cellProcAddressing contains negative serial cell ID"
                    << exit(FatalIOError);
            }
            serialGids[static_cast<std::size_t>(celli)] =
                static_cast<std::int64_t>(cellAddressing[celli]);
        }
    }
    else
    {
        forAll(mesh_.cells(), celli)
        {
            serialGids[static_cast<std::size_t>(celli)] =
                static_cast<std::int64_t>(celli);
        }
    }

    localCells_.clear();
    localGids_.clear();
    localWindow_.clear();
    localRegionGids_.assign(regions_.size(), {});
    const vectorField& centers = mesh_.C().primitiveField();
    forAll(centers, celli)
    {
        const std::array<double, 3> point = toArray(centers[celli]);
        bool selected = false;
        for (std::size_t region = 0; region < regions_.size(); ++region)
        {
            if (regions_[region].contains(point))
            {
                selected = true;
                localRegionGids_[region].push_back
                (
                    serialGids[static_cast<std::size_t>(celli)]
                );
            }
        }
        if (selected)
        {
            localCells_.push_back(celli);
            localGids_.push_back(serialGids[static_cast<std::size_t>(celli)]);
            localWindow_.push_back
            (
                aconeko::volume::combinedWindowValue(regions_, point)
            );
        }
    }
    if (localCells_.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    {
        FatalIOErrorInFunction(dict)
            << "local selected-cell count exceeds MPI int range"
            << exit(FatalIOError);
    }

    std::vector<std::size_t> order(localGids_.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort
    (
        order.begin(),
        order.end(),
        [this](const std::size_t left, const std::size_t right)
        {
            return localGids_[left] < localGids_[right];
        }
    );
    std::vector<label> sortedCells(localCells_.size());
    std::vector<std::int64_t> sortedGids(localGids_.size());
    std::vector<double> sortedWindow(localWindow_.size());
    for (std::size_t index = 0; index < order.size(); ++index)
    {
        sortedCells[index] = localCells_[order[index]];
        sortedGids[index] = localGids_[order[index]];
        sortedWindow[index] = localWindow_[order[index]];
    }
    localCells_ = std::move(sortedCells);
    localGids_ = std::move(sortedGids);
    localWindow_ = std::move(sortedWindow);
    for (auto& gids : localRegionGids_)
    {
        std::sort(gids.begin(), gids.end());
    }
}


void Foam::functionObjects::adiosVolumeSourceWrite::buildCanonicalLayout
(
    const dictionary& dict
)
{
    const int localCount = static_cast<int>(localGids_.size());
    std::vector<int> counts(static_cast<std::size_t>(rankCount_));
    checkMpi
    (
        MPI_Allgather
        (
            &localCount,
            1,
            MPI_INT,
            counts.data(),
            1,
            MPI_INT,
            MPI_COMM_WORLD
        ),
        "MPI_Allgather(selected cell counts)"
    );
    const std::vector<int> offsets = displacements(counts);
    const int globalCount = offsets.back() + counts.back();
    if (globalCount < 1)
    {
        FatalIOErrorInFunction(dict)
            << "analytic regions contain no OpenFOAM cell centroids"
            << exit(FatalIOError);
    }
    globalGids_.resize(static_cast<std::size_t>(globalCount));
    const std::int64_t emptyGid = 0;
    checkMpi
    (
        MPI_Allgatherv
        (
            mpiBuffer(localGids_, emptyGid),
            localCount,
            MPI_INT64_T,
            globalGids_.data(),
            counts.data(),
            offsets.data(),
            MPI_INT64_T,
            MPI_COMM_WORLD
        ),
        "MPI_Allgatherv(selected cell gids)"
    );
    std::sort(globalGids_.begin(), globalGids_.end());
    if
    (
        globalGids_.front() < 0
     || std::adjacent_find(globalGids_.begin(), globalGids_.end())
        != globalGids_.end()
    )
    {
        FatalIOErrorInFunction(dict)
            << "processor cell addressing did not produce unique nonnegative "
            << "serial element_gid values"
            << exit(FatalIOError);
    }

    for (std::size_t region = 0; region < regions_.size(); ++region)
    {
        const std::uint64_t localRegionCount = localRegionGids_[region].size();
        std::uint64_t globalRegionCount = 0;
        checkMpi
        (
            MPI_Allreduce
            (
                &localRegionCount,
                &globalRegionCount,
                1,
                MPI_UINT64_T,
                MPI_SUM,
                MPI_COMM_WORLD
            ),
            "MPI_Allreduce(region cell count)"
        );
        if (globalRegionCount == 0)
        {
            FatalIOErrorInFunction(dict)
                << "regionId " << regions_[region].id
                << " contains no cell centroid"
                << exit(FatalIOError);
        }
    }

    slabOffset_ = floorBoundary(globalGids_.size(), rank_, rankCount_);
    const std::size_t slabStop =
        floorBoundary(globalGids_.size(), rank_ + 1, rankCount_);
    slabCount_ = slabStop - slabOffset_;
    sendCellCounts_.assign(static_cast<std::size_t>(rankCount_), 0);
    std::vector<std::tuple<int, std::size_t, std::size_t>> destinations;
    destinations.reserve(localGids_.size());
    for (std::size_t local = 0; local < localGids_.size(); ++local)
    {
        const auto position = std::lower_bound
        (
            globalGids_.begin(),
            globalGids_.end(),
            localGids_[local]
        );
        if (position == globalGids_.end() || *position != localGids_[local])
        {
            FatalIOErrorInFunction(dict)
                << "local element_gid is absent from canonical ordering"
                << exit(FatalIOError);
        }
        const std::size_t canonical = static_cast<std::size_t>
        (
            position - globalGids_.begin()
        );
        const int target = writerRankForIndex
        (
            canonical,
            globalGids_.size(),
            rankCount_
        );
        destinations.emplace_back(target, canonical, local);
        ++sendCellCounts_[static_cast<std::size_t>(target)];
    }
    std::sort(destinations.begin(), destinations.end());
    sendLocalIndices_.resize(destinations.size());
    std::vector<std::uint64_t> sendCanonical(destinations.size());
    for (std::size_t packed = 0; packed < destinations.size(); ++packed)
    {
        sendCanonical[packed] = std::get<1>(destinations[packed]);
        sendLocalIndices_[packed] = std::get<2>(destinations[packed]);
    }
    sendCellDisplacements_ = displacements(sendCellCounts_);
    receiveCellCounts_.assign(static_cast<std::size_t>(rankCount_), 0);
    checkMpi
    (
        MPI_Alltoall
        (
            sendCellCounts_.data(),
            1,
            MPI_INT,
            receiveCellCounts_.data(),
            1,
            MPI_INT,
            MPI_COMM_WORLD
        ),
        "MPI_Alltoall(volume route counts)"
    );
    receiveCellDisplacements_ = displacements(receiveCellCounts_);
    const int receiveCount = receiveCellDisplacements_.back()
      + receiveCellCounts_.back();
    if (receiveCount != static_cast<int>(slabCount_))
    {
        FatalIOErrorInFunction(dict)
            << "canonical cell routing receives " << receiveCount
            << " cells, the writer slab needs " << slabCount_
            << exit(FatalIOError);
    }
    std::vector<std::uint64_t> receiveCanonical(slabCount_);
    std::uint64_t empty = 0;
    checkMpi
    (
        MPI_Alltoallv
        (
            mpiBuffer(sendCanonical, empty),
            sendCellCounts_.data(),
            sendCellDisplacements_.data(),
            MPI_UINT64_T,
            mpiBuffer(receiveCanonical, empty),
            receiveCellCounts_.data(),
            receiveCellDisplacements_.data(),
            MPI_UINT64_T,
            MPI_COMM_WORLD
        ),
        "MPI_Alltoallv(canonical cell indices)"
    );
    receiveSlabIndices_.resize(slabCount_);
    std::vector<int> seen(slabCount_, 0);
    for (std::size_t received = 0; received < receiveCanonical.size(); ++received)
    {
        const std::uint64_t canonical = receiveCanonical[received];
        if (canonical < slabOffset_ || canonical >= slabOffset_ + slabCount_)
        {
            FatalIOErrorInFunction(dict)
                << "routed canonical cell lies outside its writer slab"
                << exit(FatalIOError);
        }
        const std::size_t local = static_cast<std::size_t>(canonical - slabOffset_);
        if (seen[local] != 0)
        {
            FatalIOErrorInFunction(dict)
                << "canonical writer slab received a duplicate cell"
                << exit(FatalIOError);
        }
        seen[local] = 1;
        receiveSlabIndices_[received] = local;
    }
    if (std::find(seen.begin(), seen.end(), 0) != seen.end())
    {
        FatalIOErrorInFunction(dict)
            << "canonical writer slab has an uncovered cell"
            << exit(FatalIOError);
    }
}


std::vector<double>
Foam::functionObjects::adiosVolumeSourceWrite::routeDoubles
(
    const std::vector<double>& localRecords,
    const std::size_t componentCount
) const
{
    if
    (
        componentCount == 0
     || localRecords.size() != componentCount * localCells_.size()
    )
    {
        FatalErrorInFunction
            << "local canonical routing record has an invalid shape"
            << exit(FatalError);
    }
    if
    (
        componentCount
        > static_cast<std::size_t>(std::numeric_limits<int>::max())
    )
    {
        FatalErrorInFunction
            << "canonical routing component count exceeds MPI int range"
            << exit(FatalError);
    }
    const int components = static_cast<int>(componentCount);
    std::vector<double> send(componentCount * sendLocalIndices_.size());
    for (std::size_t packed = 0; packed < sendLocalIndices_.size(); ++packed)
    {
        std::copy_n
        (
            localRecords.data() + componentCount * sendLocalIndices_[packed],
            componentCount,
            send.data() + componentCount * packed
        );
    }
    std::vector<int> sendCounts(sendCellCounts_.size());
    std::vector<int> sendOffsets(sendCellDisplacements_.size());
    std::vector<int> receiveCounts(receiveCellCounts_.size());
    std::vector<int> receiveOffsets(receiveCellDisplacements_.size());
    for (std::size_t rank = 0; rank < sendCounts.size(); ++rank)
    {
        const std::array<int, 4> values
        {{
            sendCellCounts_[rank],
            sendCellDisplacements_[rank],
            receiveCellCounts_[rank],
            receiveCellDisplacements_[rank]
        }};
        if
        (
            std::any_of
            (
                values.begin(), values.end(),
                [components](const int value)
                {
                    return value > std::numeric_limits<int>::max() / components;
                }
            )
        )
        {
            FatalErrorInFunction
                << "canonical routing byte counts exceed MPI int range"
                << exit(FatalError);
        }
        sendCounts[rank] = components * sendCellCounts_[rank];
        sendOffsets[rank] = components * sendCellDisplacements_[rank];
        receiveCounts[rank] = components * receiveCellCounts_[rank];
        receiveOffsets[rank] = components * receiveCellDisplacements_[rank];
    }
    std::vector<double> received(componentCount * slabCount_);
    double empty = 0.0;
    checkMpi
    (
        MPI_Alltoallv
        (
            mpiBuffer(send, empty),
            sendCounts.data(),
            sendOffsets.data(),
            MPI_DOUBLE,
            mpiBuffer(received, empty),
            receiveCounts.data(),
            receiveOffsets.data(),
            MPI_DOUBLE,
            MPI_COMM_WORLD
        ),
        "MPI_Alltoallv(canonical double records)"
    );
    std::vector<double> slab(componentCount * slabCount_);
    for (std::size_t receivedIndex = 0;
         receivedIndex < receiveSlabIndices_.size();
         ++receivedIndex)
    {
        std::copy_n
        (
            received.data() + componentCount * receivedIndex,
            componentCount,
            slab.data() + componentCount * receiveSlabIndices_[receivedIndex]
        );
    }
    return slab;
}


std::vector<std::uint64_t>
Foam::functionObjects::adiosVolumeSourceWrite::routeUint64
(
    const std::vector<std::uint64_t>& localValues
) const
{
    if (localValues.size() != localCells_.size())
    {
        FatalErrorInFunction
            << "local uint64 routing record has an invalid shape"
            << exit(FatalError);
    }
    std::vector<std::uint64_t> send(sendLocalIndices_.size());
    for (std::size_t packed = 0; packed < sendLocalIndices_.size(); ++packed)
    {
        send[packed] = localValues[sendLocalIndices_[packed]];
    }
    std::vector<std::uint64_t> received(slabCount_);
    std::uint64_t empty = 0;
    checkMpi
    (
        MPI_Alltoallv
        (
            mpiBuffer(send, empty),
            sendCellCounts_.data(),
            sendCellDisplacements_.data(),
            MPI_UINT64_T,
            mpiBuffer(received, empty),
            receiveCellCounts_.data(),
            receiveCellDisplacements_.data(),
            MPI_UINT64_T,
            MPI_COMM_WORLD
        ),
        "MPI_Alltoallv(canonical uint64 records)"
    );
    std::vector<std::uint64_t> slab(slabCount_);
    for (std::size_t receivedIndex = 0;
         receivedIndex < receiveSlabIndices_.size();
         ++receivedIndex)
    {
        slab[receiveSlabIndices_[receivedIndex]] = received[receivedIndex];
    }
    return slab;
}


void Foam::functionObjects::adiosVolumeSourceWrite::buildStaticData
(
    const dictionary& dict
)
{
    const vectorField& centers = mesh_.C().primitiveField();
    const scalarField& volumes = mesh_.V();
    std::vector<double> local(5 * localCells_.size());
    for (std::size_t index = 0; index < localCells_.size(); ++index)
    {
        const label celli = localCells_[index];
        local[5 * index] = double(centers[celli].x());
        local[5 * index + 1] = double(centers[celli].y());
        local[5 * index + 2] = double(centers[celli].z());
        local[5 * index + 3] = double(volumes[celli]);
        local[5 * index + 4] = localWindow_[index];
        if
        (
            !std::isfinite(local[5 * index])
         || !std::isfinite(local[5 * index + 1])
         || !std::isfinite(local[5 * index + 2])
         || !std::isfinite(local[5 * index + 3])
         || local[5 * index + 3] <= 0.0
         || !std::isfinite(local[5 * index + 4])
         || local[5 * index + 4] < 0.0
         || local[5 * index + 4] > 1.0
        )
        {
            FatalIOErrorInFunction(dict)
                << "selected OpenFOAM C()/V()/window value is invalid"
                << exit(FatalIOError);
        }
    }
    const std::vector<double> routed = routeDoubles(local, 5);
    staticSlab_.globalCount = globalGids_.size();
    staticSlab_.offset = slabOffset_;
    staticSlab_.elementGid.assign
    (
        globalGids_.begin() + static_cast<std::ptrdiff_t>(slabOffset_),
        globalGids_.begin()
      + static_cast<std::ptrdiff_t>(slabOffset_ + slabCount_)
    );
    staticSlab_.pointGid = staticSlab_.elementGid;
    staticSlab_.x.resize(slabCount_);
    staticSlab_.y.resize(slabCount_);
    staticSlab_.z.resize(slabCount_);
    staticSlab_.volume.resize(slabCount_);
    staticSlab_.window.resize(slabCount_);
    for (std::size_t index = 0; index < slabCount_; ++index)
    {
        staticSlab_.x[index] = routed[5 * index];
        staticSlab_.y[index] = routed[5 * index + 1];
        staticSlab_.z[index] = routed[5 * index + 2];
        staticSlab_.volume[index] = routed[5 * index + 3];
        staticSlab_.window[index] = routed[5 * index + 4];
    }

    metadata_ = aconeko::volume::StaticMetadata{};
    if (rank_ == 0)
    {
        const double nan = aconeko::volume::canonicalNan();
        metadata_.regionElementOffsets.push_back(0);
        for (const auto& region : regions_)
        {
            metadata_.regionType.push_back(region.type);
            metadata_.regionId.push_back(region.id);
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                metadata_.boxMin.push_back
                (
                    region.type == aconeko::volume::regionBox
                  ? region.boxMin[axis]
                  : nan
                );
                metadata_.boxMax.push_back
                (
                    region.type == aconeko::volume::regionBox
                  ? region.boxMax[axis]
                  : nan
                );
                metadata_.sphereCenter.push_back
                (
                    region.type == aconeko::volume::regionSphere
                  ? region.sphereCenter[axis]
                  : nan
                );
                metadata_.windowCore.push_back(region.windowCore[axis]);
                metadata_.windowWidth.push_back(region.windowWidth[axis]);
            }
            metadata_.sphereRadius.push_back
            (
                region.type == aconeko::volume::regionSphere
              ? region.sphereRadius
              : nan
            );
        }
        metadata_.derivativeStencilLayers.assign(3, 0);
    }

    for (std::size_t region = 0; region < regions_.size(); ++region)
    {
        const int localCount = static_cast<int>(localRegionGids_[region].size());
        std::vector<int> counts(static_cast<std::size_t>(rankCount_));
        checkMpi
        (
            MPI_Gather
            (
                &localCount,
                1,
                MPI_INT,
                rank_ == 0 ? counts.data() : nullptr,
                1,
                MPI_INT,
                0,
                MPI_COMM_WORLD
            ),
            "MPI_Gather(region membership counts)"
        );
        std::vector<int> offsets;
        int total = 0;
        if (rank_ == 0)
        {
            offsets = displacements(counts);
            total = offsets.back() + counts.back();
        }
        std::vector<std::int64_t> gathered
        (
            rank_ == 0 ? static_cast<std::size_t>(total) : 0
        );
        const std::int64_t empty = 0;
        checkMpi
        (
            MPI_Gatherv
            (
                mpiBuffer(localRegionGids_[region], empty),
                localCount,
                MPI_INT64_T,
                rank_ == 0 ? gathered.data() : nullptr,
                rank_ == 0 ? counts.data() : nullptr,
                rank_ == 0 ? offsets.data() : nullptr,
                MPI_INT64_T,
                0,
                MPI_COMM_WORLD
            ),
            "MPI_Gatherv(region membership gids)"
        );
        if (rank_ == 0)
        {
            std::sort(gathered.begin(), gathered.end());
            if
            (
                gathered.empty()
             || std::adjacent_find(gathered.begin(), gathered.end())
                != gathered.end()
            )
            {
                FatalIOErrorInFunction(dict)
                    << "region membership is empty or contains duplicate serial gids"
                    << exit(FatalIOError);
            }
            metadata_.regionElementGid.insert
            (
                metadata_.regionElementGid.end(),
                gathered.begin(),
                gathered.end()
            );
            metadata_.regionElementOffsets.push_back
            (
                static_cast<std::int64_t>(metadata_.regionElementGid.size())
            );
        }
    }

    std::vector<int> gatherCounts(static_cast<std::size_t>(rankCount_));
    std::vector<int> gatherOffsets(static_cast<std::size_t>(rankCount_));
    for (int rank = 0; rank < rankCount_; ++rank)
    {
        const std::size_t count =
            floorBoundary(globalGids_.size(), rank + 1, rankCount_)
          - floorBoundary(globalGids_.size(), rank, rankCount_);
        if (count > static_cast<std::size_t>(std::numeric_limits<int>::max() / 5))
        {
            FatalIOErrorInFunction(dict)
                << "static hash gather exceeds MPI int range"
                << exit(FatalIOError);
        }
        gatherCounts[static_cast<std::size_t>(rank)] = 5 * static_cast<int>(count);
        gatherOffsets[static_cast<std::size_t>(rank)] = 5 * static_cast<int>
        (
            floorBoundary(globalGids_.size(), rank, rankCount_)
        );
    }
    std::vector<double> canonicalInterleaved
    (
        rank_ == 0 ? 5 * globalGids_.size() : 0
    );
    double emptyDouble = 0.0;
    checkMpi
    (
        MPI_Gatherv
        (
            mpiBuffer(routed, emptyDouble),
            static_cast<int>(routed.size()),
            MPI_DOUBLE,
            rank_ == 0 ? canonicalInterleaved.data() : nullptr,
            gatherCounts.data(),
            gatherOffsets.data(),
            MPI_DOUBLE,
            0,
            MPI_COMM_WORLD
        ),
        "MPI_Gatherv(canonical static hash bytes)"
    );

    std::array<char, 65> meshHash{};
    std::array<char, 65> windowHash{};
    if (rank_ == 0)
    {
        aconeko::volume::CanonicalStaticData canonical;
        canonical.elementGid = globalGids_;
        canonical.pointGid = globalGids_;
        canonical.x.resize(globalGids_.size());
        canonical.y.resize(globalGids_.size());
        canonical.z.resize(globalGids_.size());
        canonical.volume.resize(globalGids_.size());
        canonical.window.resize(globalGids_.size());
        for (std::size_t index = 0; index < globalGids_.size(); ++index)
        {
            canonical.x[index] = canonicalInterleaved[5 * index];
            canonical.y[index] = canonicalInterleaved[5 * index + 1];
            canonical.z[index] = canonicalInterleaved[5 * index + 2];
            canonical.volume[index] = canonicalInterleaved[5 * index + 3];
            canonical.window[index] = canonicalInterleaved[5 * index + 4];
        }
        canonical.regionType = metadata_.regionType;
        canonical.regionId = metadata_.regionId;
        canonical.boxMin = metadata_.boxMin;
        canonical.boxMax = metadata_.boxMax;
        canonical.sphereCenter = metadata_.sphereCenter;
        canonical.sphereRadius = metadata_.sphereRadius;
        canonical.windowCore = metadata_.windowCore;
        canonical.windowWidth = metadata_.windowWidth;
        canonical.regionElementOffsets = metadata_.regionElementOffsets;
        canonical.regionElementGid = metadata_.regionElementGid;
        const std::string meshFingerprint =
            aconeko::volume::meshFingerprint(canonical);
        const std::string windowFingerprint =
            aconeko::volume::windowFingerprint(canonical, regions_);
        std::memcpy(meshHash.data(), meshFingerprint.c_str(), 64);
        std::memcpy(windowHash.data(), windowFingerprint.c_str(), 64);
    }
    checkMpi
    (
        MPI_Bcast(meshHash.data(), meshHash.size(), MPI_CHAR, 0, MPI_COMM_WORLD),
        "MPI_Bcast(mesh fingerprint)"
    );
    checkMpi
    (
        MPI_Bcast(windowHash.data(), windowHash.size(), MPI_CHAR, 0, MPI_COMM_WORLD),
        "MPI_Bcast(window fingerprint)"
    );

    gradientScheme_ = schemeText(mesh_.gradScheme(gradientLookupName_));
    if (gradientScheme_.empty())
    {
        FatalIOErrorInFunction(dict)
            << "the case default grad scheme is empty"
            << exit(FatalIOError);
    }
    derivativeScheme_ =
        "openfoam_fvc_div_conservative_surface_gauss;gradient="
      + gradientScheme_;
    attributes_.expectedDynamicSteps = expectedDynamicSteps_;
    attributes_.sourceDt = sourceDt_;
    attributes_.timeOrigin = timeOrigin_;
    attributes_.fixedDtTolerance = fixedDtTolerance_;
    attributes_.producerRankCount = rankCount_;
    attributes_.nelGlobal = static_cast<std::int64_t>(globalGids_.size());
    attributes_.regionCount = static_cast<std::int64_t>(regions_.size());
    attributes_.rho0 = rho0_;
    attributes_.c0 = c0_;
    attributes_.meshFingerprint = meshHash.data();
    attributes_.windowFingerprint = windowHash.data();
    attributes_.derivativeScheme = derivativeScheme_;
    attributes_.gradientScheme = gradientScheme_;
    attributes_.gradients = emitGradients_;

    Pout<< type() << ' ' << name()
        << ": layout localSelected=" << localCells_.size()
        << " globalSelected=" << globalGids_.size()
        << " slabOffset=" << slabOffset_ << " slabCount=" << slabCount_
        << " gidRule=serial-cellProcAddressing"
        << " mesh=" << attributes_.meshFingerprint
        << " window=" << attributes_.windowFingerprint
        << " gradientScheme='" << gradientScheme_.c_str() << "'" << nl;
}


void Foam::functionObjects::adiosVolumeSourceWrite::initialiseWriter()
{
    if (dryRun_)
    {
        Info<< type() << ' ' << name()
            << ": dry run, static data checked, no file written" << nl;
        return;
    }
    aconeko::volume::WriterOptions options;
    options.fileName = outputFile_.c_str();
    writer_ = std::make_unique<aconeko::volume::VolumeSourceWriter>
    (
        MPI_COMM_WORLD,
        attributes_,
        staticSlab_,
        metadata_,
        options
    );
    Info<< type() << ' ' << name() << ": opened file=" << outputFile_
        << " cells="
        << globalGids_.size() << " gradients=" << emitGradients_ << nl;
}


void Foam::functionObjects::adiosVolumeSourceWrite::computeDynamicFields()
{
    const volVectorField& velocity =
        mesh_.lookupObject<volVectorField>(velocityFieldName_);
    const volSymmTensorField& meanProduct =
        mesh_.lookupObject<volSymmTensorField>(meanVelocityProductFieldName_);

    volScalarField cellWindow
    (
        IOobject
        (
            "aconekoCellWindow",
            time_.timeName(),
            mesh_,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        mesh_,
        dimensionedScalar("zero", dimless, 0.0),
        fvPatchFieldBase::calculatedType()
    );
    const vectorField& centers = mesh_.C().primitiveField();
    forAll(centers, celli)
    {
        cellWindow.primitiveFieldRef()[celli] =
            aconeko::volume::combinedWindowValue(regions_, toArray(centers[celli]));
    }
    const surfaceVectorField& faceCenters = mesh_.Cf();
    forAll(cellWindow.boundaryField(), patchi)
    {
        scalarField values(cellWindow.boundaryField()[patchi].size());
        forAll(values, facei)
        {
            values[facei] = aconeko::volume::combinedWindowValue
            (
                regions_,
                toArray(faceCenters.boundaryField()[patchi][facei])
            );
        }
        cellWindow.boundaryFieldRef()[patchi] == values;
    }

    surfaceScalarField faceWindow
    (
        IOobject
        (
            "aconekoFaceWindow",
            time_.timeName(),
            mesh_,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        mesh_,
        dimensionedScalar("zero", dimless, 0.0)
    );
    forAll(faceWindow.primitiveField(), facei)
    {
        faceWindow.primitiveFieldRef()[facei] =
            aconeko::volume::combinedWindowValue
            (
                regions_,
                toArray(faceCenters.primitiveField()[facei])
            );
    }
    forAll(faceWindow.boundaryField(), patchi)
    {
        forAll(faceWindow.boundaryField()[patchi], facei)
        {
            faceWindow.boundaryFieldRef()[patchi][facei] =
                aconeko::volume::combinedWindowValue
                (
                    regions_,
                    toArray(faceCenters.boundaryField()[patchi][facei])
                );
        }
    }

    volSymmTensorField tensor
    (
        IOobject
        (
            "aconekoLighthillTensor",
            time_.timeName(),
            mesh_,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        dimensionedScalar("rho0", dimDensity, rho0_)
       *(sqr(velocity) - meanProduct)
    );
    surfaceVectorField tensorFlux
    (
        IOobject
        (
            "aconekoWindowedTensorFlux",
            time_.timeName(),
            mesh_,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        faceWindow * fvc::dotInterpolate(mesh_.Sf(), tensor)
    );
    volVectorField h
    (
        IOobject
        (
            "aconekoLighthillH",
            time_.timeName(),
            mesh_,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        fvc::div(tensorFlux)
    );
    forAll(h.primitiveField(), celli)
    {
        if (cellWindow.primitiveField()[celli] == 0.0)
        {
            h.primitiveFieldRef()[celli] = vector::zero;
        }
    }

    surfaceScalarField supportFace(faceWindow);
    supportFace.rename("aconekoWindowSupportFace");
    forAll(supportFace.primitiveField(), facei)
    {
        supportFace.primitiveFieldRef()[facei] =
            faceWindow.primitiveField()[facei] == 0.0 ? 0.0 : 1.0;
    }
    forAll(supportFace.boundaryField(), patchi)
    {
        forAll(supportFace.boundaryField()[patchi], facei)
        {
            supportFace.boundaryFieldRef()[patchi][facei] =
                faceWindow.boundaryField()[patchi][facei] == 0.0 ? 0.0 : 1.0;
            if (supportFace.boundaryField()[patchi][facei] == 0.0)
            {
                h.boundaryFieldRef()[patchi][facei] = vector::zero;
            }
        }
    }
    surfaceScalarField hFlux
    (
        IOobject
        (
            "aconekoLighthillHFlux",
            time_.timeName(),
            mesh_,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        supportFace
       *(
            fvc::interpolate(h, "interpolate(aconekoLighthillH)")
          & mesh_.Sf()
        )
    );
    volScalarField source
    (
        IOobject
        (
            "aconekoLighthillSource",
            time_.timeName(),
            mesh_,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        fvc::div(hFlux)
    );
    forAll(source.primitiveField(), celli)
    {
        if (cellWindow.primitiveField()[celli] == 0.0)
        {
            source.primitiveFieldRef()[celli] = 0.0;
        }
    }

    std::unique_ptr<volVectorField> sourceGradient;
    std::unique_ptr<volVectorField> hXGradient;
    std::unique_ptr<volVectorField> hYGradient;
    std::unique_ptr<volVectorField> hZGradient;
    if (emitGradients_)
    {
        sourceGradient = std::make_unique<volVectorField>
        (
            IOobject
            (
                "aconekoSourceGradient",
                time_.timeName(),
                mesh_,
                IOobject::NO_READ,
                IOobject::NO_WRITE,
                false
            ),
            fvc::grad(source, gradientLookupName_)
        );
        tmp<volScalarField> hX = h.component(vector::X);
        tmp<volScalarField> hY = h.component(vector::Y);
        tmp<volScalarField> hZ = h.component(vector::Z);
        hXGradient = std::make_unique<volVectorField>
        (
            IOobject
            (
                "aconekoHXGradient",
                time_.timeName(),
                mesh_,
                IOobject::NO_READ,
                IOobject::NO_WRITE,
                false
            ),
            fvc::grad(hX(), gradientLookupName_)
        );
        hYGradient = std::make_unique<volVectorField>
        (
            IOobject
            (
                "aconekoHYGradient",
                time_.timeName(),
                mesh_,
                IOobject::NO_READ,
                IOobject::NO_WRITE,
                false
            ),
            fvc::grad(hY(), gradientLookupName_)
        );
        hZGradient = std::make_unique<volVectorField>
        (
            IOobject
            (
                "aconekoHZGradient",
                time_.timeName(),
                mesh_,
                IOobject::NO_READ,
                IOobject::NO_WRITE,
                false
            ),
            fvc::grad(hZ(), gradientLookupName_)
        );
    }

    const std::size_t componentCount = emitGradients_ ? 16 : 4;
    std::vector<double> local(componentCount * localCells_.size());
    for (std::size_t index = 0; index < localCells_.size(); ++index)
    {
        const label celli = localCells_[index];
        double* record = local.data() + componentCount * index;
        record[0] = double(source.primitiveField()[celli]);
        const vector hValue = h.primitiveField()[celli];
        record[1] = double(hValue.x());
        record[2] = double(hValue.y());
        record[3] = double(hValue.z());
        if (emitGradients_)
        {
            const std::array<vector, 4> gradients
            {{
                sourceGradient->primitiveField()[celli],
                hXGradient->primitiveField()[celli],
                hYGradient->primitiveField()[celli],
                hZGradient->primitiveField()[celli]
            }};
            for (std::size_t gradient = 0; gradient < gradients.size(); ++gradient)
            {
                record[4 + 3 * gradient] = double(gradients[gradient].x());
                record[5 + 3 * gradient] = double(gradients[gradient].y());
                record[6 + 3 * gradient] = double(gradients[gradient].z());
            }
        }
        for (std::size_t component = 0; component < componentCount; ++component)
        {
            if (!std::isfinite(record[component]))
            {
                FatalErrorInFunction
                    << "computed Lighthill field contains a non-finite value "
                    << "for element_gid " << localGids_[index]
                    << exit(FatalError);
            }
        }
    }
    const std::vector<double> routed = routeDoubles(local, componentCount);
    dynamicSlab_ = aconeko::volume::DynamicSlab{};
    dynamicSlab_.sequenceIndex = writeCount_;
    dynamicSlab_.producerStep = static_cast<std::int64_t>(time_.timeIndex());
    dynamicSlab_.time = double(time_.timeOutputValue());
    dynamicSlab_.sourceDt = double(sourceDt_);
    dynamicSlab_.source.resize(slabCount_);
    dynamicSlab_.h.resize(3 * slabCount_);
    dynamicSlab_.integralSource.resize(slabCount_);
    dynamicSlab_.integralH.resize(3 * slabCount_);
    dynamicSlab_.crc64.resize(slabCount_);
    if (emitGradients_)
    {
        dynamicSlab_.sourceGradient.resize(3 * slabCount_);
        dynamicSlab_.hXGradient.resize(3 * slabCount_);
        dynamicSlab_.hYGradient.resize(3 * slabCount_);
        dynamicSlab_.hZGradient.resize(3 * slabCount_);
    }
    for (std::size_t index = 0; index < slabCount_; ++index)
    {
        const double* record = routed.data() + componentCount * index;
        dynamicSlab_.source[index] = record[0];
        std::array<double, 3> hValue{{record[1], record[2], record[3]}};
        for (std::size_t component = 0; component < 3; ++component)
        {
            dynamicSlab_.h[3 * index + component] = hValue[component];
        }
        std::array<double, 3> sourceGradientValue{};
        std::array<std::array<double, 3>, 3> hGradientValues{};
        if (emitGradients_)
        {
            for (std::size_t component = 0; component < 3; ++component)
            {
                sourceGradientValue[component] = record[4 + component];
                dynamicSlab_.sourceGradient[3 * index + component] =
                    sourceGradientValue[component];
            }
            std::array<std::vector<double>*, 3> destinations
            {{
                &dynamicSlab_.hXGradient,
                &dynamicSlab_.hYGradient,
                &dynamicSlab_.hZGradient
            }};
            for (std::size_t hComponent = 0; hComponent < 3; ++hComponent)
            {
                for (std::size_t direction = 0; direction < 3; ++direction)
                {
                    const double value = record[7 + 3 * hComponent + direction];
                    hGradientValues[hComponent][direction] = value;
                    (*destinations[hComponent])[3 * index + direction] = value;
                }
            }
        }
        const double volume = staticSlab_.volume[index];
        dynamicSlab_.integralSource[index] = volume * record[0];
        std::array<double, 3> integralH{};
        for (std::size_t component = 0; component < 3; ++component)
        {
            integralH[component] = volume * hValue[component];
            dynamicSlab_.integralH[3 * index + component] = integralH[component];
        }
        dynamicSlab_.crc64[index] = aconeko::volume::lighthillElementCrc64
        (
            record[0],
            hValue,
            dynamicSlab_.integralSource[index],
            integralH,
            emitGradients_ ? &sourceGradientValue : nullptr,
            emitGradients_ ? &hGradientValues : nullptr
        );
    }

    std::array<double, 4> localMoments{};
    for (std::size_t index = 0; index < slabCount_; ++index)
    {
        localMoments[0] += dynamicSlab_.integralSource[index];
        localMoments[1] += dynamicSlab_.integralH[3 * index];
        localMoments[2] += dynamicSlab_.integralH[3 * index + 1];
        localMoments[3] += dynamicSlab_.integralH[3 * index + 2];
    }
    std::array<double, 4> globalMoments{};
    checkMpi
    (
        MPI_Allreduce
        (
            localMoments.data(),
            globalMoments.data(),
            static_cast<int>(globalMoments.size()),
            MPI_DOUBLE,
            MPI_SUM,
            MPI_COMM_WORLD
        ),
        "MPI_Allreduce(Lighthill conservative moments)"
    );
    if (rank_ == 0)
    {
        Info<< type() << ' ' << name()
            << ": volume integrals sequence=" << writeCount_
            << " source=" << globalMoments[0]
            << " h=(" << globalMoments[1] << ' ' << globalMoments[2]
            << ' ' << globalMoments[3] << ')' << nl;
    }
    dynamicReady_ = true;
    computedTimeIndex_ = time_.timeIndex();
}


void Foam::functionObjects::adiosVolumeSourceWrite::finalise
(
    const bool fromDestructor
)
{
    if (finalised_)
    {
        return;
    }
    if (writeCount_ != expectedDynamicSteps_)
    {
        if (fromDestructor)
        {
            WarningInFunction
                << "volume-source file ended after " << writeCount_
                << " of " << expectedDynamicSteps_
                << " dynamic steps without end marker" << nl;
            if (writer_)
            {
                writer_->abortClose();
            }
            finalised_ = true;
            return;
        }
        FatalErrorInFunction
            << "volume-source end needs exactly " << expectedDynamicSteps_
            << " dynamic steps, wrote " << writeCount_
            << exit(FatalError);
    }
    if (!dryRun_ && writer_)
    {
        writer_->closeWithEnd();
    }
    finalised_ = true;
    Info<< type() << ' ' << name() << ": finished, dynamic steps "
        << writeCount_ << nl;
}


Foam::functionObjects::adiosVolumeSourceWrite::adiosVolumeSourceWrite
(
    const word& name,
    const Time& runTime,
    const dictionary& dict
)
:
    fvMeshFunctionObject(name, runTime, dict),
    velocityFieldName_("U"),
    meanVelocityProductFieldName_("UPrime2Mean"),
    outputFile_("volume_source.bp"),
    rho0_(1.0),
    c0_(343.0),
    expectedDynamicSteps_(1),
    sourceDt_(1.0),
    timeOrigin_(0.0),
    fixedDtTolerance_(1.0e-13),
    emitGradients_(true),
    dryRun_(false),
    immutableDictionary_(),
    gradientLookupName_("grad(aconekoVolumeSource)"),
    gradientScheme_(),
    derivativeScheme_(),
    regions_(),
    localCells_(),
    localGids_(),
    localWindow_(),
    localRegionGids_(),
    globalGids_(),
    rank_(0),
    rankCount_(1),
    mpiCollectives_(false),
    slabOffset_(0),
    slabCount_(0),
    sendCellCounts_(),
    sendCellDisplacements_(),
    receiveCellCounts_(),
    receiveCellDisplacements_(),
    sendLocalIndices_(),
    receiveSlabIndices_(),
    attributes_(),
    staticSlab_(),
    metadata_(),
    writer_(),
    dynamicSlab_(),
    configured_(false),
    dynamicReady_(false),
    finalised_(false),
    computedTimeIndex_(-1),
    writtenTimeIndex_(-1),
    writeCount_(0)
{
    read(dict);
}


Foam::functionObjects::adiosVolumeSourceWrite::~adiosVolumeSourceWrite()
{
    try
    {
        finalise(true);
    }
    catch (...)
    {
    }
}


bool Foam::functionObjects::adiosVolumeSourceWrite::read
(
    const dictionary& dict
)
{
    fvMeshFunctionObject::read(dict);
    const string immutable = immutableDictionaryText(dict);
    if (configured_)
    {
        if (immutable != immutableDictionary_)
        {
            FatalIOErrorInFunction(dict)
                << "volume-source geometry, fields, schemes, cadence and IO "
                << "are fixed, only log may change"
                << exit(FatalIOError);
        }
        return true;
    }
    parseInitialDictionary(dict);
    initialiseMpi(dict);
    validateFields(dict);
    selectCells(dict);
    buildCanonicalLayout(dict);
    buildStaticData(dict);
    immutableDictionary_ = immutable;
    configured_ = true;
    initialiseWriter();
    return true;
}


bool Foam::functionObjects::adiosVolumeSourceWrite::execute()
{
    if (mesh_.moving() || mesh_.changing())
    {
        FatalErrorInFunction
            << "volume-source requires a static mesh"
            << exit(FatalError);
    }
    if (computedTimeIndex_ == time_.timeIndex())
    {
        return true;
    }
    if (writeCount_ >= expectedDynamicSteps_)
    {
        // All dynamic steps are written, end() closes the file
        return true;
    }
    computeDynamicFields();
    return true;
}


bool Foam::functionObjects::adiosVolumeSourceWrite::write()
{
    if (writtenTimeIndex_ == time_.timeIndex())
    {
        Info<< type() << ' ' << name() << ": repeated write skipped, timeIndex="
            << time_.timeIndex() << nl;
        return true;
    }
    if (writeCount_ >= expectedDynamicSteps_)
    {
        FatalErrorInFunction
            << "dynamic write requested after expectedDynamicSteps="
            << expectedDynamicSteps_ << exit(FatalError);
    }
    const double expectedTime = double(timeOrigin_)
      + static_cast<double>(writeCount_) * double(sourceDt_);
    const double actualTime = double(time_.timeOutputValue());
    const double scale = std::max
    ({1.0, std::abs(expectedTime), std::abs(double(sourceDt_))});
    if
    (
        std::abs(actualTime - expectedTime)
        > double(fixedDtTolerance_) * scale
    )
    {
        FatalErrorInFunction
            << "write time " << actualTime << " does not match "
            << "timeOrigin+sequence*sourceDt=" << expectedTime
            << exit(FatalError);
    }
    if (!dynamicReady_ || computedTimeIndex_ != time_.timeIndex())
    {
        execute();
    }
    if (!dryRun_)
    {
        writer_->write(dynamicSlab_);
    }
    ++writeCount_;
    writtenTimeIndex_ = time_.timeIndex();
    dynamicReady_ = false;
    Info<< type() << ' ' << name() << ": written sequence="
        << writeCount_ - 1 << " producerStep=" << time_.timeIndex()
        << " time=" << time_.timeOutputValue() << nl;
    return true;
}


bool Foam::functionObjects::adiosVolumeSourceWrite::end()
{
    finalise(false);
    return true;
}


void Foam::functionObjects::adiosVolumeSourceWrite::updateMesh
(
    const mapPolyMesh&
)
{
    FatalErrorInFunction
        << "updateMesh is unsupported, element_gid and the static geometry "
        << "are fixed"
        << exit(FatalError);
}


void Foam::functionObjects::adiosVolumeSourceWrite::movePoints
(
    const polyMesh&
)
{
    FatalErrorInFunction
        << "movePoints is unsupported, the centroids and volumes are fixed"
        << exit(FatalError);
}

// ************************************************************************* //
