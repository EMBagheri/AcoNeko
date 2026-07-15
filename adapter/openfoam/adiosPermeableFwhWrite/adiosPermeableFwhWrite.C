// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Eman Bagheri
/*---------------------------------------------------------------------------*\
    aconeko OpenFOAM permeable FW-H function object
\*---------------------------------------------------------------------------*/

#include "adiosPermeableFwhWrite.H"

#include "OStringStream.H"
#include "Pstream.H"
#include "PtrList.H"
#include "Time.H"
#include "UPstream.H"
#include "addToRunTimeSelectionTable.H"
#include "dimensionSets.H"
#include "interpolationCellPoint.H"
#include "labelVector.H"
#include "meshSearch.H"
#include "volFields.H"
#include "wordList.H"

#include "permeableContract.H"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace Foam
{
namespace functionObjects
{
    defineTypeNameAndDebug(adiosPermeableFwhWrite, 0);
    addToRunTimeSelectionTable
    (
        functionObject,
        adiosPermeableFwhWrite,
        dictionary
    );
}
}

namespace
{

using aconeko::permeable::BoxSpec;
using aconeko::permeable::SphereSpec;
using aconeko::permeable::SurfaceSetSpec;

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

std::int32_t boxOpenFaceBit(const Foam::word& face)
{
    if (face == "xMin")
    {
        return aconeko::permeable::boxFaceXMin;
    }
    if (face == "xMax")
    {
        return aconeko::permeable::boxFaceXMax;
    }
    if (face == "yMin")
    {
        return aconeko::permeable::boxFaceYMin;
    }
    if (face == "yMax")
    {
        return aconeko::permeable::boxFaceYMax;
    }
    if (face == "zMin")
    {
        return aconeko::permeable::boxFaceZMin;
    }
    if (face == "zMax")
    {
        return aconeko::permeable::boxFaceZMax;
    }
    return 0;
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
                << label << " contains unsupported entry '" << keyword
                << "'"
                << exit(Foam::FatalIOError);
        }
    }
}

std::int32_t readDictionaryInt32
(
    const Foam::dictionary& dict,
    const Foam::word& keyword,
    const char* qualifiedName,
    const bool positive
)
{
    const Foam::label value = dict.get<Foam::label>(keyword);
    const Foam::label lowerBound = positive ? 1 : 0;
    if
    (
        value < lowerBound
     || static_cast<std::uint64_t>(value)
        > static_cast<std::uint64_t>
          (std::numeric_limits<std::int32_t>::max())
    )
    {
        FatalIOErrorInFunction(dict)
            << qualifiedName << " must be "
            << (positive ? "a positive" : "a nonnegative")
            << " int32, got " << value
            << exit(Foam::FatalIOError);
    }
    return static_cast<std::int32_t>(value);
}

std::array<double, 3> toDoubleArray(const Foam::vector& value)
{
    return {double(value.x()), double(value.y()), double(value.z())};
}

aconeko_permeable_double_view view(const std::vector<double>& values)
{
    return
    {
        values.empty() ? nullptr : values.data(),
        static_cast<std::uint64_t>(values.size())
    };
}

bool closeEnough(const double left, const double right)
{
    const double scale = std::max({1.0, std::abs(left), std::abs(right)});
    return std::abs(left - right) <= 1.0e-12 * scale;
}

std::string mpiDiagnostic(const int code)
{
    std::array<char, MPI_MAX_ERROR_STRING> buffer{};
    int length = 0;
    if
    (
        MPI_Error_string(code, buffer.data(), &length) != MPI_SUCCESS
     || length <= 0
    )
    {
        return "MPI error code " + std::to_string(code);
    }
    return std::string(buffer.data(), static_cast<std::size_t>(length));
}

void checkMpi(const int code, const char* operation)
{
    if (code != MPI_SUCCESS)
    {
        FatalErrorInFunction
            << operation << " failed: " << mpiDiagnostic(code)
            << exit(Foam::FatalError);
    }
}

std::uint64_t fnv1a(const Foam::string& text)
{
    std::uint64_t result = UINT64_C(14695981039346656037);
    for (const char character : text)
    {
        result ^= static_cast<unsigned char>(character);
        result *= UINT64_C(1099511628211);
    }
    return result;
}

} // End anonymous namespace


void Foam::functionObjects::adiosPermeableFwhWrite::parseInitialDictionary
(
    const dictionary& dict
)
{
    static const std::set<std::string> topLevelKeys
    {
        "type", "libs", "enabled", "errors", "log", "useNamePrefix",
        "region", "timeStart", "timeEnd", "executeControl",
        "executeInterval", "writeControl", "writeInterval", "field",
        "velocityField", "densityField", "interpolation", "densityMode",
        "rhoRef", "pressureIsKinematic", "pressureReference", "ioName",
        "streamName", "engine", "dataTransport", "dryRun", "surfaces"
    };
    validateKeys(dict, topLevelKeys, "adiosPermeableFwhWrite dictionary");

    if (functionObject::postProcess)
    {
        FatalIOErrorInFunction(dict)
            << type() << " samples the running solver and cannot run in "
            << "post-processing mode"
            << exit(FatalIOError);
    }
    const word executeControl = dict.get<word>("executeControl");
    const label executeInterval = dict.get<label>("executeInterval");
    const word writeControl = dict.get<word>("writeControl");
    writeInterval_ = dict.get<label>("writeInterval");
    if (executeControl != "timeStep" || executeInterval != 1)
    {
        FatalIOErrorInFunction(dict)
            << "time derivatives need executeControl timeStep "
            << "and executeInterval 1, got executeControl "
            << executeControl << " and executeInterval " << executeInterval
            << exit(FatalIOError);
    }
    if (writeControl != "timeStep" || writeInterval_ < 1)
    {
        FatalIOErrorInFunction(dict)
            << "version 1 needs writeControl timeStep and a positive "
            << "integer writeInterval, got writeControl " << writeControl
            << " and writeInterval " << writeInterval_
            << exit(FatalIOError);
    }

    fieldName_ = dict.getOrDefault<word>("field", "p");
    velocityFieldName_ = dict.getOrDefault<word>("velocityField", "U");
    densityFieldName_ = dict.getOrDefault<word>("densityField", "rho");
    interpolationScheme_ =
        dict.getOrDefault<word>("interpolation", "cellPoint");
    if (interpolationScheme_ != "cellPoint")
    {
        FatalIOErrorInFunction(dict)
            << "interpolation must be "
            << "'cellPoint', got '"
            << interpolationScheme_ << "'"
            << exit(FatalIOError);
    }

    ioName_ = dict.getOrDefault<word>
    (
        "ioName",
        "permeable_fwh_insitu_io"
    );
    streamName_ = dict.getOrDefault<word>
    (
        "streamName",
        "PermeableFwhStream"
    );
    engineType_ = dict.getOrDefault<word>("engine", "sst");
    if (lowerCase(engineType_) != "sst")
    {
        FatalIOErrorInFunction(dict)
            << "engine must be 'sst' for version 1, got '"
            << engineType_ << "'"
            << exit(FatalIOError);
    }
    dataTransport_ =
        dict.getOrDefault<word>("dataTransport", word::null);
    dryRun_ = dict.getOrDefault<bool>("dryRun", false);

    rhoRef_ = dict.getOrDefault<scalar>("rhoRef", 1.0);
    pressureReference_ =
        dict.getOrDefault<scalar>("pressureReference", 0.0);
    if (!std::isfinite(double(rhoRef_)) || rhoRef_ <= 0)
    {
        FatalIOErrorInFunction(dict)
            << "rhoRef must be finite and positive, got " << rhoRef_
            << exit(FatalIOError);
    }
    if (!std::isfinite(double(pressureReference_)))
    {
        FatalIOErrorInFunction(dict)
            << "pressureReference must be finite, got " << pressureReference_
            << exit(FatalIOError);
    }
    pressureIsKinematic_ = -1;
    if (dict.found("pressureIsKinematic"))
    {
        pressureIsKinematic_ =
            dict.get<bool>("pressureIsKinematic") ? 1 : 0;
    }

    const word mode = dict.getOrDefault<word>("densityMode", "auto");
    const std::string lowerMode = lowerCase(mode);
    if (lowerMode == "auto")
    {
        requestedDensityMode_ = densityMode::autoDetect;
    }
    else if (lowerMode == "incompressible")
    {
        requestedDensityMode_ = densityMode::incompressible;
    }
    else if (lowerMode == "compressible")
    {
        requestedDensityMode_ = densityMode::compressible;
    }
    else
    {
        FatalIOErrorInFunction(dict)
            << "densityMode must be auto, incompressible or compressible, "
            << "got '" << mode << "'"
            << exit(FatalIOError);
    }

    const dictionary* surfacesPtr =
        dict.findDict("surfaces", keyType::LITERAL);
    if (surfacesPtr == nullptr)
    {
        FatalIOErrorInFunction(dict)
            << "surfaces must be a dictionary containing a sphere and/or "
            << "a boxes list"
            << exit(FatalIOError);
    }
    const dictionary& surfaces = *surfacesPtr;
    validateKeys(surfaces, {"sphere", "boxes"}, "surfaces dictionary");

    surfaceSpecification_ = SurfaceSetSpec{};
    if (surfaces.found("sphere", keyType::LITERAL))
    {
        const dictionary* spherePtr =
            surfaces.findDict("sphere", keyType::LITERAL);
        if (spherePtr == nullptr)
        {
            FatalIOErrorInFunction(surfaces)
                << "surfaces.sphere must be a dictionary"
                << exit(FatalIOError);
        }
        const dictionary& sphereDict = *spherePtr;
        validateKeys
        (
            sphereDict,
            {"surfaceId", "center", "radius", "nPoints"},
            "surfaces.sphere"
        );
        SphereSpec sphere;
        sphere.surfaceId = ::readDictionaryInt32
        (
            sphereDict,
            "surfaceId",
            "sphere.surfaceId",
            false
        );
        sphere.center = ::toDoubleArray(sphereDict.get<vector>("center"));
        sphere.radius = double(sphereDict.get<scalar>("radius"));
        sphere.nPoints = ::readDictionaryInt32
        (
            sphereDict,
            "nPoints",
            "sphere.nPoints",
            true
        );
        surfaceSpecification_.sphere = sphere;
    }

    if (surfaces.found("boxes", keyType::LITERAL))
    {
        PtrList<dictionary> boxes(surfaces.lookup("boxes"));
        if (boxes.size() > 3)
        {
            FatalIOErrorInFunction(surfaces)
                << "surfaces.boxes may contain at most three boxes, got "
                << boxes.size()
                << exit(FatalIOError);
        }
        surfaceSpecification_.boxes.reserve
        (
            static_cast<std::size_t>(boxes.size())
        );
        forAll(boxes, boxIndex)
        {
            const dictionary& boxDict = boxes[boxIndex];
            validateKeys
            (
                boxDict,
                {
                    "surfaceId", "minCorner", "maxCorner", "nCells",
                    "quadrature", "openFaces"
                },
                "surfaces.boxes entry"
            );
            BoxSpec box;
            box.surfaceId = ::readDictionaryInt32
            (
                boxDict,
                "surfaceId",
                "box.surfaceId",
                false
            );
            box.minCorner =
                ::toDoubleArray(boxDict.get<vector>("minCorner"));
            box.maxCorner =
                ::toDoubleArray(boxDict.get<vector>("maxCorner"));
            const labelVector nCells = boxDict.get<labelVector>("nCells");
            for (direction axis = 0; axis < vector::nComponents; ++axis)
            {
                const label count = nCells[axis];
                if
                (
                    count < 1
                 || static_cast<std::uint64_t>(count)
                    > static_cast<std::uint64_t>
                      (std::numeric_limits<std::int32_t>::max())
                )
                {
                    FatalIOErrorInFunction(boxDict)
                        << "boxes[" << boxIndex
                        << "].nCells must contain exactly three positive "
                        << "int32 values, got " << nCells
                        << exit(FatalIOError);
                }
                box.nCells[axis] = static_cast<std::int32_t>(count);
            }
            const word quadrature = boxDict.get<word>("quadrature");
            if (quadrature != "cellCenteredMidpoint")
            {
                FatalIOErrorInFunction(boxDict)
                    << "boxes[" << boxIndex << "].quadrature must be "
                    << "'cellCenteredMidpoint', got '" << quadrature << "'"
                    << exit(FatalIOError);
            }
            box.quadrature = aconeko::permeable::cellCenteredMidpoint;
            if (boxDict.found("openFaces", keyType::LITERAL))
            {
                const wordList openFaces = boxDict.get<wordList>("openFaces");
                std::set<std::string> seenFaces;
                for (const word& face : openFaces)
                {
                    const std::int32_t bit = ::boxOpenFaceBit(face);
                    if (bit == 0)
                    {
                        FatalIOErrorInFunction(boxDict)
                            << "boxes[" << boxIndex << "].openFaces entry '"
                            << face << "' must be one of "
                            << "(xMin xMax yMin yMax zMin zMax)"
                            << exit(FatalIOError);
                    }
                    if (!seenFaces.insert(face.c_str()).second)
                    {
                        FatalIOErrorInFunction(boxDict)
                            << "boxes[" << boxIndex
                            << "].openFaces contains duplicate entry '"
                            << face << "'"
                            << exit(FatalIOError);
                    }
                    box.openFaces |= bit;
                }
            }
            surfaceSpecification_.boxes.push_back(std::move(box));
        }
    }

    try
    {
        geometry_ =
            aconeko::permeable::buildSurfaceGeometry(surfaceSpecification_);
    }
    catch (const std::exception& error)
    {
        FatalIOErrorInFunction(dict)
            << "invalid permeable surface specification: " << error.what()
            << exit(FatalIOError);
    }
}


void Foam::functionObjects::adiosPermeableFwhWrite::initialiseCollectiveLayout
(
    const dictionary& dict,
    const string& immutableDictionary
)
{
    writerRank_ = 0;
    writerRankCount_ = 1;
    mpiCollectives_ = false;

    const double initialSampleDt = double(time_.deltaTValue());
    const double initialCadence =
        initialSampleDt * static_cast<double>(writeInterval_);
    if (!UPstream::parRun())
    {
        if
        (
            !std::isfinite(initialSampleDt)
         || initialSampleDt <= 0.0
         || !std::isfinite(initialCadence)
         || initialCadence <= 0.0
        )
        {
            FatalIOErrorInFunction(dict)
                << "initial sample_dt and write cadence must be finite "
                << "and positive, got sample_dt=" << initialSampleDt
                << " and cadence=" << initialCadence
                << exit(FatalIOError);
        }
        return;
    }

    int mpiInitialised = 0;
    int mpiFinalised = 0;
    checkMpi(MPI_Initialized(&mpiInitialised), "MPI_Initialized(owner map)");
    checkMpi(MPI_Finalized(&mpiFinalised), "MPI_Finalized(owner map)");
    if (mpiInitialised == 0 || mpiFinalised != 0)
    {
        FatalIOErrorInFunction(dict)
            << "decomposed owner-map construction requires initialized, "
            << "non-finalized MPI"
            << exit(FatalIOError);
    }

    int mpiRank = -1;
    int mpiSize = 0;
    checkMpi(MPI_Comm_rank(MPI_COMM_WORLD, &mpiRank), "MPI_Comm_rank(owner map)");
    checkMpi(MPI_Comm_size(MPI_COMM_WORLD, &mpiSize), "MPI_Comm_size(owner map)");

    const bool singleWorld =
        UPstream::allWorlds().size() <= 1
     && UPstream::sameProcs(UPstream::worldComm, UPstream::commGlobal());
    const bool matchingLayout =
        UPstream::nProcs(UPstream::worldComm) == mpiSize
     && UPstream::myProcNo(UPstream::worldComm) == mpiRank;
    if (!singleWorld || !matchingLayout)
    {
        FatalIOErrorInFunction(dict)
            << "version 1 needs one OpenFOAM world whose ranks match "
            << "MPI_COMM_WORLD, multi-world runs are unsupported"
            << exit(FatalIOError);
    }

    writerRank_ = mpiRank;
    writerRankCount_ = mpiSize;
    mpiCollectives_ = mpiSize > 1;

    const int localTimingValid =
    (
        std::isfinite(initialSampleDt)
     && initialSampleDt > 0.0
     && std::isfinite(initialCadence)
     && initialCadence > 0.0
    ) ? 1 : 0;
    int allTimingValid = 0;
    checkMpi
    (
        MPI_Allreduce
        (
            &localTimingValid,
            &allTimingValid,
            1,
            MPI_INT,
            MPI_MIN,
            MPI_COMM_WORLD
        ),
        "MPI_Allreduce(initial timing validity)"
    );
    if (allTimingValid == 0)
    {
        Pout<< type() << ' ' << name()
            << ": stopping on an invalid initial sample_dt or cadence" << nl;
        FatalIOErrorInFunction(dict)
            << "initial sample_dt and write cadence must be finite and "
            << "positive on every rank"
            << exit(FatalIOError);
    }

    const std::array<double, 2> localTiming
    {
        initialSampleDt,
        initialCadence
    };
    std::array<double, 2> minimumTiming{};
    std::array<double, 2> maximumTiming{};
    checkMpi
    (
        MPI_Allreduce
        (
            localTiming.data(),
            minimumTiming.data(),
            static_cast<int>(localTiming.size()),
            MPI_DOUBLE,
            MPI_MIN,
            MPI_COMM_WORLD
        ),
        "MPI_Allreduce(initial timing minimum)"
    );
    checkMpi
    (
        MPI_Allreduce
        (
            localTiming.data(),
            maximumTiming.data(),
            static_cast<int>(localTiming.size()),
            MPI_DOUBLE,
            MPI_MAX,
            MPI_COMM_WORLD
        ),
        "MPI_Allreduce(initial timing maximum)"
    );

    int minimumWriteInterval = 0;
    int maximumWriteInterval = 0;
    const int localWriteInterval = int(writeInterval_);
    checkMpi
    (
        MPI_Allreduce
        (
            &localWriteInterval,
            &minimumWriteInterval,
            1,
            MPI_INT,
            MPI_MIN,
            MPI_COMM_WORLD
        ),
        "MPI_Allreduce(write cadence minimum)"
    );
    checkMpi
    (
        MPI_Allreduce
        (
            &localWriteInterval,
            &maximumWriteInterval,
            1,
            MPI_INT,
            MPI_MAX,
            MPI_COMM_WORLD
        ),
        "MPI_Allreduce(write cadence maximum)"
    );
    if
    (
        minimumTiming != maximumTiming
     || minimumWriteInterval != maximumWriteInterval
    )
    {
        Pout<< type() << ' ' << name()
            << ": stopping, sample_dt or cadence differ between ranks" << nl;
        FatalIOErrorInFunction(dict)
            << "sample_dt/cadence mismatch across writer ranks: sample_dt "
            << "range [" << minimumTiming[0] << ',' << maximumTiming[0]
            << "], cadence range [" << minimumTiming[1] << ','
            << maximumTiming[1] << "], writeInterval range ["
            << minimumWriteInterval << ',' << maximumWriteInterval << ']'
            << exit(FatalIOError);
    }

    const std::uint64_t localPointCount = geometry_.x.size();
    const std::uint64_t localSurfaceCount = geometry_.surfaceIds.size();
    const std::array<std::uint64_t, 2> localCounts
    {
        localPointCount,
        localSurfaceCount
    };
    std::array<std::uint64_t, 2> minimumCounts{};
    std::array<std::uint64_t, 2> maximumCounts{};
    checkMpi
    (
        MPI_Allreduce
        (
            localCounts.data(),
            minimumCounts.data(),
            static_cast<int>(localCounts.size()),
            MPI_UINT64_T,
            MPI_MIN,
            MPI_COMM_WORLD
        ),
        "MPI_Allreduce(surface count minimum)"
    );
    checkMpi
    (
        MPI_Allreduce
        (
            localCounts.data(),
            maximumCounts.data(),
            static_cast<int>(localCounts.size()),
            MPI_UINT64_T,
            MPI_MAX,
            MPI_COMM_WORLD
        ),
        "MPI_Allreduce(surface count maximum)"
    );

    const std::uint64_t localDictionaryHash = fnv1a(immutableDictionary);
    std::uint64_t minimumDictionaryHash = 0;
    std::uint64_t maximumDictionaryHash = 0;
    checkMpi
    (
        MPI_Allreduce
        (
            &localDictionaryHash,
            &minimumDictionaryHash,
            1,
            MPI_UINT64_T,
            MPI_MIN,
            MPI_COMM_WORLD
        ),
        "MPI_Allreduce(dictionary hash minimum)"
    );
    checkMpi
    (
        MPI_Allreduce
        (
            &localDictionaryHash,
            &maximumDictionaryHash,
            1,
            MPI_UINT64_T,
            MPI_MAX,
            MPI_COMM_WORLD
        ),
        "MPI_Allreduce(dictionary hash maximum)"
    );
    if
    (
        minimumCounts != maximumCounts
     || minimumDictionaryHash != maximumDictionaryHash
    )
    {
        Pout<< type() << ' ' << name()
            << ": stopping, surfaces or settings differ between ranks"
            << nl;
        FatalIOErrorInFunction(dict)
            << "surface geometry or function object settings "
            << "differ between ranks"
            << exit(FatalIOError);
    }
}


void Foam::functionObjects::adiosPermeableFwhWrite::resolveFieldPolicy
(
    const dictionary& dict
)
{
    if (!mesh_.foundObject<volScalarField>(fieldName_))
    {
        FatalIOErrorInFunction(dict)
            << "pressure field '" << fieldName_
            << "' is not registered as a volScalarField"
            << exit(FatalIOError);
    }
    if (!mesh_.foundObject<volVectorField>(velocityFieldName_))
    {
        FatalIOErrorInFunction(dict)
            << "velocity field '" << velocityFieldName_
            << "' is not registered as a volVectorField"
            << exit(FatalIOError);
    }

    const volScalarField& pressure =
        mesh_.lookupObject<volScalarField>(fieldName_);
    const volVectorField& velocity =
        mesh_.lookupObject<volVectorField>(velocityFieldName_);
    if (velocity.dimensions() != dimVelocity)
    {
        FatalIOErrorInFunction(dict)
            << "velocity field '" << velocityFieldName_ << "' has dimensions "
            << velocity.dimensions() << ", expected " << dimVelocity
            << exit(FatalIOError);
    }

    if (pressureIsKinematic_ >= 0)
    {
        pressureKinematic_ = pressureIsKinematic_ == 1;
    }
    else if (pressure.dimensions() == dimPressure)
    {
        pressureKinematic_ = false;
    }
    else if (pressure.dimensions() == sqr(dimVelocity))
    {
        pressureKinematic_ = true;
    }
    else
    {
        FatalIOErrorInFunction(dict)
            << "cannot tell if field '"
            << fieldName_ << "' with dimensions " << pressure.dimensions()
            << " is kinematic, set pressureIsKinematic"
            << exit(FatalIOError);
    }
    pressureScale_ = pressureKinematic_ ? rhoRef_ : scalar(1);
    if (!pressureKinematic_ && rhoRef_ != scalar(1))
    {
        WarningInFunction
            << "rhoRef=" << rhoRef_ << " is ignored because field '"
            << fieldName_ << "' is already physical pressure" << nl;
    }

    const bool densityAvailable =
        mesh_.foundObject<volScalarField>(densityFieldName_);
    if (requestedDensityMode_ == densityMode::incompressible)
    {
        compressible_ = false;
    }
    else if (requestedDensityMode_ == densityMode::compressible)
    {
        compressible_ = true;
    }
    else if (pressureKinematic_ && !densityAvailable)
    {
        compressible_ = false;
    }
    else if (!pressureKinematic_ && densityAvailable)
    {
        compressible_ = true;
    }
    else
    {
        FatalIOErrorInFunction(dict)
            << "densityMode auto is ambiguous for "
            << (pressureKinematic_ ? "kinematic" : "physical")
            << " pressure with density field '" << densityFieldName_ << "' "
            << (densityAvailable ? "present" : "absent")
            << ", set densityMode"
            << exit(FatalIOError);
    }

    if (compressible_)
    {
        if (!densityAvailable)
        {
            FatalIOErrorInFunction(dict)
                << "densityMode compressible requires volScalarField '"
                << densityFieldName_ << "'"
                << exit(FatalIOError);
        }
        const volScalarField& density =
            mesh_.lookupObject<volScalarField>(densityFieldName_);
        if (density.dimensions() != dimDensity)
        {
            FatalIOErrorInFunction(dict)
                << "density field '" << densityFieldName_ << "' has dimensions "
                << density.dimensions() << ", expected " << dimDensity
                << exit(FatalIOError);
        }
    }

    Info<< type() << ' ' << name() << ": pressure="
        << (pressureKinematic_ ? "kinematic" : "physical")
        << " pressureScale=" << pressureScale_
        << " pressureReference=" << pressureReference_
        << " densityPolicy="
        << (compressible_ ? aconeko::permeable::compressibleDensityPolicy
                          : aconeko::permeable::incompressibleDensityPolicy)
        << nl;
}


void Foam::functionObjects::adiosPermeableFwhWrite::buildAndLocateSurfaces
(
    const dictionary& dict
)
{
    const std::size_t count = geometry_.x.size();
    if
    (
        count > static_cast<std::size_t>
        (std::numeric_limits<label>::max())
    )
    {
        FatalIOErrorInFunction(dict)
            << "surface point count " << count
            << " exceeds the OpenFOAM label range"
            << exit(FatalIOError);
    }

    labelList localCells(static_cast<label>(count), -1);
    std::vector<int> localOwnerCandidates(count, writerRankCount_);
    std::vector<int> localFoundCounts(count, 0);
    meshSearch search(mesh_);
    for (std::size_t pointIndex = 0; pointIndex < count; ++pointIndex)
    {
        const point location
        (
            geometry_.x[pointIndex],
            geometry_.y[pointIndex],
            geometry_.z[pointIndex]
        );
        const label celli = search.findCell(location);
        localCells[static_cast<label>(pointIndex)] = celli;
        localOwnerCandidates[pointIndex] =
            aconeko::openfoam::localOwnerCandidate
            (
                static_cast<long long>(celli),
                writerRank_,
                writerRankCount_
            );
        localFoundCounts[pointIndex] = celli >= 0 ? 1 : 0;
    }

    ownerRanks_.resize(count);
    std::vector<int> foundCounts(count);
    if (mpiCollectives_)
    {
        const int mpiCount = static_cast<int>(count);
        checkMpi
        (
            MPI_Allreduce
            (
                localOwnerCandidates.data(),
                ownerRanks_.data(),
                mpiCount,
                MPI_INT,
                MPI_MIN,
                MPI_COMM_WORLD
            ),
            "MPI_Allreduce(lowest point owner)"
        );
        checkMpi
        (
            MPI_Allreduce
            (
                localFoundCounts.data(),
                foundCounts.data(),
                mpiCount,
                MPI_INT,
                MPI_SUM,
                MPI_COMM_WORLD
            ),
            "MPI_Allreduce(point found counts)"
        );
    }
    else
    {
        ownerRanks_ = localOwnerCandidates;
        foundCounts = localFoundCounts;
    }

    std::size_t firstUnlocated = count;
    std::size_t ambiguityCount = 0;
    for (std::size_t pointIndex = 0; pointIndex < count; ++pointIndex)
    {
        if (ownerRanks_[pointIndex] == writerRankCount_)
        {
            firstUnlocated = std::min(firstUnlocated, pointIndex);
        }
        if (foundCounts[pointIndex] > 1)
        {
            ++ambiguityCount;
        }
    }
    if (firstUnlocated != count)
    {
        const point location
        (
            geometry_.x[firstUnlocated],
            geometry_.y[firstUnlocated],
            geometry_.z[firstUnlocated]
        );
        OStringStream diagnostic;
        diagnostic
            << "permeable surface point index "
            << firstUnlocated << ", coordinates " << location
            << ", surface id " << geometry_.pointSurfaceId[firstUnlocated]
            << " lies in no "
            << "mesh cell of any rank";
        const string message = diagnostic.str();
        Pout<< type() << ' ' << name() << ": stopping, "
            << message << endl;
        if (mpiCollectives_)
        {
            checkMpi
            (
                MPI_Barrier(MPI_COMM_WORLD),
                "MPI_Barrier(unlocated point diagnostic)"
            );
        }
        FatalErrorInFunction << message << exit(FatalError);
    }

    try
    {
        exchangePlan_ = aconeko::openfoam::buildExchangePlan
        (
            ownerRanks_,
            writerRank_,
            writerRankCount_
        );
    }
    catch (const std::exception& error)
    {
        FatalIOErrorInFunction(dict)
            << "failed to build owner-to-writer exchange plan: "
            << error.what() << exit(FatalIOError);
    }

    cellLabels_.setSize
    (
        static_cast<label>(exchangePlan_.ownedGlobalIndices.size())
    );
    interpolationWeights_.clear();
    interpolationWeights_.reserve(exchangePlan_.ownedGlobalIndices.size());
    for (std::size_t ownedIndex = 0;
         ownedIndex < exchangePlan_.ownedGlobalIndices.size();
         ++ownedIndex)
    {
        const std::size_t pointIndex =
            exchangePlan_.ownedGlobalIndices[ownedIndex];
        const label celli = localCells[static_cast<label>(pointIndex)];
        if (celli < 0)
        {
            FatalErrorInFunction
                << "owner rank " << writerRank_
                << " of point index " << pointIndex
                << " has no valid cached cell"
                << exit(FatalError);
        }
        const point location
        (
            geometry_.x[pointIndex],
            geometry_.y[pointIndex],
            geometry_.z[pointIndex]
        );
        cellLabels_[static_cast<label>(ownedIndex)] = celli;
        interpolationWeights_.emplace_back(mesh_, location, celli);
    }

    validateOwnershipAndBuildExchange(dict);

    if (ambiguityCount != 0 && writerRank_ == 0)
    {
        Info<< type() << ' ' << name()
            << ": points found on several ranks: " << ambiguityCount
            << ", owned by the lowest rank" << nl;
    }

    Pout<< type() << ' ' << name()
        << ": located points=" << count
        << " findCalls=" << count
        << " cachedCells=" << cellLabels_.size()
        << " cachedWeights=" << interpolationWeights_.size()
        << " ownerRank=" << writerRank_
        << " writerOffset=" << exchangePlan_.slabOffset
        << " writerCount=" << exchangePlan_.slabCount << nl;
}


void Foam::functionObjects::adiosPermeableFwhWrite::
validateOwnershipAndBuildExchange
(
    const dictionary& dict
)
{
    const std::size_t surfaceCount = geometry_.surfaceIds.size();
    std::vector<std::uint64_t> localSurfaceOwned(surfaceCount, 0);
    for (std::size_t surface = 0; surface < surfaceCount; ++surface)
    {
        const std::size_t begin = static_cast<std::size_t>
        (
            geometry_.surfaceOffsets[surface]
        );
        const std::size_t end = static_cast<std::size_t>
        (
            geometry_.surfaceOffsets[surface + 1]
        );
        for (std::size_t pointIndex = begin; pointIndex < end; ++pointIndex)
        {
            if (ownerRanks_[pointIndex] == writerRank_)
            {
                ++localSurfaceOwned[surface];
            }
        }
    }

    std::vector<std::uint64_t> globalSurfaceOwned(surfaceCount, 0);
    std::uint64_t localOwned = exchangePlan_.ownedGlobalIndices.size();
    std::uint64_t globalOwned = localOwned;
    if (mpiCollectives_)
    {
        checkMpi
        (
            MPI_Allreduce
            (
                localSurfaceOwned.data(),
                globalSurfaceOwned.data(),
                static_cast<int>(surfaceCount),
                MPI_UINT64_T,
                MPI_SUM,
                MPI_COMM_WORLD
            ),
            "MPI_Allreduce(per-surface ownership totals)"
        );
        checkMpi
        (
            MPI_Allreduce
            (
                &localOwned,
                &globalOwned,
                1,
                MPI_UINT64_T,
                MPI_SUM,
                MPI_COMM_WORLD
            ),
            "MPI_Allreduce(total ownership)"
        );
    }
    else
    {
        globalSurfaceOwned = localSurfaceOwned;
    }

    std::size_t mismatchedSurface = surfaceCount;
    for (std::size_t surface = 0; surface < surfaceCount; ++surface)
    {
        const std::uint64_t expected = static_cast<std::uint64_t>
        (
            geometry_.surfaceOffsets[surface + 1]
          - geometry_.surfaceOffsets[surface]
        );
        if (globalSurfaceOwned[surface] != expected)
        {
            mismatchedSurface = std::min(mismatchedSurface, surface);
        }
    }
    if
    (
        globalOwned != static_cast<std::uint64_t>(geometry_.x.size())
     || mismatchedSurface != surfaceCount
    )
    {
        Pout<< type() << ' ' << name()
            << ": stopping, owned points do not cover the surfaces"
            << nl;
        if (mismatchedSurface != surfaceCount)
        {
            FatalIOErrorInFunction(dict)
                << "owner map count mismatch: total owned="
                << globalOwned << ", surface points=" << geometry_.x.size()
                << ", first mismatched surface id="
                << geometry_.surfaceIds[mismatchedSurface]
                << exit(FatalIOError);
        }
        FatalIOErrorInFunction(dict)
            << "owner map count mismatch: total owned="
            << globalOwned << ", surface points=" << geometry_.x.size()
            << exit(FatalIOError);
    }

    const std::array<std::uint64_t, 2> localSlab
    {
        static_cast<std::uint64_t>(exchangePlan_.slabOffset),
        static_cast<std::uint64_t>(exchangePlan_.slabCount)
    };
    std::vector<std::uint64_t> allSlabs
    (
        2 * static_cast<std::size_t>(writerRankCount_)
    );
    if (mpiCollectives_)
    {
        checkMpi
        (
            MPI_Allgather
            (
                localSlab.data(),
                static_cast<int>(localSlab.size()),
                MPI_UINT64_T,
                allSlabs.data(),
                static_cast<int>(localSlab.size()),
                MPI_UINT64_T,
                MPI_COMM_WORLD
            ),
            "MPI_Allgather(writer slabs)"
        );
    }
    else
    {
        allSlabs[0] = localSlab[0];
        allSlabs[1] = localSlab[1];
    }

    bool validPartition = true;
    std::uint64_t previousStop = 0;
    for (int rank = 0; rank < writerRankCount_; ++rank)
    {
        const std::size_t pair = 2 * static_cast<std::size_t>(rank);
        const std::uint64_t offset = allSlabs[pair];
        const std::uint64_t count = allSlabs[pair + 1];
        const std::uint64_t expectedStart =
            aconeko::openfoam::floorBoundary
            (
                geometry_.x.size(),
                rank,
                writerRankCount_
            );
        const std::uint64_t expectedStop =
            aconeko::openfoam::floorBoundary
            (
                geometry_.x.size(),
                rank + 1,
                writerRankCount_
            );
        validPartition = validPartition
          && offset == previousStop
          && offset == expectedStart
          && count == expectedStop - expectedStart;
        previousStop = offset + count;
    }
    validPartition = validPartition
      && previousStop == static_cast<std::uint64_t>(geometry_.x.size());
    if (!validPartition)
    {
        Pout<< type() << ' ' << name()
            << ": stopping, writer slabs do not partition the global range"
            << nl;
        FatalIOErrorInFunction(dict)
            << "writer slab offsets/counts do not form the required contiguous "
            << "floor-boundary partition of [0," << geometry_.x.size() << ')'
            << exit(FatalIOError);
    }

    std::vector<int> actualReceiveCounts
    (
        static_cast<std::size_t>(writerRankCount_),
        0
    );
    if (mpiCollectives_)
    {
        checkMpi
        (
            MPI_Alltoall
            (
                exchangePlan_.sendPointCounts.data(),
                1,
                MPI_INT,
                actualReceiveCounts.data(),
                1,
                MPI_INT,
                MPI_COMM_WORLD
            ),
            "MPI_Alltoall(exchange-plan counts)"
        );
    }
    else
    {
        actualReceiveCounts = exchangePlan_.sendPointCounts;
    }
    int localPlanMismatch =
        actualReceiveCounts == exchangePlan_.receivePointCounts ? 0 : 1;
    int anyPlanMismatch = localPlanMismatch;
    if (mpiCollectives_)
    {
        checkMpi
        (
            MPI_Allreduce
            (
                &localPlanMismatch,
                &anyPlanMismatch,
                1,
                MPI_INT,
                MPI_MAX,
                MPI_COMM_WORLD
            ),
            "MPI_Allreduce(exchange-plan consistency)"
        );
    }
    if (anyPlanMismatch != 0)
    {
        Pout<< type() << ' ' << name()
            << ": stopping, exchange counts differ between ranks" << nl;
        FatalIOErrorInFunction(dict)
            << "cached owner-to-writer exchange send/receive counts disagree "
            << "across ranks" << exit(FatalIOError);
    }

    const int componentCount = static_cast<int>
    (
        aconeko::openfoam::sampledComponentCount
    );
    const int maximumPointEntry =
        std::numeric_limits<int>::max() / componentCount;
    int localOverflow = 0;
    for (int rank = 0; rank < writerRankCount_; ++rank)
    {
        const std::size_t index = static_cast<std::size_t>(rank);
        if
        (
            exchangePlan_.sendPointCounts[index] > maximumPointEntry
         || exchangePlan_.sendPointDisplacements[index] > maximumPointEntry
         || exchangePlan_.receivePointCounts[index] > maximumPointEntry
         || exchangePlan_.receivePointDisplacements[index] > maximumPointEntry
        )
        {
            localOverflow = 1;
        }
    }
    int anyOverflow = localOverflow;
    if (mpiCollectives_)
    {
        checkMpi
        (
            MPI_Allreduce
            (
                &localOverflow,
                &anyOverflow,
                1,
                MPI_INT,
                MPI_MAX,
                MPI_COMM_WORLD
            ),
            "MPI_Allreduce(exchange-plan MPI count range)"
        );
    }
    if (anyOverflow != 0)
    {
        FatalIOErrorInFunction(dict)
            << "owner-to-writer exchange exceeds MPI_Alltoallv int count range"
            << exit(FatalIOError);
    }

    sendValueCounts_.resize(static_cast<std::size_t>(writerRankCount_));
    sendValueDisplacements_.resize
    (
        static_cast<std::size_t>(writerRankCount_)
    );
    receiveValueCounts_.resize(static_cast<std::size_t>(writerRankCount_));
    receiveValueDisplacements_.resize
    (
        static_cast<std::size_t>(writerRankCount_)
    );
    for (int rank = 0; rank < writerRankCount_; ++rank)
    {
        const std::size_t index = static_cast<std::size_t>(rank);
        sendValueCounts_[index] =
            componentCount * exchangePlan_.sendPointCounts[index];
        sendValueDisplacements_[index] =
            componentCount * exchangePlan_.sendPointDisplacements[index];
        receiveValueCounts_[index] =
            componentCount * exchangePlan_.receivePointCounts[index];
        receiveValueDisplacements_[index] =
            componentCount * exchangePlan_.receivePointDisplacements[index];
    }
}


void Foam::functionObjects::adiosPermeableFwhWrite::initialiseStorage()
{
    const std::size_t count = exchangePlan_.slabCount;
    p_.assign(count, 0.0);
    ux_.assign(count, 0.0);
    uy_.assign(count, 0.0);
    uz_.assign(count, 0.0);
    rho_.assign(count, 0.0);

    previousP_.assign(count, 0.0);
    previousUx_.assign(count, 0.0);
    previousUy_.assign(count, 0.0);
    previousUz_.assign(count, 0.0);
    previousRho_.assign(count, 0.0);

    pDot_.assign(count, 0.0);
    uDotx_.assign(count, 0.0);
    uDoty_.assign(count, 0.0);
    uDotz_.assign(count, 0.0);
    rhoDot_.assign(count, 0.0);

    const std::size_t componentCount =
        aconeko::openfoam::sampledComponentCount;
    ownerSampleRecords_.assign
    (
        componentCount * exchangePlan_.ownedGlobalIndices.size(),
        0.0
    );
    exchangeSendRecords_.assign
    (
        componentCount * exchangePlan_.sendOwnedIndices.size(),
        0.0
    );
    exchangeReceiveRecords_.assign(componentCount * count, 0.0);
    assembledRecords_.assign(componentCount * count, 0.0);
}


void Foam::functionObjects::adiosPermeableFwhWrite::initialiseWriter()
{
    if (dryRun_)
    {
        Info<< type() << ' ' << name()
            << ": dry run, no SST stream is opened, "
            << "the samples are still exchanged"
            << nl;
        return;
    }

    int mpiInitialised = 0;
    MPI_Initialized(&mpiInitialised);
    if (!mpiInitialised && !UPstream::initNull())
    {
        FatalErrorInFunction
            << "failed to initialize MPI for the serial permeable writer"
            << exit(FatalError);
    }

    const char* densityPolicy =
        compressible_
      ? aconeko::permeable::compressibleDensityPolicy
      : aconeko::permeable::incompressibleDensityPolicy;
    const aconeko_permeable_contract contract =
        aconeko::permeable::makeContractView
        (
            geometry_,
            densityPolicy,
            double(pressureReference_)
        );
    const aconeko_permeable_static_slab staticSlab =
        aconeko::permeable::makeStaticSlabView
        (
            geometry_,
            exchangePlan_.slabOffset,
            exchangePlan_.slabCount
        );
    const aconeko_permeable_writer_options options
    {
        ioName_.c_str(),
        streamName_.c_str(),
        dataTransport_.empty() ? nullptr : dataTransport_.c_str()
    };
    std::array<char, 2048> error{};
    const aconeko_permeable_status status =
        aconeko_permeable_writer_open
        (
            MPI_COMM_WORLD,
            &contract,
            &staticSlab,
            &options,
            &writer_,
            error.data(),
            error.size()
        );
    if (status != ACONEKO_PERMEABLE_OK)
    {
        FatalErrorInFunction
            << "shared permeable writer open failed with "
            << aconeko_permeable_status_string(status) << ": "
            << error.data()
            << exit(FatalError);
    }
    Info<< type() << ' ' << name() << ": stream open, ioName=" << ioName_
        << " streamName=" << streamName_ << " engine=sst globalPoints="
        << geometry_.x.size() << " writerOffset=" << exchangePlan_.slabOffset
        << " writerCount=" << exchangePlan_.slabCount << nl;
}


void Foam::functionObjects::adiosPermeableFwhWrite::sampleFields()
{
    const volScalarField& pressure =
        mesh_.lookupObject<volScalarField>(fieldName_);
    const volVectorField& velocity =
        mesh_.lookupObject<volVectorField>(velocityFieldName_);
    interpolationCellPoint<scalar> pressureInterpolation(pressure);
    interpolationCellPoint<vector> velocityInterpolation(velocity);

    std::size_t localInvalidIndex = geometry_.x.size();
    for (std::size_t ownedIndex = 0;
         ownedIndex < exchangePlan_.ownedGlobalIndices.size();
         ++ownedIndex)
    {
        const std::size_t pointIndex =
            exchangePlan_.ownedGlobalIndices[ownedIndex];
        const cellPointWeight& weights = interpolationWeights_[ownedIndex];
        const double pressureValue =
            double(pressureInterpolation.interpolate(weights));
        const vector velocityValue = velocityInterpolation.interpolate(weights);
        double* const record = ownerSampleRecords_.data()
          + aconeko::openfoam::sampledComponentCount * ownedIndex;
        record[0] =
            double(pressureScale_) * pressureValue
          - double(pressureReference_);
        record[1] = double(velocityValue.x());
        record[2] = double(velocityValue.y());
        record[3] = double(velocityValue.z());
        if
        (
            !std::isfinite(record[0])
         || !std::isfinite(record[1])
         || !std::isfinite(record[2])
         || !std::isfinite(record[3])
        )
        {
            localInvalidIndex = std::min(localInvalidIndex, pointIndex);
        }
    }

    if (compressible_)
    {
        const volScalarField& density =
            mesh_.lookupObject<volScalarField>(densityFieldName_);
        interpolationCellPoint<scalar> densityInterpolation(density);
        for (std::size_t ownedIndex = 0;
             ownedIndex < exchangePlan_.ownedGlobalIndices.size();
             ++ownedIndex)
        {
            const std::size_t pointIndex =
                exchangePlan_.ownedGlobalIndices[ownedIndex];
            double* const record = ownerSampleRecords_.data()
              + aconeko::openfoam::sampledComponentCount * ownedIndex;
            record[4] = double
            (
                densityInterpolation.interpolate
                (interpolationWeights_[ownedIndex])
            );
            if
            (
                !std::isfinite(record[4])
             || record[4] <= 0.0
            )
            {
                localInvalidIndex = std::min(localInvalidIndex, pointIndex);
            }
        }
    }
    else
    {
        for (std::size_t ownedIndex = 0;
             ownedIndex < exchangePlan_.ownedGlobalIndices.size();
             ++ownedIndex)
        {
            ownerSampleRecords_
            [
                aconeko::openfoam::sampledComponentCount * ownedIndex + 4
            ] = 1.0;
        }
    }

    std::uint64_t invalidIndex = localInvalidIndex;
    if (mpiCollectives_)
    {
        const std::uint64_t localIndex = localInvalidIndex;
        checkMpi
        (
            MPI_Allreduce
            (
                &localIndex,
                &invalidIndex,
                1,
                MPI_UINT64_T,
                MPI_MIN,
                MPI_COMM_WORLD
            ),
            "MPI_Allreduce(sample validity)"
        );
    }
    if (invalidIndex < geometry_.x.size())
    {
        Pout<< type() << ' ' << name()
            << ": stopping, invalid sample at point index "
            << invalidIndex << ", surface id "
            << geometry_.pointSurfaceId[static_cast<std::size_t>(invalidIndex)]
            << nl;
        FatalErrorInFunction
            << "sample with non-finite p or U or non-positive rho "
            << "at surface point index " << invalidIndex
            << ", surface id "
            << geometry_.pointSurfaceId[static_cast<std::size_t>(invalidIndex)]
            << exit(FatalError);
    }

    assembleWriterSlab();
}


void Foam::functionObjects::adiosPermeableFwhWrite::assembleWriterSlab()
{
    const std::size_t componentCount =
        aconeko::openfoam::sampledComponentCount;
    try
    {
        aconeko::openfoam::packOwnedRecords
        (
            exchangePlan_,
            componentCount,
            ownerSampleRecords_.empty() ? nullptr : ownerSampleRecords_.data(),
            exchangeSendRecords_.empty() ? nullptr : exchangeSendRecords_.data()
        );
    }
    catch (const std::exception& error)
    {
        FatalErrorInFunction
            << "cached owner record packing failed: " << error.what()
            << exit(FatalError);
    }

    if (mpiCollectives_)
    {
        double* const sendBuffer = exchangeSendRecords_.empty()
          ? &emptyExchangeValue_
          : exchangeSendRecords_.data();
        double* const receiveBuffer = exchangeReceiveRecords_.empty()
          ? &emptyExchangeValue_
          : exchangeReceiveRecords_.data();
        checkMpi
        (
            MPI_Alltoallv
            (
                sendBuffer,
                sendValueCounts_.data(),
                sendValueDisplacements_.data(),
                MPI_DOUBLE,
                receiveBuffer,
                receiveValueCounts_.data(),
                receiveValueDisplacements_.data(),
                MPI_DOUBLE,
                MPI_COMM_WORLD
            ),
            "MPI_Alltoallv(owner-to-writer samples)"
        );
    }
    else
    {
        std::copy
        (
            exchangeSendRecords_.begin(),
            exchangeSendRecords_.end(),
            exchangeReceiveRecords_.begin()
        );
    }

    try
    {
        aconeko::openfoam::assembleReceivedRecords
        (
            exchangePlan_,
            componentCount,
            exchangeReceiveRecords_.empty()
          ? nullptr
          : exchangeReceiveRecords_.data(),
            assembledRecords_.empty() ? nullptr : assembledRecords_.data()
        );
    }
    catch (const std::exception& error)
    {
        FatalErrorInFunction
            << "cached writer slab placement failed: " << error.what()
            << exit(FatalError);
    }

    for (std::size_t slabIndex = 0;
         slabIndex < exchangePlan_.slabCount;
         ++slabIndex)
    {
        const double* const record = assembledRecords_.data()
          + componentCount * slabIndex;
        p_[slabIndex] = record[0];
        ux_[slabIndex] = record[1];
        uy_[slabIndex] = record[2];
        uz_[slabIndex] = record[3];
        rho_[slabIndex] = record[4];
    }
}


void Foam::functionObjects::adiosPermeableFwhWrite::validateStepAgreement()
const
{
    if (!mpiCollectives_)
    {
        return;
    }

    const std::array<double, 2> local
    {
        double(time_.timeOutputValue()),
        double(time_.deltaTValue())
    };
    std::array<double, 2> minimum{};
    std::array<double, 2> maximum{};
    checkMpi
    (
        MPI_Allreduce
        (
            local.data(),
            minimum.data(),
            static_cast<int>(local.size()),
            MPI_DOUBLE,
            MPI_MIN,
            MPI_COMM_WORLD
        ),
        "MPI_Allreduce(step timing minimum)"
    );
    checkMpi
    (
        MPI_Allreduce
        (
            local.data(),
            maximum.data(),
            static_cast<int>(local.size()),
            MPI_DOUBLE,
            MPI_MAX,
            MPI_COMM_WORLD
        ),
        "MPI_Allreduce(step timing maximum)"
    );
    const std::int64_t localTimeIndex = time_.timeIndex();
    std::int64_t minimumTimeIndex = 0;
    std::int64_t maximumTimeIndex = 0;
    checkMpi
    (
        MPI_Allreduce
        (
            &localTimeIndex,
            &minimumTimeIndex,
            1,
            MPI_INT64_T,
            MPI_MIN,
            MPI_COMM_WORLD
        ),
        "MPI_Allreduce(step index minimum)"
    );
    checkMpi
    (
        MPI_Allreduce
        (
            &localTimeIndex,
            &maximumTimeIndex,
            1,
            MPI_INT64_T,
            MPI_MAX,
            MPI_COMM_WORLD
        ),
        "MPI_Allreduce(step index maximum)"
    );
    if (minimum != maximum || minimumTimeIndex != maximumTimeIndex)
    {
        Pout<< type() << ' ' << name()
            << ": stopping, time or sample_dt differ between ranks"
            << nl;
        FatalErrorInFunction
            << "time, sample_dt, or cadence state differs across writer ranks"
            << exit(FatalError);
    }
}


void Foam::functionObjects::adiosPermeableFwhWrite::storeCurrentAsHistory()
{
    std::copy(p_.begin(), p_.end(), previousP_.begin());
    std::copy(ux_.begin(), ux_.end(), previousUx_.begin());
    std::copy(uy_.begin(), uy_.end(), previousUy_.begin());
    std::copy(uz_.begin(), uz_.end(), previousUz_.begin());
    std::copy(rho_.begin(), rho_.end(), previousRho_.begin());
    previousSampleTimeIndex_ = currentSampleTimeIndex_;
    previousSampleTime_ = currentSampleTime_;
    haveHistory_ = true;
}


void Foam::functionObjects::adiosPermeableFwhWrite::formAdjacentDerivatives
(
    const double dt
)
{
    const std::size_t count = p_.size();
    for (std::size_t pointIndex = 0; pointIndex < count; ++pointIndex)
    {
        pDot_[pointIndex] =
            (p_[pointIndex] - previousP_[pointIndex]) / dt;
        uDotx_[pointIndex] =
            (ux_[pointIndex] - previousUx_[pointIndex]) / dt;
        uDoty_[pointIndex] =
            (uy_[pointIndex] - previousUy_[pointIndex]) / dt;
        uDotz_[pointIndex] =
            (uz_[pointIndex] - previousUz_[pointIndex]) / dt;
        rhoDot_[pointIndex] = compressible_
          ? (rho_[pointIndex] - previousRho_[pointIndex]) / dt
          : 0.0;
    }
    sampleDt_ = dt;
    derivativeValid_ = true;
}


aconeko_permeable_dynamic_slab
Foam::functionObjects::adiosPermeableFwhWrite::dynamicSlab() const
{
    aconeko_permeable_dynamic_slab slab{};
    slab.local_count = static_cast<std::uint64_t>(p_.size());
    slab.p = view(p_);
    slab.p_dot = view(pDot_);
    slab.u_x = view(ux_);
    slab.u_y = view(uy_);
    slab.u_z = view(uz_);
    slab.u_dot_x = view(uDotx_);
    slab.u_dot_y = view(uDoty_);
    slab.u_dot_z = view(uDotz_);
    slab.rho = view(rho_);
    slab.rho_dot = view(rhoDot_);
    slab.time = currentSampleTime_;
    slab.sample_dt = sampleDt_;
    slab.tstep = static_cast<std::int64_t>(currentSampleTimeIndex_);
    return slab;
}


void Foam::functionObjects::adiosPermeableFwhWrite::finalise
(
    const bool fromDestructor
)
{
    if (finalised_)
    {
        return;
    }
    finalised_ = true;

    if (dryRun_)
    {
        Info<< type() << ' ' << name()
            << ": dry run finished, writes=" << writeCount_
            << " warmupSkips=" << warmupSkipCount_
            << " duplicateWrites=" << duplicateWriteCount_ << nl;
        return;
    }
    if (writer_ == nullptr)
    {
        return;
    }

    std::array<char, 2048> error{};
    const aconeko_permeable_status status =
        aconeko_permeable_writer_destroy
        (
            &writer_,
            error.data(),
            error.size()
        );
    if (status != ACONEKO_PERMEABLE_OK)
    {
        if (fromDestructor)
        {
            WarningInFunction
                << "shared permeable writer finalization failed with "
                << aconeko_permeable_status_string(status) << ": "
                << error.data() << nl;
        }
        else
        {
            FatalErrorInFunction
                << "shared permeable writer finalization failed with "
                << aconeko_permeable_status_string(status) << ": "
                << error.data()
                << exit(FatalError);
        }
    }
    else
    {
        Info<< type() << ' ' << name() << ": final marker written, writes="
            << writeCount_ << nl;
    }
}


Foam::functionObjects::adiosPermeableFwhWrite::adiosPermeableFwhWrite
(
    const word& name,
    const Time& runTime,
    const dictionary& dict
)
:
    fvMeshFunctionObject(name, runTime, dict),
    fieldName_("p"),
    velocityFieldName_("U"),
    densityFieldName_("rho"),
    interpolationScheme_("cellPoint"),
    ioName_("permeable_fwh_insitu_io"),
    streamName_("PermeableFwhStream"),
    engineType_("sst"),
    dataTransport_(),
    requestedDensityMode_(densityMode::autoDetect),
    rhoRef_(1),
    pressureIsKinematic_(-1),
    pressureReference_(0),
    pressureScale_(1),
    pressureKinematic_(false),
    compressible_(false),
    dryRun_(false),
    writeInterval_(1),
    immutableDictionary_(),
    surfaceSpecification_(),
    geometry_(),
    writerRank_(0),
    writerRankCount_(1),
    mpiCollectives_(false),
    ownerRanks_(),
    exchangePlan_(),
    cellLabels_(),
    interpolationWeights_(),
    ownerSampleRecords_(),
    exchangeSendRecords_(),
    exchangeReceiveRecords_(),
    assembledRecords_(),
    sendValueCounts_(),
    sendValueDisplacements_(),
    receiveValueCounts_(),
    receiveValueDisplacements_(),
    emptyExchangeValue_(0.0),
    writer_(nullptr),
    configured_(false),
    finalised_(false),
    p_(),
    ux_(),
    uy_(),
    uz_(),
    rho_(),
    previousP_(),
    previousUx_(),
    previousUy_(),
    previousUz_(),
    previousRho_(),
    pDot_(),
    uDotx_(),
    uDoty_(),
    uDotz_(),
    rhoDot_(),
    haveHistory_(false),
    derivativeValid_(false),
    previousSampleTimeIndex_(-1),
    currentSampleTimeIndex_(-1),
    previousSampleTime_(0.0),
    currentSampleTime_(0.0),
    sampleDt_(0.0),
    lastWriteCallTimeIndex_(-1),
    lastPublishedTimeIndex_(-1),
    lastPublishedTime_(0.0),
    publishedCadence_(0.0),
    havePublishedCadence_(false),
    writeCount_(0),
    warmupSkipCount_(0),
    duplicateWriteCount_(0)
{
    read(dict);
}


Foam::functionObjects::adiosPermeableFwhWrite::~adiosPermeableFwhWrite()
{
    try
    {
        finalise(true);
    }
    catch (...)
    {
        // No exception leaves the destructor
    }
}


bool Foam::functionObjects::adiosPermeableFwhWrite::read
(
    const dictionary& dict
)
{
    fvMeshFunctionObject::read(dict);
    const string nextImmutable = immutableDictionaryText(dict);
    if (configured_)
    {
        if (nextImmutable != immutableDictionary_)
        {
            FatalIOErrorInFunction(dict)
                << "the dictionary entries "
                << "are fixed after the start, only "
                << "log may change"
                << exit(FatalIOError);
        }
        return true;
    }

    parseInitialDictionary(dict);
    initialiseCollectiveLayout(dict, nextImmutable);
    resolveFieldPolicy(dict);
    buildAndLocateSurfaces(dict);
    initialiseStorage();
    immutableDictionary_ = nextImmutable;
    configured_ = true;
    Info<< type() << ' ' << name()
        << ": sample history reset at construction or restart" << nl;
    initialiseWriter();
    return true;
}


bool Foam::functionObjects::adiosPermeableFwhWrite::execute()
{
    if (mesh_.moving() || mesh_.changing())
    {
        FatalErrorInFunction
            << "fixed permeable surfaces do not support mesh motion or "
            << "topology changes"
            << exit(FatalError);
    }

    validateStepAgreement();

    const label timeIndex = time_.timeIndex();
    if (currentSampleTimeIndex_ == timeIndex)
    {
        Info<< type() << ' ' << name()
            << ": repeated execute skipped, timeIndex=" << timeIndex << nl;
        return true;
    }

    currentSampleTimeIndex_ = timeIndex;
    currentSampleTime_ = double(time_.timeOutputValue());
    sampleFields();
    derivativeValid_ = false;

    if (!haveHistory_)
    {
        storeCurrentAsHistory();
        Info<< type() << ' ' << name()
            << ": first sample, timeIndex=" << timeIndex
            << " derivativeValid=false" << nl;
        return true;
    }

    const bool adjacent =
        timeIndex == previousSampleTimeIndex_ + 1
     && currentSampleTime_ > previousSampleTime_;
    if (!adjacent)
    {
        if (writeCount_ != 0)
        {
            FatalErrorInFunction
                << "non-adjacent samples after the first write: "
                << "previous timeIndex=" << previousSampleTimeIndex_
                << " time=" << previousSampleTime_
                << ", current timeIndex=" << timeIndex
                << " time=" << currentSampleTime_
                << ", new stream needed"
                << exit(FatalError);
        }
        WarningInFunction
            << "non-adjacent sample before the first write, "
            << "the history restarts" << nl;
        storeCurrentAsHistory();
        return true;
    }

    const double dt = currentSampleTime_ - previousSampleTime_;
    if (!std::isfinite(dt) || dt <= 0.0)
    {
        FatalErrorInFunction
            << "adjacent sample_dt must be finite and positive, got " << dt
            << exit(FatalError);
    }
    formAdjacentDerivatives(dt);
    storeCurrentAsHistory();
    Info<< type() << ' ' << name() << ": derivatives ready, timeIndex="
        << timeIndex << " sampleDt=" << sampleDt_
        << " derivativeValid=true" << nl;
    return true;
}


bool Foam::functionObjects::adiosPermeableFwhWrite::write()
{
    const label timeIndex = time_.timeIndex();
    if (lastWriteCallTimeIndex_ == timeIndex)
    {
        ++duplicateWriteCount_;
        Info<< type() << ' ' << name()
            << ": repeated write skipped, timeIndex=" << timeIndex
            << " duplicateWrites=" << duplicateWriteCount_ << nl;
        return true;
    }
    lastWriteCallTimeIndex_ = timeIndex;

    if
    (
        !derivativeValid_
     || currentSampleTimeIndex_ != timeIndex
    )
    {
        ++warmupSkipCount_;
        Info<< type() << ' ' << name()
            << ": write skipped, no adjacent samples yet,"
            << " timeIndex=" << timeIndex
            << " warmupSkips=" << warmupSkipCount_ << nl;
        return true;
    }

    if
    (
        lastPublishedTimeIndex_ >= 0
     && timeIndex - lastPublishedTimeIndex_ != writeInterval_
    )
    {
        FatalErrorInFunction
            << "write step gap: previous timeIndex="
            << lastPublishedTimeIndex_ << ", current timeIndex=" << timeIndex
            << ", required writeInterval=" << writeInterval_
            << exit(FatalError);
    }
    if (lastPublishedTimeIndex_ >= 0)
    {
        const double cadence = currentSampleTime_ - lastPublishedTime_;
        if (!std::isfinite(cadence) || cadence <= 0.0)
        {
            FatalErrorInFunction
                << "time between writes must be finite and positive, got "
                << cadence << exit(FatalError);
        }
        if (!havePublishedCadence_)
        {
            publishedCadence_ = cadence;
            havePublishedCadence_ = true;
        }
        else if (!closeEnough(cadence, publishedCadence_))
        {
            FatalErrorInFunction
                << "time between writes changed: expected "
                << publishedCadence_ << ", got " << cadence
                << exit(FatalError);
        }
    }

    const aconeko_permeable_dynamic_slab slab = dynamicSlab();
    std::array<char, 2048> error{};
    aconeko_permeable_status status =
        aconeko_permeable_validate_dynamic_slab
        (
            &slab,
            error.data(),
            error.size()
        );
    if (status != ACONEKO_PERMEABLE_OK)
    {
        FatalErrorInFunction
            << "sampled dynamic slab failed shared-library validation with "
            << aconeko_permeable_status_string(status) << ": "
            << error.data()
            << exit(FatalError);
    }

    if (!dryRun_)
    {
        status = aconeko_permeable_writer_write
        (
            writer_,
            &slab,
            error.data(),
            error.size()
        );
        if (status != ACONEKO_PERMEABLE_OK)
        {
            FatalErrorInFunction
                << "shared permeable writer dynamic step failed with "
                << aconeko_permeable_status_string(status) << ": "
                << error.data()
                << exit(FatalError);
        }
    }

    ++writeCount_;
    lastPublishedTimeIndex_ = timeIndex;
    lastPublishedTime_ = currentSampleTime_;
    if (dryRun_)
    {
        if (p_.empty())
        {
            Info<< type() << ' ' << name() << ": dry write timeIndex="
                << timeIndex << " writeStep=" << writeCount_
                << " sampleDt=" << sampleDt_
                << " localCount=0 emptySlab=true" << nl;
        }
        else
        {
            Info<< type() << ' ' << name() << ": dry write timeIndex="
                << timeIndex << " writeStep=" << writeCount_
                << " sampleDt=" << sampleDt_ << " p0=" << p_.front()
                << " pDot0=" << pDot_.front() << " ux0=" << ux_.front()
                << " uDotx0=" << uDotx_.front() << " rho0=" << rho_.front()
                << " rhoDot0=" << rhoDot_.front() << nl;
        }
    }
    else
    {
        Info<< type() << ' ' << name() << ": written timeIndex="
            << timeIndex << " writeStep=" << writeCount_
            << " sampleDt=" << sampleDt_ << nl;
    }
    return true;
}


bool Foam::functionObjects::adiosPermeableFwhWrite::end()
{
    finalise(false);
    return true;
}


void Foam::functionObjects::adiosPermeableFwhWrite::updateMesh
(
    const mapPolyMesh&
)
{
    FatalErrorInFunction
        << "updateMesh is unsupported, the permeable surfaces and cached "
        << "cells and weights are fixed"
        << exit(FatalError);
}


void Foam::functionObjects::adiosPermeableFwhWrite::movePoints
(
    const polyMesh&
)
{
    FatalErrorInFunction
        << "movePoints is unsupported, the permeable surfaces and cached "
        << "cells and weights are fixed"
        << exit(FatalError);
}

// ************************************************************************* //
