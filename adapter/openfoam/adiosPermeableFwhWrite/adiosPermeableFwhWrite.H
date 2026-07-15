// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Eman Bagheri
/*---------------------------------------------------------------------------*\
    aconeko OpenFOAM permeable FW-H function object
\*---------------------------------------------------------------------------*/

#ifndef functionObjects_adiosPermeableFwhWrite_H
#define functionObjects_adiosPermeableFwhWrite_H

#include "aconekoPermeableStream.h"
#include "cellPointWeight.H"
#include "decomposedLayout.H"
#include "fvMeshFunctionObject.H"
#include "surfaceGeometry.H"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace Foam
{
namespace functionObjects
{

class adiosPermeableFwhWrite
:
    public fvMeshFunctionObject
{
    enum class densityMode
    {
        autoDetect,
        incompressible,
        compressible
    };

    // Dictionary entries and the pressure and density policy
    word fieldName_;
    word velocityFieldName_;
    word densityFieldName_;
    word interpolationScheme_;
    word ioName_;
    word streamName_;
    word engineType_;
    word dataTransport_;
    densityMode requestedDensityMode_;
    scalar rhoRef_;
    int pressureIsKinematic_;
    scalar pressureReference_;
    scalar pressureScale_;
    bool pressureKinematic_;
    bool compressible_;
    bool dryRun_;
    label writeInterval_;
    string immutableDictionary_;

    // Surface points, owner ranks, cells and interpolation weights
    aconeko::permeable::SurfaceSetSpec surfaceSpecification_;
    aconeko::permeable::SurfaceGeometry geometry_;
    int writerRank_;
    int writerRankCount_;
    bool mpiCollectives_;
    std::vector<int> ownerRanks_;
    aconeko::openfoam::ExchangePlan exchangePlan_;
    labelList cellLabels_;
    std::vector<cellPointWeight> interpolationWeights_;

    // Exchange of the p, Ux, Uy, Uz and rho samples from owner to writer ranks
    std::vector<double> ownerSampleRecords_;
    std::vector<double> exchangeSendRecords_;
    std::vector<double> exchangeReceiveRecords_;
    std::vector<double> assembledRecords_;
    std::vector<int> sendValueCounts_;
    std::vector<int> sendValueDisplacements_;
    std::vector<int> receiveValueCounts_;
    std::vector<int> receiveValueDisplacements_;
    double emptyExchangeValue_;

    // Stream writer of libaconekoPermeableStream
    aconeko_permeable_writer* writer_;
    bool configured_;
    bool finalised_;

    // Fields sampled at the current timestep
    std::vector<double> p_;
    std::vector<double> ux_;
    std::vector<double> uy_;
    std::vector<double> uz_;
    std::vector<double> rho_;

    // Fields of the previous timestep
    std::vector<double> previousP_;
    std::vector<double> previousUx_;
    std::vector<double> previousUy_;
    std::vector<double> previousUz_;
    std::vector<double> previousRho_;

    // Time derivatives from two adjacent timesteps
    std::vector<double> pDot_;
    std::vector<double> uDotx_;
    std::vector<double> uDoty_;
    std::vector<double> uDotz_;
    std::vector<double> rhoDot_;

    bool haveHistory_;
    bool derivativeValid_;
    label previousSampleTimeIndex_;
    label currentSampleTimeIndex_;
    double previousSampleTime_;
    double currentSampleTime_;
    double sampleDt_;

    // Timestep indices and counters of the write steps
    label lastWriteCallTimeIndex_;
    label lastPublishedTimeIndex_;
    double lastPublishedTime_;
    double publishedCadence_;
    bool havePublishedCadence_;
    std::uint64_t writeCount_;
    std::uint64_t warmupSkipCount_;
    std::uint64_t duplicateWriteCount_;

    // Private Member Functions
    void parseInitialDictionary(const dictionary& dict);
    void resolveFieldPolicy(const dictionary& dict);
    void initialiseCollectiveLayout
    (
        const dictionary& dict,
        const string& immutableDictionary
    );
    void buildAndLocateSurfaces(const dictionary& dict);
    void validateOwnershipAndBuildExchange(const dictionary& dict);
    void initialiseStorage();
    void initialiseWriter();
    void sampleFields();
    void assembleWriterSlab();
    void validateStepAgreement() const;
    void storeCurrentAsHistory();
    void formAdjacentDerivatives(double dt);
    aconeko_permeable_dynamic_slab dynamicSlab() const;
    void finalise(bool fromDestructor);

public:
    TypeName("adiosPermeableFwhWrite");

    adiosPermeableFwhWrite
    (
        const word& name,
        const Time& runTime,
        const dictionary& dict
    );

    adiosPermeableFwhWrite(const adiosPermeableFwhWrite&) = delete;
    void operator=(const adiosPermeableFwhWrite&) = delete;

    virtual ~adiosPermeableFwhWrite();

    virtual bool read(const dictionary& dict);
    virtual bool execute();
    virtual bool write();
    virtual bool end();
    virtual void updateMesh(const mapPolyMesh& map);
    virtual void movePoints(const polyMesh& mesh);
};

} // End namespace functionObjects
} // End namespace Foam

#endif

// ************************************************************************* //
