// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Eman Bagheri
/*---------------------------------------------------------------------------*\
    aconeko OpenFOAM permeable FW-H function object

    functionObjects::adiosPermeableFwhWrite

    Streams the flow on permeable surfaces to aconeko through ADIOS2 SST. The
    surfaces are at most one sphere of nPoints points of equal area and up to
    three boxes, each face split by nCells with a point at the center of every
    part. The first step holds the points x, y, z, the outward unit normals
    nx, ny, nz, the areas area and surface_id. Every writeInterval timesteps
    a step holds p, u_x, u_y, u_z, rho, their time derivatives p_dot,
    u_dot_x, u_dot_y, u_dot_z, rho_dot and meta. meta holds time, dt, tstep
    and the write number of each rank. The last step holds meta with tstep
    and the write number set to -1.

    The time derivatives are first-order differences over the last timestep,
    and the writes start once two samples exist. The entry needs
    executeControl timeStep, executeInterval 1 and writeControl timeStep. A
    kinematic pressure field is multiplied by rhoRef, then pressureReference
    is subtracted. densityMode incompressible streams rho as 1 and rho_dot
    as 0, aconeko then takes acoustic_parameters.density. compressible
    streams densityField, and auto takes incompressible for a kinematic
    pressure without that field and compressible for a physical pressure
    with it.

    Example controlDict entry:
    \verbatim
    functions
    {
        permeableFwhStream
        {
            type                adiosPermeableFwhWrite;
            libs                (adiosPermeableFwhWrite);

            executeControl      timeStep;
            executeInterval     1;
            writeControl        timeStep;
            writeInterval       4;      // timesteps between two stream steps

            field               p;      // default is p
            velocityField       U;      // default is U
            densityField        rho;    // default is rho
            densityMode         incompressible;     // default is auto
            rhoRef              1.2;    // kg/m^3, default is 1
            pressureIsKinematic true;   // default from the dimensions of p
            pressureReference   0;      // Pa, default is 0

            ioName              permeable_fwh_insitu_io;    // default
            streamName          PermeableFwhStream;         // default
            dataTransport       WAN;    // SST data plane, unset by default
            dryRun              false;  // true opens no stream

            surfaces
            {
                sphere
                {
                    surfaceId   0;
                    center      (0 0 0);        // m
                    radius      0.5;            // m
                    nPoints     512;            // at least 32
                }
                boxes
                (
                    {
                        surfaceId   1;
                        minCorner   (-1 -1 -0.1);   // m
                        maxCorner   (1 1 0.1);      // m
                        nCells      (20 20 2);      // parts along x, y, z
                        openFaces   (zMin zMax);    // default is none
                    }
                );
            }
        }
    }
    \endverbatim

    SourceFiles
        adiosPermeableFwhWrite.C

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
    word ioName_;
    word streamName_;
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
