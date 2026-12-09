// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Eman Bagheri
/*---------------------------------------------------------------------------*\
    aconeko OpenFOAM Lighthill volume-source function object

    functionObjects::adiosVolumeSourceWrite

    Writes the Lighthill source of the cells whose centers lie in the regions
    to an ADIOS2 BP5 file for aconeko-interpolate. The first step holds the
    cell centers x, y, z, the cell volumes w_jacobian, the window values
    window_value and the regions. Every writeInterval timesteps a step holds
    source, lighthill_h, their integrals over each cell and, with
    emitGradients, their gradients. The last step marks the end.

    The Lighthill tensor is rho0 times the difference of U U and the field
    named by meanVelocityProductField, whose default UPrime2Mean of
    fieldAverage is the mean of U U minus UMean UMean. This field must exist
    at the start of the run. lighthill_h is the divergence of the windowed
    tensor and source the divergence of lighthill_h. A region window is 1 up
    to windowCore from the center and falls to 0 over windowWidth as a
    half-Hann. The entry needs executeControl timeStep, executeInterval 1 and
    writeControl timeStep. The writes must be at timeOrigin plus a multiple
    of sourceDt, within fixedDtTolerance, and the run must end at the last
    of the expectedDynamicSteps writes. The gradients use the scheme
    grad(aconekoVolumeSource) of fvSchemes.

    Example controlDict entry:
    \verbatim
    functions
    {
        volumeSource
        {
            type                     adiosVolumeSourceWrite;
            libs                     (adiosVolumeSourceWrite);

            executeControl           timeStep;
            executeInterval          1;
            writeControl             timeStep;
            writeInterval            1;             // timesteps between writes

            velocityField            U;             // default is U
            meanVelocityProductField UPrime2Mean;   // m^2/s^2
            rho0                     1.2;           // kg/m^3
            c0                       343;           // m/s, stored in the file
            expectedDynamicSteps     100;           // number of writes
            sourceDt                 1e-4;          // s
            timeOrigin               1e-4;          // s, default is 0
            fixedDtTolerance         1e-13;         // default is 1e-13
            emitGradients            true;          // default is true
            dryRun                   false;         // true writes no file
            file                     volume_source.bp;  // default

            regions
            (
                {
                    type        box;
                    regionId    1;
                    minCorner   (-0.5 -0.5 -0.5);   // m
                    maxCorner   (0.5 0.5 0.5);      // m
                    windowCore  (0.25 0.25 0.25);   // m
                    windowWidth (0.25 0.25 0.25);   // m
                }
                {
                    type        sphere;
                    regionId    2;
                    center      (2 0 0);            // m
                    radius      0.5;                // m
                    windowCore  0.25;               // m
                    windowWidth 0.25;               // m
                }
            );
        }
    }
    \endverbatim

    SourceFiles
        adiosVolumeSourceWrite.C

\*---------------------------------------------------------------------------*/

#ifndef functionObjects_adiosVolumeSourceWrite_H
#define functionObjects_adiosVolumeSourceWrite_H

#include "fvMeshFunctionObject.H"
#include "volumeSourceContract.H"
#include "volumeSourceWriter.H"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace Foam
{
namespace functionObjects
{

class adiosVolumeSourceWrite
:
    public fvMeshFunctionObject
{
    word velocityFieldName_;
    word meanVelocityProductFieldName_;
    fileName outputFile_;
    scalar rho0_;
    scalar c0_;
    label expectedDynamicSteps_;
    scalar sourceDt_;
    scalar timeOrigin_;
    scalar fixedDtTolerance_;
    bool emitGradients_;
    bool dryRun_;
    string immutableDictionary_;
    word gradientLookupName_;
    std::string gradientScheme_;
    std::string derivativeScheme_;

    std::vector<aconeko::volume::Region> regions_;
    std::vector<label> localCells_;
    std::vector<std::int64_t> localGids_;
    std::vector<double> localWindow_;
    std::vector<std::vector<std::int64_t>> localRegionGids_;
    std::vector<std::int64_t> globalGids_;

    int rank_;
    int rankCount_;
    bool mpiCollectives_;
    std::size_t slabOffset_;
    std::size_t slabCount_;
    std::vector<int> sendCellCounts_;
    std::vector<int> sendCellDisplacements_;
    std::vector<int> receiveCellCounts_;
    std::vector<int> receiveCellDisplacements_;
    std::vector<std::size_t> sendLocalIndices_;
    std::vector<std::size_t> receiveSlabIndices_;

    aconeko::volume::SourceAttributes attributes_;
    aconeko::volume::StaticSlab staticSlab_;
    aconeko::volume::StaticMetadata metadata_;
    std::unique_ptr<aconeko::volume::VolumeSourceWriter> writer_;
    aconeko::volume::DynamicSlab dynamicSlab_;

    bool configured_;
    bool dynamicReady_;
    bool finalised_;
    label computedTimeIndex_;
    label writtenTimeIndex_;
    std::int64_t writeCount_;

    void parseInitialDictionary(const dictionary& dict);
    void initialiseMpi(const dictionary& dict);
    void validateFields(const dictionary& dict) const;
    void selectCells(const dictionary& dict);
    void buildCanonicalLayout(const dictionary& dict);
    void buildStaticData(const dictionary& dict);
    void initialiseWriter();
    void computeDynamicFields();
    void finalise(bool fromDestructor);

    std::vector<double> routeDoubles
    (
        const std::vector<double>& localRecords,
        std::size_t componentCount
    ) const;

public:
    TypeName("adiosVolumeSourceWrite");

    adiosVolumeSourceWrite
    (
        const word& name,
        const Time& runTime,
        const dictionary& dict
    );
    adiosVolumeSourceWrite(const adiosVolumeSourceWrite&) = delete;
    void operator=(const adiosVolumeSourceWrite&) = delete;
    virtual ~adiosVolumeSourceWrite();

    virtual bool read(const dictionary& dict);
    virtual bool execute();
    virtual bool write();
    virtual bool end();
    virtual void updateMesh(const mapPolyMesh& map);
    virtual void movePoints(const polyMesh& mesh);
};

} // namespace functionObjects
} // namespace Foam

#endif

// ************************************************************************* //
