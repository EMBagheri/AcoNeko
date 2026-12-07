// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Eman Bagheri
/*---------------------------------------------------------------------------*\
    aconeko OpenFOAM Lighthill volume-source function object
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
    std::vector<std::uint64_t> routeUint64
    (
        const std::vector<std::uint64_t>& localValues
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
