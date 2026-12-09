// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Eman Bagheri
/*---------------------------------------------------------------------------*\
    aconeko OpenFOAM adapter

    functionObjects::adiosCurleWrite

    Streams the wall pressure for Curle's acoustic analogy to aconeko through
    ADIOS2. The first step holds the face centers x, y, z, the unit face normals
    nx, ny, nz and the face areas area. The normals point out of the fluid.
    Every streamInterval timesteps a step holds the pressure p, its time
    derivative p_dot and meta. meta holds time, dt, tstep and write_step of
    each rank. The last step holds meta with tstep and write_step set to -1.

    p_dot is the second-order backward difference over the write step and the
    two timesteps before it. This needs executeControl timeStep and
    executeInterval 1. A kinematic pressure field is multiplied by rhoRef.
    streamInterval paces the stream, writeControl and writeInterval are unused.

    Example controlDict entry:
    \verbatim
    functions
    {
        curleSurfaceStream
        {
            type            adiosCurleWrite;
            libs            ("libadiosCurleWrite.so");

            executeControl  timeStep;
            executeInterval 1;

            patches         (cylinderWall);
            field           p;

            streamInterval  10;

            ioName          curle_insitu_io;
            streamName      CurleStream_wall_2;
            engine          SST;

            rhoRef          1.0;
            pressureIsKinematic true;
            pressureReference 0.0;
        }
    }
    \endverbatim

    SourceFiles
        adiosCurleWrite.C

\*---------------------------------------------------------------------------*/

#ifndef functionObjects_adiosCurleWrite_H
#define functionObjects_adiosCurleWrite_H

#include "fvMeshFunctionObject.H"
#include "wordRes.H"

#include <mpi.h>
#include "adios2.h"

#include <memory>
#include <vector>

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{
namespace functionObjects
{

/*---------------------------------------------------------------------------*\
                       Class adiosCurleWrite Declaration
\*---------------------------------------------------------------------------*/

class adiosCurleWrite
:
    public fvMeshFunctionObject
{
    // Private Data

        //- Names or regular expressions of the patches.
        wordRes patchSelection_;

        //- Indices of the selected patches in ascending order.
        labelList patchIDs_;

        //- Name of the pressure field (default is p).
        word fieldName_;

        //- Number of timesteps between two stream steps.
        label streamInterval_;

        //- ADIOS2 IO name, io_name of the aconeko source.
        word ioName_;

        //- ADIOS2 stream name, stream_name of the aconeko source.
        word streamName_;

        //- ADIOS2 engine (default is SST).
        word engineType_;

        //- SST DataTransport parameter, unset if empty.
        word dataTransport_;

        //- Further ADIOS2 engine parameters.
        dictionary adiosParameters_;

        //- Reference density of a kinematic pressure field.
        scalar rhoRef_;

        //- Pressure in Pa subtracted from p before it is streamed (default is 0).
        scalar pressureReference_;

        //- pressureIsKinematic as 1 or 0, -1 if the dimensions decide.
        int pressureIsKinematic_;

        //- Factor on the pressure field, rhoRef or 1.
        double pressureScale_;


    // Face counts of this rank and of all ranks, offset of this rank.

        label nLocalFaces_;
        label nGlobalFaces_;
        label globalOffset_;


    // ADIOS2 objects and the stream variables.

        std::unique_ptr<adios2::ADIOS> adiosPtr_;
        adios2::IO io_;
        adios2::Engine engine_;

        adios2::Variable<double> varX_;
        adios2::Variable<double> varY_;
        adios2::Variable<double> varZ_;
        adios2::Variable<double> varNx_;
        adios2::Variable<double> varNy_;
        adios2::Variable<double> varNz_;
        adios2::Variable<double> varArea_;
        adios2::Variable<double> varP_;
        adios2::Variable<double> varPDot_;
        adios2::Variable<double> varMeta_;

        bool streamInitialised_;
        bool staticPublished_;
        bool finalised_;


    // Pressure at the last three timesteps and its derivative.

        std::vector<double> p_;
        std::vector<double> pOld_;
        std::vector<double> pOlder_;
        std::vector<double> pDot_;
        double oldSampleTime_;
        double olderSampleTime_;
        label oldSampleTimeIndex_;
        label olderSampleTimeIndex_;
        bool haveOldSample_;
        bool haveOlderSample_;
        bool gapWarned_;


    // Private Member Functions

        //- Selects the patches and counts their faces.
        void initPatchLayout();

        //- Sets the pressure factor from pressureIsKinematic or the dimensions.
        void resolvePressureScale();

        //- Defines the stream variables and opens the engine, then writes the first step.
        void initStreamIfNeeded();

        //- Writes x, y, z, nx, ny, nz and area in one step.
        void publishStaticData();

        //- Copies the pressure of the patch faces, times the pressure factor, into buffer.
        void samplePressure(std::vector<double>& buffer) const;

        //- Computes p_dot from the current and the two previous samples.
        void computePDot(const double t, const label tstep);

        //- Writes p, p_dot and meta of one write step.
        void writeTimestep(const label tstep, const double t, const double dt);

        //- Writes the last step and closes the engine.
        void finaliseStream();


public:

    //- Runtime type information
    TypeName("adiosCurleWrite");


    // Constructors

        //- Construct from Time and dictionary
        adiosCurleWrite
        (
            const word& name,
            const Time& runTime,
            const dictionary& dict
        );

        //- No copy construct
        adiosCurleWrite(const adiosCurleWrite&) = delete;

        //- No copy assignment
        void operator=(const adiosCurleWrite&) = delete;


    //- Destructor
    virtual ~adiosCurleWrite();


    // Member Functions

        //- Reads the dictionary entries, ignored once the stream is open.
        virtual bool read(const dictionary& dict);

        //- Samples the pressure and writes the stream at write steps.
        virtual bool execute();

        //- Only returns true, execute writes the stream.
        virtual bool write();

        //- Calls finaliseStream at the end of the run.
        virtual bool end();
};


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace functionObjects
} // End namespace Foam

#endif

// ************************************************************************* //
