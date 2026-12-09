// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Eman Bagheri
/*---------------------------------------------------------------------------*\
    aconeko OpenFOAM adapter, implementation of adiosCurleWrite

    Stream layout and usage in adiosCurleWrite.H
\*---------------------------------------------------------------------------*/

#include "adiosCurleWrite.H"
#include "Time.H"
#include "volFields.H"
#include "polyPatch.H"
#include "dimensionSets.H"
#include "Pstream.H"
#include "globalIndex.H"
#include "addToRunTimeSelectionTable.H"

#include <cmath>
#include <set>
#include <string>

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{
namespace functionObjects
{
    defineTypeNameAndDebug(adiosCurleWrite, 0);
    addToRunTimeSelectionTable(functionObject, adiosCurleWrite, dictionary);
}
}


// * * * * * * * * * * * * * Private Member Functions  * * * * * * * * * * //

void Foam::functionObjects::adiosCurleWrite::initPatchLayout()
{
    const polyBoundaryMesh& pbm = mesh_.boundaryMesh();

    labelHashSet selected(pbm.patchSet(patchSelection_));
    if (selected.empty())
    {
        FatalErrorInFunction
            << "No patches matched by " << patchSelection_
            << exit(FatalError);
    }
    patchIDs_ = selected.sortedToc();

    nLocalFaces_ = 0;
    for (const label patchi : patchIDs_)
    {
        nLocalFaces_ += pbm[patchi].size();
    }

    const globalIndex gi(nLocalFaces_);
    nGlobalFaces_ = gi.totalSize();
    globalOffset_ = gi.localStart();

    if (nGlobalFaces_ < 1)
    {
        FatalErrorInFunction
            << "Patches " << patchSelection_
            << " contain no faces on any rank."
            << exit(FatalError);
    }

    wordList patchNames(patchIDs_.size());
    forAll(patchIDs_, i)
    {
        patchNames[i] = pbm[patchIDs_[i]].name();
    }
    Info<< type() << " " << name() << ": streaming " << nGlobalFaces_
        << " Curle source faces from patches " << patchNames << nl;
}


void Foam::functionObjects::adiosCurleWrite::resolvePressureScale()
{
    const auto& p = mesh_.lookupObject<volScalarField>(fieldName_);

    bool kinematic = false;
    if (pressureIsKinematic_ >= 0)
    {
        kinematic = (pressureIsKinematic_ == 1);
    }
    else if (p.dimensions() == dimPressure)
    {
        kinematic = false;
    }
    else if (p.dimensions() == sqr(dimVelocity))
    {
        kinematic = true;
    }
    else
    {
        FatalErrorInFunction
            << "Cannot tell if field " << fieldName_
            << " with dimensions " << p.dimensions()
            << " is kinematic,"
            << " set pressureIsKinematic"
            << exit(FatalError);
    }

    pressureScale_ = kinematic ? double(rhoRef_) : 1.0;

    Info<< type() << " " << name() << ": field " << fieldName_
        << (kinematic ? " is kinematic pressure" : " is physical pressure")
        << ", streaming p_physical = " << pressureScale_
        << " * " << fieldName_ << " - " << pressureReference_ << nl;

    if (!kinematic && rhoRef_ != 1.0)
    {
        WarningInFunction
            << "rhoRef=" << rhoRef_ << " is ignored because " << fieldName_
            << " is already a physical pressure." << nl;
    }
}


void Foam::functionObjects::adiosCurleWrite::initStreamIfNeeded()
{
    if (streamInitialised_)
    {
        return;
    }

    initPatchLayout();
    resolvePressureScale();

    if (UPstream::parRun())
    {
        // MPI_COMM_WORLD of a single-world MPI job
        adiosPtr_.reset(new adios2::ADIOS(MPI_COMM_WORLD));
    }
    else
    {
        adiosPtr_.reset(new adios2::ADIOS());
    }

    io_ = adiosPtr_->DeclareIO(ioName_);
    io_.SetEngine(engineType_);

    if (!dataTransport_.empty())
    {
        io_.SetParameter("DataTransport", dataTransport_);
    }

    for (const entry& dEntry : adiosParameters_)
    {
        if (!dEntry.isStream())
        {
            continue;
        }
        ITstream& is = dEntry.stream();
        const token tok(is);
        std::string value;
        if (tok.isNumber())
        {
            value = std::to_string(tok.number());
        }
        else if (tok.isWord())
        {
            value = tok.wordToken();
        }
        else if (tok.isString())
        {
            value = tok.stringToken();
        }
        else
        {
            WarningInFunction
                << "Skipping adiosParameters entry " << dEntry.keyword()
                << " with unsupported value type." << nl;
            continue;
        }
        io_.SetParameter(dEntry.keyword(), value);
    }

    const std::size_t shape = std::size_t(nGlobalFaces_);
    const std::size_t start = std::size_t(globalOffset_);
    const std::size_t count = std::size_t(nLocalFaces_);

    varX_ = io_.DefineVariable<double>("x", {shape}, {start}, {count}, adios2::ConstantDims);
    varY_ = io_.DefineVariable<double>("y", {shape}, {start}, {count}, adios2::ConstantDims);
    varZ_ = io_.DefineVariable<double>("z", {shape}, {start}, {count}, adios2::ConstantDims);
    varNx_ = io_.DefineVariable<double>("nx", {shape}, {start}, {count}, adios2::ConstantDims);
    varNy_ = io_.DefineVariable<double>("ny", {shape}, {start}, {count}, adios2::ConstantDims);
    varNz_ = io_.DefineVariable<double>("nz", {shape}, {start}, {count}, adios2::ConstantDims);
    varArea_ = io_.DefineVariable<double>("area", {shape}, {start}, {count}, adios2::ConstantDims);
    varP_ = io_.DefineVariable<double>("p", {shape}, {start}, {count}, adios2::ConstantDims);
    varPDot_ = io_.DefineVariable<double>("p_dot", {shape}, {start}, {count}, adios2::ConstantDims);

    const std::size_t nProcs = std::size_t(Pstream::nProcs());
    const std::size_t myProc = std::size_t(Pstream::myProcNo());
    varMeta_ = io_.DefineVariable<double>
    (
        "meta", {4*nProcs}, {4*myProc}, {4}, adios2::ConstantDims
    );

    Info<< type() << " " << name() << ": opening ADIOS2 " << engineType_
        << " stream '" << streamName_ << "' (io: " << ioName_ << ")" << nl;

    engine_ = io_.Open(streamName_, adios2::Mode::Write);

    p_.assign(std::size_t(nLocalFaces_), 0.0);
    pOld_.assign(std::size_t(nLocalFaces_), 0.0);
    pOlder_.assign(std::size_t(nLocalFaces_), 0.0);
    pDot_.assign(std::size_t(nLocalFaces_), 0.0);

    streamInitialised_ = true;

    publishStaticData();
}


void Foam::functionObjects::adiosCurleWrite::publishStaticData()
{
    if (staticPublished_)
    {
        return;
    }

    const std::size_t n = std::size_t(nLocalFaces_);
    std::vector<double> x(n), y(n), z(n), nx(n), ny(n), nz(n), area(n);

    const polyBoundaryMesh& pbm = mesh_.boundaryMesh();
    std::size_t i = 0;
    for (const label patchi : patchIDs_)
    {
        const polyPatch& pp = pbm[patchi];
        const vectorField::subField fc = pp.faceCentres();
        const vectorField::subField fa = pp.faceAreas();

        forAll(pp, facei)
        {
            const vector& c = fc[facei];
            const vector& sf = fa[facei];
            const scalar magSf = mag(sf);
            const vector nHat = sf/max(magSf, ROOTVSMALL);

            x[i] = c.x();
            y[i] = c.y();
            z[i] = c.z();
            nx[i] = nHat.x();
            ny[i] = nHat.y();
            nz[i] = nHat.z();
            area[i] = magSf;
            ++i;
        }
    }

    engine_.BeginStep();
    if (nLocalFaces_ > 0)
    {
        engine_.Put(varX_, x.data(), adios2::Mode::Sync);
        engine_.Put(varY_, y.data(), adios2::Mode::Sync);
        engine_.Put(varZ_, z.data(), adios2::Mode::Sync);
        engine_.Put(varNx_, nx.data(), adios2::Mode::Sync);
        engine_.Put(varNy_, ny.data(), adios2::Mode::Sync);
        engine_.Put(varNz_, nz.data(), adios2::Mode::Sync);
        engine_.Put(varArea_, area.data(), adios2::Mode::Sync);
    }
    engine_.EndStep();

    staticPublished_ = true;
}


void Foam::functionObjects::adiosCurleWrite::samplePressure
(
    std::vector<double>& buffer
) const
{
    const auto& p = mesh_.lookupObject<volScalarField>(fieldName_);

    std::size_t i = 0;
    for (const label patchi : patchIDs_)
    {
        const fvPatchScalarField& pp = p.boundaryField()[patchi];
        forAll(pp, facei)
        {
            buffer[i++] = pressureScale_*double(pp[facei]);
        }
    }
}


void Foam::functionObjects::adiosCurleWrite::computePDot
(
    const double t,
    const label tstep
)
{
    const bool adjacent =
        haveOldSample_
     && (tstep - oldSampleTimeIndex_) == 1
     && t > oldSampleTime_;

    const bool secondOrder =
        adjacent
     && haveOlderSample_
     && (oldSampleTimeIndex_ - olderSampleTimeIndex_) == 1
     && oldSampleTime_ > olderSampleTime_;

    if (secondOrder)
    {
        const double h1 = t - oldSampleTime_;
        const double h0 = oldSampleTime_ - olderSampleTime_;
        const double currentCoefficient =
            (2.0*h1 + h0)/(h1*(h1 + h0));
        const double oldCoefficient =
            -(h1 + h0)/(h1*h0);
        const double olderCoefficient =
            h1/(h0*(h1 + h0));
        for (std::size_t i = 0; i < p_.size(); ++i)
        {
            pDot_[i] =
                currentCoefficient*p_[i]
              + oldCoefficient*pOld_[i]
              + olderCoefficient*pOlder_[i];
        }
    }
    else if (adjacent)
    {
        // First-order difference until three adjacent samples exist
        const double h1 = t - oldSampleTime_;
        for (std::size_t i = 0; i < p_.size(); ++i)
        {
            pDot_[i] = (p_[i] - pOld_[i])/h1;
        }
    }
    else
    {
        std::fill(pDot_.begin(), pDot_.end(), 0.0);
        if (haveOldSample_ && !gapWarned_)
        {
            WarningInFunction
                << "No sample at the timestep before"
                << " time index " << tstep << ", p_dot set to zero"
                << " (needs"
                << " executeInterval 1)" << nl;
            gapWarned_ = true;
        }
    }
}


void Foam::functionObjects::adiosCurleWrite::writeTimestep
(
    const label tstep,
    const double t,
    const double dt
)
{
    const label writeStep = tstep/streamInterval_;

    double meta[4] = {t, dt, double(tstep), double(writeStep)};

    // The reference is subtracted from p only, p_dot is unchanged
    std::vector<double> pStream(p_);
    for (double& value : pStream)
    {
        value -= double(pressureReference_);
    }

    engine_.BeginStep();
    if (nLocalFaces_ > 0)
    {
        engine_.Put(varP_, pStream.data(), adios2::Mode::Sync);
        engine_.Put(varPDot_, pDot_.data(), adios2::Mode::Sync);
    }
    engine_.Put(varMeta_, meta, adios2::Mode::Sync);
    engine_.EndStep();
}


void Foam::functionObjects::adiosCurleWrite::finaliseStream()
{
    if (!streamInitialised_ || finalised_)
    {
        return;
    }

    try
    {
        double meta[4] = {0.0, 0.0, -1.0, -1.0};
        engine_.BeginStep();
        engine_.Put(varMeta_, meta, adios2::Mode::Sync);
        engine_.EndStep();
        engine_.Close();
    }
    catch (const std::exception& err)
    {
        WarningInFunction
            << "Error while closing the ADIOS2 stream: " << err.what() << nl;
    }

    finalised_ = true;
}


// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * //

Foam::functionObjects::adiosCurleWrite::adiosCurleWrite
(
    const word& name,
    const Time& runTime,
    const dictionary& dict
)
:
    fvMeshFunctionObject(name, runTime, dict),
    patchSelection_(),
    patchIDs_(),
    fieldName_("p"),
    streamInterval_(1),
    ioName_("curle_insitu_io"),
    streamName_("CurleStream"),
    engineType_("SST"),
    dataTransport_(),
    adiosParameters_(),
    rhoRef_(1.0),
    pressureReference_(0.0),
    pressureIsKinematic_(-1),
    pressureScale_(1.0),
    nLocalFaces_(0),
    nGlobalFaces_(0),
    globalOffset_(0),
    adiosPtr_(nullptr),
    io_(),
    engine_(),
    streamInitialised_(false),
    staticPublished_(false),
    finalised_(false),
    p_(),
    pOld_(),
    pOlder_(),
    pDot_(),
    oldSampleTime_(0.0),
    olderSampleTime_(0.0),
    oldSampleTimeIndex_(-1),
    olderSampleTimeIndex_(-1),
    haveOldSample_(false),
    haveOlderSample_(false),
    gapWarned_(false)
{
    read(dict);
}


// * * * * * * * * * * * * * * * * Destructor * * * * * * * * * * * * * * //

Foam::functionObjects::adiosCurleWrite::~adiosCurleWrite()
{
    finaliseStream();
}


// * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * //

bool Foam::functionObjects::adiosCurleWrite::read(const dictionary& dict)
{
    if (streamInitialised_)
    {
        WarningInFunction
            << "ADIOS2 stream already open,"
            << " dictionary changes ignored for " << name() << nl;
        return true;
    }

    fvMeshFunctionObject::read(dict);

    static const std::set<std::string> allowedKeys
    {
        "type", "libs", "enabled", "errors", "log", "useNamePrefix",
        "region", "timeStart", "timeEnd", "executeControl",
        "executeInterval", "writeControl", "writeInterval", "patches",
        "field", "streamInterval", "ioName", "streamName", "engine",
        "dataTransport", "adiosParameters", "rhoRef", "pressureReference",
        "pressureIsKinematic"
    };
    for (const word& keyword : dict.toc())
    {
        if (allowedKeys.find(keyword.c_str()) == allowedKeys.end())
        {
            FatalIOErrorInFunction(dict)
                << "adiosCurleWrite dictionary contains unsupported entry '"
                << keyword << "'"
                << exit(FatalIOError);
        }
    }

    dict.readEntry("patches", patchSelection_);
    fieldName_ = dict.getOrDefault<word>("field", "p");
    streamInterval_ = dict.getOrDefault<label>("streamInterval", 1);
    ioName_ = dict.getOrDefault<word>("ioName", "curle_insitu_io");
    streamName_ = dict.getOrDefault<word>("streamName", "CurleStream");
    engineType_ = dict.getOrDefault<word>("engine", "SST");
    dataTransport_ = dict.getOrDefault<word>("dataTransport", word::null);
    adiosParameters_ = dict.subOrEmptyDict("adiosParameters");
    rhoRef_ = dict.getOrDefault<scalar>("rhoRef", 1.0);
    pressureReference_ =
        dict.getOrDefault<scalar>("pressureReference", 0.0);

    if (dict.found("pressureIsKinematic"))
    {
        pressureIsKinematic_ = dict.get<bool>("pressureIsKinematic") ? 1 : 0;
    }
    else
    {
        pressureIsKinematic_ = -1;
    }

    // OpenFOAM executes at every timestep for an executeInterval up to 1
    const word executeControl =
        dict.getOrDefault<word>("executeControl", "timeStep");
    const label executeInterval =
        dict.getOrDefault<label>("executeInterval", 1);
    if (executeControl != "timeStep" || executeInterval > 1)
    {
        FatalIOErrorInFunction(dict)
            << "time derivatives need executeControl timeStep "
            << "and executeInterval 1, got executeControl "
            << executeControl << " and executeInterval " << executeInterval
            << exit(FatalIOError);
    }

    if (streamInterval_ < 1)
    {
        FatalIOErrorInFunction(dict)
            << "streamInterval must be >= 1, got " << streamInterval_
            << exit(FatalIOError);
    }

    if (rhoRef_ <= 0)
    {
        FatalIOErrorInFunction(dict)
            << "rhoRef must be positive, got " << rhoRef_
            << exit(FatalIOError);
    }

    if (!std::isfinite(double(pressureReference_)))
    {
        FatalIOErrorInFunction(dict)
            << "pressureReference must be finite, got " << pressureReference_
            << exit(FatalIOError);
    }

    if (engineType_ != "SST" && engineType_ != "sst")
    {
        WarningInFunction
            << "engine '" << engineType_ << "' selected,"
            << " aconeko v1 reads SST streams only" << nl;
    }

    return true;
}


bool Foam::functionObjects::adiosCurleWrite::execute()
{
    if (mesh_.moving() || mesh_.changing())
    {
        FatalErrorInFunction
            << "mesh motion or topology changes are unsupported, "
            << "the Curle source geometry is written once"
            << exit(FatalError);
    }

    const label tstep = time_.timeIndex();

    const bool isWriteStep = (tstep % streamInterval_) == 0;
    const bool isPreWriteStep = ((tstep + 1) % streamInterval_) == 0;
    const bool isPrePreviousStep =
        ((tstep + 2) % streamInterval_) == 0;

    if (!isWriteStep && !isPreWriteStep && !isPrePreviousStep)
    {
        return true;
    }

    initStreamIfNeeded();

    samplePressure(p_);
    const double t = double(time_.timeOutputValue());

    if (isWriteStep)
    {
        computePDot(t, tstep);
        writeTimestep(tstep, t, double(time_.deltaTValue()));
    }

    if (haveOldSample_)
    {
        pOlder_ = pOld_;
        olderSampleTime_ = oldSampleTime_;
        olderSampleTimeIndex_ = oldSampleTimeIndex_;
        haveOlderSample_ = true;
    }
    pOld_ = p_;
    oldSampleTime_ = t;
    oldSampleTimeIndex_ = tstep;
    haveOldSample_ = true;

    return true;
}


bool Foam::functionObjects::adiosCurleWrite::write()
{
    return true;
}


bool Foam::functionObjects::adiosCurleWrite::end()
{
    finaliseStream();
    return true;
}


// ************************************************************************* //
