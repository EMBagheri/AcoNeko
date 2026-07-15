// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Eman Bagheri
#include "permeableContract.H"

#include <adios2.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

namespace aconeko::permeable
{
namespace
{

class MpiError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

class Adios2Error : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

class StateError : public std::logic_error
{
public:
    using std::logic_error::logic_error;
};

std::string mpiDiagnostic(const int code)
{
    std::array<char, MPI_MAX_ERROR_STRING> buffer{};
    int length = 0;
    if (MPI_Error_string(code, buffer.data(), &length) != MPI_SUCCESS
        || length <= 0)
    {
        return "MPI error code " + std::to_string(code);
    }
    return std::string(buffer.data(), static_cast<std::size_t>(length));
}

void checkMpi(const int code, const char* operation)
{
    if (code != MPI_SUCCESS)
    {
        throw MpiError(
            std::string(operation) + " failed: " + mpiDiagnostic(code));
    }
}

struct MpiLayout
{
    int rank{0};
    int rankCount{1};
};

std::uint64_t floorBoundary(
    const std::uint64_t globalCount,
    const int rank,
    const int rankCount)
{
    const auto count = static_cast<std::uint64_t>(rankCount);
    const auto position = static_cast<std::uint64_t>(rank);
    return (globalCount / count) * position
        + ((globalCount % count) * position) / count;
}

MpiLayout validateMpiLayout(
    const MPI_Comm communicator,
    const StaticSlab& slab)
{
    if (communicator == MPI_COMM_NULL)
    {
        throw std::invalid_argument("writer communicator is MPI_COMM_NULL");
    }
    int initialized = 0;
    int finalized = 0;
    checkMpi(MPI_Initialized(&initialized), "MPI_Initialized");
    checkMpi(MPI_Finalized(&finalized), "MPI_Finalized");
    if (initialized == 0 || finalized != 0)
    {
        throw std::invalid_argument(
            "writer requires initialized, non-finalized MPI");
    }

    MpiLayout layout;
    checkMpi(MPI_Comm_rank(communicator, &layout.rank), "MPI_Comm_rank");
    checkMpi(
        MPI_Comm_size(communicator, &layout.rankCount), "MPI_Comm_size");
    if (layout.rankCount < 1 || layout.rank < 0
        || layout.rank >= layout.rankCount)
    {
        throw MpiError("MPI communicator returned an invalid rank layout");
    }
    if (static_cast<std::uint64_t>(layout.rankCount)
        > std::numeric_limits<std::uint64_t>::max() / 4)
    {
        throw std::invalid_argument("MPI rank count overflows meta shape");
    }

    const auto localCount = static_cast<std::uint64_t>(slab.count);
    const auto globalCount = static_cast<std::uint64_t>(slab.globalCount);
    std::uint64_t reducedCount = 0;
    checkMpi(
        MPI_Allreduce(
            &localCount,
            &reducedCount,
            1,
            MPI_UINT64_T,
            MPI_SUM,
            communicator),
        "MPI_Allreduce(static count)");
    if (reducedCount != globalCount)
    {
        throw std::invalid_argument(
            "sum of static local counts does not equal global_count");
    }

    std::uint64_t prefix = 0;
    checkMpi(
        MPI_Exscan(
            &localCount,
            &prefix,
            1,
            MPI_UINT64_T,
            MPI_SUM,
            communicator),
        "MPI_Exscan(static count)");
    if (layout.rank == 0)
    {
        prefix = 0;
    }
    if (prefix != static_cast<std::uint64_t>(slab.offset))
    {
        throw std::invalid_argument(
            "static offset does not equal the MPI rank-prefix count");
    }

    const auto expectedStart = floorBoundary(
        globalCount, layout.rank, layout.rankCount);
    const auto expectedStop = floorBoundary(
        globalCount, layout.rank + 1, layout.rankCount);
    if (static_cast<std::uint64_t>(slab.offset) != expectedStart
        || localCount != expectedStop - expectedStart)
    {
        throw std::invalid_argument(
            "static slab does not use the contract floor-boundary decomposition");
    }
    return layout;
}

struct WriterOptions
{
    std::string ioName{"permeable_fwh_insitu_io"};
    std::string streamName{"PermeableFwhStream"};
    std::string dataTransport;
};

WriterOptions materializeOptions(
    const aconeko_permeable_writer_options* options)
{
    WriterOptions result;
    if (options == nullptr)
    {
        return result;
    }
    if (options->io_name != nullptr && options->io_name[0] != '\0')
    {
        result.ioName = options->io_name;
    }
    if (options->stream_name != nullptr && options->stream_name[0] != '\0')
    {
        result.streamName = options->stream_name;
    }
    if (options->data_transport != nullptr
        && options->data_transport[0] != '\0')
    {
        result.dataTransport = options->data_transport;
    }
    if (result.ioName.empty() || result.streamName.empty())
    {
        throw std::invalid_argument(
            "ADIOS2 IO and stream names must not be empty");
    }
    return result;
}

class WriterImplementation
{
public:
    static std::unique_ptr<WriterImplementation> create(
        const MPI_Comm communicator,
        ContractMetadata contract,
        const StaticSlab& staticSlab,
        WriterOptions options,
        const MpiLayout layout)
    {
        auto writer = std::unique_ptr<WriterImplementation>(
            new WriterImplementation(
                std::move(contract),
                staticSlab,
                std::move(options),
                layout));
        try
        {
            checkMpi(
                MPI_Comm_dup(communicator, &writer->communicator_),
                "MPI_Comm_dup(writer)");
            writer->initialize(staticSlab);
        }
        catch (...)
        {
            writer->abortCloseNoThrow();
            throw;
        }
        return writer;
    }

    WriterImplementation(const WriterImplementation&) = delete;
    WriterImplementation& operator=(const WriterImplementation&) = delete;

    ~WriterImplementation()
    {
        abortCloseNoThrow();
    }

    void write(const DynamicSlab& slab)
    {
        if (closed_ || !opened_ || !staticPublished_)
        {
            throw StateError("permeable writer is not open");
        }
        if (slab.localCount != localCount_)
        {
            throw std::invalid_argument(
                "dynamic local_count does not match the static slab count");
        }

        /* Check every field before the step begins */
        validateDynamicSlab(slab, &contract_.densityPolicy);
        validateMetadataAgreement(slab);
        constexpr std::uint64_t maximumExactFloat64Integer =
            static_cast<std::uint64_t>(1) << 53;
        if (writeCount_ >= maximumExactFloat64Integer)
        {
            throw StateError(
                "dynamic write count is no longer exactly representable as float64");
        }
        const auto nextWriteCount = writeCount_ + 1;
        const std::array<double, 4> metadata{
            slab.time,
            slab.sampleDt,
            static_cast<double>(slab.tstep),
            static_cast<double>(nextWriteCount)};

        try
        {
            beginStep("dynamic");
            put(varP_, slab.p);
            put(varPDot_, slab.pDot);
            put(varUx_, slab.ux);
            put(varUy_, slab.uy);
            put(varUz_, slab.uz);
            put(varUDotx_, slab.uDotx);
            put(varUDoty_, slab.uDoty);
            put(varUDotz_, slab.uDotz);
            put(varRho_, slab.rho);
            put(varRhoDot_, slab.rhoDot);
            engine_.Put(varMeta_, metadata.data(), adios2::Mode::Sync);
            engine_.EndStep();
        }
        catch (const std::exception& error)
        {
            throw Adios2Error(
                std::string("ADIOS2 dynamic step failed: ") + error.what());
        }
        writeCount_ = nextWriteCount;
    }

    void close()
    {
        if (closed_)
        {
            return;
        }
        if (opened_ && !finalMarkerPublished_)
        {
            const std::array<double, 4> finalMarker{0.0, 0.0, -1.0, -1.0};
            try
            {
                beginStep("final marker");
                engine_.Put(
                    varMeta_, finalMarker.data(), adios2::Mode::Sync);
                engine_.EndStep();
                finalMarkerPublished_ = true;
            }
            catch (const std::exception& error)
            {
                throw Adios2Error(
                    std::string("ADIOS2 final marker failed: ")
                    + error.what());
            }
        }
        if (opened_)
        {
            try
            {
                engine_.Close();
            }
            catch (const std::exception& error)
            {
                throw Adios2Error(
                    std::string("ADIOS2 writer close failed: ")
                    + error.what());
            }
            opened_ = false;
            engine_ = adios2::Engine();
        }

        io_ = adios2::IO();
        adios_.reset();
        if (communicator_ != MPI_COMM_NULL)
        {
            const int result = MPI_Comm_free(&communicator_);
            if (result != MPI_SUCCESS)
            {
                communicator_ = MPI_COMM_NULL;
                throw MpiError(
                    "MPI_Comm_free(writer) failed: "
                    + mpiDiagnostic(result));
            }
        }
        closed_ = true;
    }

private:
    WriterImplementation(
        ContractMetadata contract,
        const StaticSlab& staticSlab,
        WriterOptions options,
        const MpiLayout layout)
        : contract_(std::move(contract)),
          options_(std::move(options)),
          globalCount_(staticSlab.globalCount),
          offset_(staticSlab.offset),
          localCount_(staticSlab.count),
          rank_(layout.rank),
          rankCount_(layout.rankCount)
    {
    }

    void initialize(const StaticSlab& staticSlab)
    {
        try
        {
            adios_ = std::make_unique<adios2::ADIOS>(communicator_);
            io_ = adios_->DeclareIO(options_.ioName);
            io_.SetEngine("SST");
            io_.SetParameter("RendezvousReaderCount", "1");
            io_.SetParameter("QueueLimit", "1");
            io_.SetParameter("QueueFullPolicy", "Block");
            if (!options_.dataTransport.empty())
            {
                io_.SetParameter("DataTransport", options_.dataTransport);
            }

            defineAttributes();
            defineVariables();
            engine_ = io_.Open(options_.streamName, adios2::Mode::Write);
            opened_ = true;
            publishStatic(staticSlab);
        }
        catch (const Adios2Error&)
        {
            throw;
        }
        catch (const std::exception& error)
        {
            throw Adios2Error(
                std::string("ADIOS2 writer initialization failed: ")
                + error.what());
        }
    }

    void defineAttributes()
    {
        io_.DefineAttribute<std::string>("contract_name", contractName);
        io_.DefineAttribute<std::string>(
            "contract_version",
            contract_.boxOpenFaces.empty()
                ? contractVersion
                : openFacesContractVersion);
        io_.DefineAttribute<std::string>(
            "contract_real_type", contractRealType);
        io_.DefineAttribute<std::string>("index_order", contractIndexOrder);

        io_.DefineAttribute<std::int32_t>(
            "surface_count",
            static_cast<std::int32_t>(contract_.surfaceIds.size()));
        io_.DefineAttribute<std::int32_t>(
            "surface_ids",
            contract_.surfaceIds.data(),
            contract_.surfaceIds.size());
        io_.DefineAttribute<std::int32_t>(
            "surface_types",
            contract_.surfaceTypes.data(),
            contract_.surfaceTypes.size());
        io_.DefineAttribute<std::int64_t>(
            "surface_offsets",
            contract_.surfaceOffsets.data(),
            contract_.surfaceOffsets.size());

        if (contract_.hasSphere)
        {
            io_.DefineAttribute<std::int32_t>(
                "sphere_surface_id", contract_.sphereSurfaceId);
            io_.DefineAttribute<double>(
                "sphere_center",
                contract_.sphereCenter.data(),
                contract_.sphereCenter.size());
            io_.DefineAttribute<double>(
                "sphere_radius", contract_.sphereRadius);
            io_.DefineAttribute<std::int32_t>(
                "sphere_n_points", contract_.sphereNPoints);
        }

        io_.DefineAttribute<std::int32_t>(
            "box_count",
            static_cast<std::int32_t>(contract_.boxSurfaceIds.size()));
        if (!contract_.boxSurfaceIds.empty())
        {
            io_.DefineAttribute<std::int32_t>(
                "box_surface_ids",
                contract_.boxSurfaceIds.data(),
                contract_.boxSurfaceIds.size());
            io_.DefineAttribute<double>(
                "box_min_corners",
                contract_.boxMinCorners.data(),
                contract_.boxMinCorners.size());
            io_.DefineAttribute<double>(
                "box_max_corners",
                contract_.boxMaxCorners.data(),
                contract_.boxMaxCorners.size());
            io_.DefineAttribute<std::int32_t>(
                "box_resolutions",
                contract_.boxResolutions.data(),
                contract_.boxResolutions.size());
            if (!contract_.boxOpenFaces.empty())
            {
                io_.DefineAttribute<std::int32_t>(
                    "box_open_faces",
                    contract_.boxOpenFaces.data(),
                    contract_.boxOpenFaces.size());
            }
        }
        io_.DefineAttribute<std::string>(
            "box_quadrature", cellCenteredMidpoint);
        io_.DefineAttribute<std::string>(
            "density_policy", contract_.densityPolicy);
        io_.DefineAttribute<double>(
            "pressure_reference", contract_.pressureReference);
    }

    template<class Value>
    adios2::Variable<Value> definePointVariable(const char* name)
    {
        return io_.DefineVariable<Value>(
            name,
            adios2::Dims{globalCount_},
            adios2::Dims{offset_},
            adios2::Dims{localCount_},
            adios2::ConstantDims);
    }

    void defineVariables()
    {
        varX_ = definePointVariable<double>("x");
        varY_ = definePointVariable<double>("y");
        varZ_ = definePointVariable<double>("z");
        varNx_ = definePointVariable<double>("nx");
        varNy_ = definePointVariable<double>("ny");
        varNz_ = definePointVariable<double>("nz");
        varArea_ = definePointVariable<double>("area");
        varSurfaceId_ = definePointVariable<std::int32_t>("surface_id");

        varP_ = definePointVariable<double>("p");
        varPDot_ = definePointVariable<double>("p_dot");
        varUx_ = definePointVariable<double>("u_x");
        varUy_ = definePointVariable<double>("u_y");
        varUz_ = definePointVariable<double>("u_z");
        varUDotx_ = definePointVariable<double>("u_dot_x");
        varUDoty_ = definePointVariable<double>("u_dot_y");
        varUDotz_ = definePointVariable<double>("u_dot_z");
        varRho_ = definePointVariable<double>("rho");
        varRhoDot_ = definePointVariable<double>("rho_dot");

        const auto metaGlobalCount = static_cast<std::size_t>(4)
            * static_cast<std::size_t>(rankCount_);
        const auto metaOffset = static_cast<std::size_t>(4)
            * static_cast<std::size_t>(rank_);
        varMeta_ = io_.DefineVariable<double>(
            "meta",
            adios2::Dims{metaGlobalCount},
            adios2::Dims{metaOffset},
            adios2::Dims{4},
            adios2::ConstantDims);
    }

    void publishStatic(const StaticSlab& slab)
    {
        beginStep("static");
        put(varX_, slab.x);
        put(varY_, slab.y);
        put(varZ_, slab.z);
        put(varNx_, slab.nx);
        put(varNy_, slab.ny);
        put(varNz_, slab.nz);
        put(varArea_, slab.area);
        if (localCount_ != 0)
        {
            engine_.Put(
                varSurfaceId_, slab.surfaceId.data, adios2::Mode::Sync);
        }
        engine_.EndStep();
        staticPublished_ = true;
    }

    void beginStep(const char* label)
    {
        const auto status = engine_.BeginStep();
        if (status != adios2::StepStatus::OK)
        {
            throw std::runtime_error(
                std::string(label) + " BeginStep returned status "
                + std::to_string(static_cast<int>(status)));
        }
    }

    void put(
        const adios2::Variable<double>& variable,
        const DoubleView values)
    {
        if (localCount_ != 0)
        {
            engine_.Put(variable, values.data, adios2::Mode::Sync);
        }
    }

    void validateMetadataAgreement(const DynamicSlab& slab) const
    {
        const std::array<double, 2> local{slab.time, slab.sampleDt};
        std::array<double, 2> minimum{};
        std::array<double, 2> maximum{};
        checkMpi(
            MPI_Allreduce(
                local.data(),
                minimum.data(),
                static_cast<int>(local.size()),
                MPI_DOUBLE,
                MPI_MIN,
                communicator_),
            "MPI_Allreduce(dynamic metadata minimum)");
        checkMpi(
            MPI_Allreduce(
                local.data(),
                maximum.data(),
                static_cast<int>(local.size()),
                MPI_DOUBLE,
                MPI_MAX,
                communicator_),
            "MPI_Allreduce(dynamic metadata maximum)");
        std::int64_t minimumStep = 0;
        std::int64_t maximumStep = 0;
        checkMpi(
            MPI_Allreduce(
                &slab.tstep,
                &minimumStep,
                1,
                MPI_INT64_T,
                MPI_MIN,
                communicator_),
            "MPI_Allreduce(tstep minimum)");
        checkMpi(
            MPI_Allreduce(
                &slab.tstep,
                &maximumStep,
                1,
                MPI_INT64_T,
                MPI_MAX,
                communicator_),
            "MPI_Allreduce(tstep maximum)");
        if (minimum != maximum || minimumStep != maximumStep)
        {
            throw std::invalid_argument(
                "dynamic metadata is inconsistent across writer ranks");
        }
    }

    void abortCloseNoThrow() noexcept
    {
        if (opened_)
        {
            try
            {
                engine_.Close();
            }
            catch (...)
            {
            }
            opened_ = false;
        }
        engine_ = adios2::Engine();
        io_ = adios2::IO();
        adios_.reset();
        if (communicator_ != MPI_COMM_NULL)
        {
            int finalized = 1;
            if (MPI_Finalized(&finalized) == MPI_SUCCESS && finalized == 0)
            {
                static_cast<void>(MPI_Comm_free(&communicator_));
            }
            communicator_ = MPI_COMM_NULL;
        }
        closed_ = true;
    }

    ContractMetadata contract_;
    WriterOptions options_;
    std::size_t globalCount_{0};
    std::size_t offset_{0};
    std::size_t localCount_{0};
    int rank_{0};
    int rankCount_{1};
    MPI_Comm communicator_{MPI_COMM_NULL};

    std::unique_ptr<adios2::ADIOS> adios_;
    adios2::IO io_;
    adios2::Engine engine_;

    adios2::Variable<double> varX_;
    adios2::Variable<double> varY_;
    adios2::Variable<double> varZ_;
    adios2::Variable<double> varNx_;
    adios2::Variable<double> varNy_;
    adios2::Variable<double> varNz_;
    adios2::Variable<double> varArea_;
    adios2::Variable<std::int32_t> varSurfaceId_;
    adios2::Variable<double> varP_;
    adios2::Variable<double> varPDot_;
    adios2::Variable<double> varUx_;
    adios2::Variable<double> varUy_;
    adios2::Variable<double> varUz_;
    adios2::Variable<double> varUDotx_;
    adios2::Variable<double> varUDoty_;
    adios2::Variable<double> varUDotz_;
    adios2::Variable<double> varRho_;
    adios2::Variable<double> varRhoDot_;
    adios2::Variable<double> varMeta_;

    std::uint64_t writeCount_{0};
    bool opened_{false};
    bool staticPublished_{false};
    bool finalMarkerPublished_{false};
    bool closed_{false};
};

} // namespace
} // namespace aconeko::permeable

struct aconeko_permeable_writer
{
    std::unique_ptr<aconeko::permeable::WriterImplementation> implementation;
};

namespace
{

aconeko_permeable_status fail(
    const aconeko_permeable_status status,
    const std::string_view message,
    char* errorMessage,
    const std::size_t errorMessageCapacity)
{
    aconeko::permeable::copyErrorMessage(
        errorMessage, errorMessageCapacity, message);
    return status;
}

void clearError(
    char* errorMessage,
    const std::size_t errorMessageCapacity)
{
    if (errorMessage != nullptr && errorMessageCapacity != 0)
    {
        errorMessage[0] = '\0';
    }
}

} // namespace

extern "C" aconeko_permeable_status aconeko_permeable_writer_open(
    const MPI_Comm communicator,
    const aconeko_permeable_contract* contract,
    const aconeko_permeable_static_slab* staticSlab,
    const aconeko_permeable_writer_options* options,
    aconeko_permeable_writer** writer,
    char* errorMessage,
    const size_t errorMessageCapacity) noexcept
{
    clearError(errorMessage, errorMessageCapacity);
    if (writer == nullptr)
    {
        return fail(
            ACONEKO_PERMEABLE_INVALID_ARGUMENT,
            "writer output pointer is null",
            errorMessage,
            errorMessageCapacity);
    }
    *writer = nullptr;
    if (contract == nullptr || staticSlab == nullptr)
    {
        return fail(
            ACONEKO_PERMEABLE_INVALID_ARGUMENT,
            "contract and static slab pointers must not be null",
            errorMessage,
            errorMessageCapacity);
    }

    try
    {
        auto metadata = aconeko::permeable::materializeContract(*contract);
        const auto slab =
            aconeko::permeable::materializeStaticSlab(*staticSlab);
        const auto writerOptions =
            aconeko::permeable::materializeOptions(options);

        /* Check the contract and the static slab before any MPI call */
        aconeko::permeable::validateStaticSlab(metadata, slab);
        const auto layout =
            aconeko::permeable::validateMpiLayout(communicator, slab);
        auto implementation =
            aconeko::permeable::WriterImplementation::create(
                communicator,
                std::move(metadata),
                slab,
                writerOptions,
                layout);
        auto result = std::make_unique<aconeko_permeable_writer>();
        result->implementation = std::move(implementation);
        *writer = result.release();
        return ACONEKO_PERMEABLE_OK;
    }
    catch (const aconeko::permeable::MpiError& error)
    {
        return fail(
            ACONEKO_PERMEABLE_MPI_ERROR,
            error.what(), errorMessage, errorMessageCapacity);
    }
    catch (const aconeko::permeable::Adios2Error& error)
    {
        return fail(
            ACONEKO_PERMEABLE_ADIOS2_ERROR,
            error.what(), errorMessage, errorMessageCapacity);
    }
    catch (const std::invalid_argument& error)
    {
        return fail(
            ACONEKO_PERMEABLE_INVALID_ARGUMENT,
            error.what(), errorMessage, errorMessageCapacity);
    }
    catch (const std::bad_alloc& error)
    {
        return fail(
            ACONEKO_PERMEABLE_INTERNAL_ERROR,
            error.what(), errorMessage, errorMessageCapacity);
    }
    catch (const std::exception& error)
    {
        return fail(
            ACONEKO_PERMEABLE_INTERNAL_ERROR,
            error.what(), errorMessage, errorMessageCapacity);
    }
    catch (...)
    {
        return fail(
            ACONEKO_PERMEABLE_INTERNAL_ERROR,
            "unknown exception while opening permeable writer",
            errorMessage,
            errorMessageCapacity);
    }
}

extern "C" aconeko_permeable_status aconeko_permeable_writer_write(
    aconeko_permeable_writer* writer,
    const aconeko_permeable_dynamic_slab* dynamicSlab,
    char* errorMessage,
    const size_t errorMessageCapacity) noexcept
{
    clearError(errorMessage, errorMessageCapacity);
    if (writer == nullptr || writer->implementation == nullptr)
    {
        return fail(
            ACONEKO_PERMEABLE_INVALID_STATE,
            "permeable writer handle is null",
            errorMessage,
            errorMessageCapacity);
    }
    if (dynamicSlab == nullptr)
    {
        return fail(
            ACONEKO_PERMEABLE_INVALID_ARGUMENT,
            "dynamic slab pointer is null",
            errorMessage,
            errorMessageCapacity);
    }
    try
    {
        const auto slab =
            aconeko::permeable::materializeDynamicSlab(*dynamicSlab);
        writer->implementation->write(slab);
        return ACONEKO_PERMEABLE_OK;
    }
    catch (const aconeko::permeable::MpiError& error)
    {
        return fail(
            ACONEKO_PERMEABLE_MPI_ERROR,
            error.what(), errorMessage, errorMessageCapacity);
    }
    catch (const aconeko::permeable::Adios2Error& error)
    {
        return fail(
            ACONEKO_PERMEABLE_ADIOS2_ERROR,
            error.what(), errorMessage, errorMessageCapacity);
    }
    catch (const aconeko::permeable::StateError& error)
    {
        return fail(
            ACONEKO_PERMEABLE_INVALID_STATE,
            error.what(), errorMessage, errorMessageCapacity);
    }
    catch (const std::invalid_argument& error)
    {
        return fail(
            ACONEKO_PERMEABLE_INVALID_ARGUMENT,
            error.what(), errorMessage, errorMessageCapacity);
    }
    catch (const std::exception& error)
    {
        return fail(
            ACONEKO_PERMEABLE_INTERNAL_ERROR,
            error.what(), errorMessage, errorMessageCapacity);
    }
    catch (...)
    {
        return fail(
            ACONEKO_PERMEABLE_INTERNAL_ERROR,
            "unknown exception while writing permeable step",
            errorMessage,
            errorMessageCapacity);
    }
}

extern "C" aconeko_permeable_status aconeko_permeable_writer_close(
    aconeko_permeable_writer* writer,
    char* errorMessage,
    const size_t errorMessageCapacity) noexcept
{
    clearError(errorMessage, errorMessageCapacity);
    if (writer == nullptr || writer->implementation == nullptr)
    {
        return ACONEKO_PERMEABLE_OK;
    }
    try
    {
        writer->implementation->close();
        return ACONEKO_PERMEABLE_OK;
    }
    catch (const aconeko::permeable::MpiError& error)
    {
        return fail(
            ACONEKO_PERMEABLE_MPI_ERROR,
            error.what(), errorMessage, errorMessageCapacity);
    }
    catch (const aconeko::permeable::Adios2Error& error)
    {
        return fail(
            ACONEKO_PERMEABLE_ADIOS2_ERROR,
            error.what(), errorMessage, errorMessageCapacity);
    }
    catch (const std::exception& error)
    {
        return fail(
            ACONEKO_PERMEABLE_INTERNAL_ERROR,
            error.what(), errorMessage, errorMessageCapacity);
    }
    catch (...)
    {
        return fail(
            ACONEKO_PERMEABLE_INTERNAL_ERROR,
            "unknown exception while closing permeable writer",
            errorMessage,
            errorMessageCapacity);
    }
}

extern "C" aconeko_permeable_status aconeko_permeable_writer_destroy(
    aconeko_permeable_writer** writer,
    char* errorMessage,
    const size_t errorMessageCapacity) noexcept
{
    clearError(errorMessage, errorMessageCapacity);
    if (writer == nullptr || *writer == nullptr)
    {
        return ACONEKO_PERMEABLE_OK;
    }
    const auto status = aconeko_permeable_writer_close(
        *writer, errorMessage, errorMessageCapacity);
    delete *writer;
    *writer = nullptr;
    return status;
}
