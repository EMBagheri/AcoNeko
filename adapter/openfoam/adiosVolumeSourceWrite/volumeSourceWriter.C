// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Eman Bagheri
#include "volumeSourceWriter.H"

#include <adios2.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace aconeko::volume
{
namespace
{

void checkMpi(const int status, const char* operation)
{
    if (status != MPI_SUCCESS)
    {
        std::array<char, MPI_MAX_ERROR_STRING> buffer{};
        int length = 0;
        MPI_Error_string(status, buffer.data(), &length);
        throw std::runtime_error
        (
            std::string(operation) + " failed: "
          + std::string(buffer.data(), static_cast<std::size_t>(std::max(0, length)))
        );
    }
}

template<class Value>
void requireSize
(
    const std::vector<Value>& values,
    const std::size_t expected,
    const char* name
)
{
    if (values.size() != expected)
    {
        throw std::invalid_argument
        (
            std::string("volume-source field '") + name + "' has "
          + std::to_string(values.size()) + " values, expected "
          + std::to_string(expected)
        );
    }
}

template<class Value>
void requireFinite(const std::vector<Value>& values, const char* name)
{
    for (std::size_t index = 0; index < values.size(); ++index)
    {
        if (!std::isfinite(static_cast<double>(values[index])))
        {
            throw std::invalid_argument
            (
                std::string("volume-source field '") + name
              + "' contains a non-finite value at local index "
              + std::to_string(index)
            );
        }
    }
}

void validateStatic
(
    const SourceAttributes& attributes,
    const StaticSlab& slab,
    const StaticMetadata& metadata,
    const int rank
)
{
    if
    (
        attributes.expectedDynamicSteps < 1
     || !std::isfinite(attributes.sourceDt)
     || attributes.sourceDt <= 0.0
     || !std::isfinite(attributes.timeOrigin)
     || !std::isfinite(attributes.fixedDtTolerance)
     || attributes.fixedDtTolerance <= 0.0
     || attributes.producerRankCount < 1
     || attributes.nelGlobal < 1
     || attributes.regionCount < 1
     || !std::isfinite(attributes.rho0)
     || attributes.rho0 <= 0.0
     || !std::isfinite(attributes.c0)
     || attributes.c0 <= 0.0
     || attributes.meshFingerprint.size() != 64
     || attributes.windowFingerprint.size() != 64
     || attributes.derivativeScheme.empty()
     || attributes.gradientScheme.empty()
    )
    {
        throw std::invalid_argument("invalid volume-source attributes");
    }
    if
    (
        slab.globalCount != static_cast<std::size_t>(attributes.nelGlobal)
     || slab.offset > slab.globalCount
     || slab.elementGid.size() > slab.globalCount - slab.offset
    )
    {
        throw std::invalid_argument("invalid canonical static slab range");
    }
    const std::size_t count = slab.elementGid.size();
    requireSize(slab.pointGid, count, "point_gid");
    requireSize(slab.x, count, "x");
    requireSize(slab.y, count, "y");
    requireSize(slab.z, count, "z");
    requireSize(slab.volume, count, "w_jacobian");
    requireSize(slab.window, count, "window_value");
    requireFinite(slab.x, "x");
    requireFinite(slab.y, "y");
    requireFinite(slab.z, "z");
    requireFinite(slab.volume, "w_jacobian");
    requireFinite(slab.window, "window_value");
    for (std::size_t index = 0; index < count; ++index)
    {
        if
        (
            slab.elementGid[index] < 0
         || slab.pointGid[index] < 0
         || slab.volume[index] <= 0.0
         || slab.window[index] < 0.0
         || slab.window[index] > 1.0
        )
        {
            throw std::invalid_argument("invalid one-point static value");
        }
    }

    const std::size_t regions = static_cast<std::size_t>(attributes.regionCount);
    const std::size_t memberships = metadata.regionElementGid.size();
    if (rank == 0)
    {
        requireSize(metadata.regionType, regions, "region_type");
        requireSize(metadata.regionId, regions, "region_id");
        requireSize(metadata.boxMin, 3 * regions, "box_min");
        requireSize(metadata.boxMax, 3 * regions, "box_max");
        requireSize(metadata.sphereCenter, 3 * regions, "sphere_center");
        requireSize(metadata.sphereRadius, regions, "sphere_radius");
        requireSize(metadata.windowCore, 3 * regions, "window_core");
        requireSize(metadata.windowWidth, 3 * regions, "window_width");
        requireSize
        (
            metadata.regionElementOffsets,
            regions + 1,
            "region_element_offsets"
        );
        requireSize
        (
            metadata.derivativeStencilLayers,
            3,
            "derivative_stencil_layers"
        );
        if
        (
            metadata.regionElementOffsets.empty()
         || metadata.regionElementOffsets.front() != 0
         || metadata.regionElementOffsets.back()
            != static_cast<std::int64_t>(memberships)
        )
        {
            throw std::invalid_argument("invalid region membership offsets");
        }
    }
}

} // namespace

class VolumeSourceWriter::Implementation
{
    MPI_Comm communicator_{MPI_COMM_NULL};
    int rank_{0};
    int rankCount_{1};
    SourceAttributes attributes_;
    StaticSlab static_;
    StaticMetadata metadata_;
    WriterOptions options_;
    std::unique_ptr<adios2::ADIOS> adios_;
    adios2::IO io_;
    adios2::Engine engine_;

    adios2::Variable<std::int64_t> elementGid_;
    adios2::Variable<std::int64_t> pointGid_;
    adios2::Variable<double> x_;
    adios2::Variable<double> y_;
    adios2::Variable<double> z_;
    adios2::Variable<double> volume_;
    adios2::Variable<double> window_;
    adios2::Variable<std::int32_t> regionType_;
    adios2::Variable<std::int32_t> regionId_;
    adios2::Variable<double> boxMin_;
    adios2::Variable<double> boxMax_;
    adios2::Variable<double> sphereCenter_;
    adios2::Variable<double> sphereRadius_;
    adios2::Variable<double> windowCore_;
    adios2::Variable<double> windowWidth_;
    adios2::Variable<std::int64_t> regionElementOffsets_;
    adios2::Variable<std::int64_t> regionElementGid_;
    adios2::Variable<std::int32_t> derivativeStencilLayers_;

    adios2::Variable<std::int64_t> stepInt_;
    adios2::Variable<double> stepReal_;
    adios2::Variable<double> source_;
    adios2::Variable<double> h_;
    adios2::Variable<double> integralSource_;
    adios2::Variable<double> integralH_;
    adios2::Variable<std::uint64_t> crc64_;
    adios2::Variable<double> sourceGradient_;
    adios2::Variable<double> hXGradient_;
    adios2::Variable<double> hYGradient_;
    adios2::Variable<double> hZGradient_;

    std::int64_t writeCount_{0};
    bool opened_{false};
    bool ended_{false};

    template<class Value>
    adios2::Variable<Value> defineElementVariable
    (
        const char* name,
        const std::vector<std::size_t>& tail
    )
    {
        adios2::Dims shape{static_.globalCount};
        adios2::Dims start{static_.offset};
        adios2::Dims count{static_.elementGid.size()};
        shape.insert(shape.end(), tail.begin(), tail.end());
        start.insert(start.end(), tail.size(), 0);
        count.insert(count.end(), tail.begin(), tail.end());
        return io_.DefineVariable<Value>
        (
            name,
            shape,
            start,
            count,
            adios2::ConstantDims
        );
    }

    template<class Value>
    adios2::Variable<Value> defineGlobalVariable
    (
        const char* name,
        const adios2::Dims& shape
    )
    {
        adios2::Dims start(shape.size(), 0);
        adios2::Dims count(shape);
        if (rank_ != 0)
        {
            // Rank 0 writes the region metadata, count 0 on the other ranks
            count[0] = 0;
        }
        return io_.DefineVariable<Value>
        (
            name,
            shape,
            start,
            count,
            adios2::ConstantDims
        );
    }

    template<class Value>
    void putLocal
    (
        const adios2::Variable<Value>& variable,
        const std::vector<Value>& values
    )
    {
        if (!values.empty())
        {
            engine_.Put(variable, values.data(), adios2::Mode::Sync);
        }
    }

    template<class Value>
    void putRoot
    (
        adios2::Variable<Value>& variable,
        const std::vector<Value>& values,
        const adios2::Dims& count
    )
    {
        if (rank_ == 0)
        {
            (void)count;
            engine_.Put(variable, values.data(), adios2::Mode::Sync);
        }
    }

    void defineAttributes()
    {
        io_.DefineAttribute<std::string>("contract_name", contractName);
        io_.DefineAttribute<std::int64_t>("contract_major", contractMajor);
        io_.DefineAttribute<std::int64_t>("contract_minor", contractMinor);
        io_.DefineAttribute<std::int64_t>("minimum_consumer_minor", 1);
        io_.DefineAttribute<std::string>
        (
            "required_features",
            "[\"exact-step-count\",\"explicit-end\","
            "\"lighthill-ready-source\",\"native-quadrature\","
            "\"static-element-set\"]"
        );
        io_.DefineAttribute<std::string>("producer_kind", producerKind);
        io_.DefineAttribute<std::string>("source_kind", sourceKind);
        io_.DefineAttribute<std::string>("equation_form", equationForm);
        io_.DefineAttribute<std::string>("unknown_kind", unknownKind);
        io_.DefineAttribute<std::string>("source_units", sourceUnits);
        io_.DefineAttribute<std::string>("derivative_locus", derivativeLocus);
        io_.DefineAttribute<std::string>("window_application", windowApplication);
        io_.DefineAttribute<std::string>
        (
            "window_fingerprint",
            attributes_.windowFingerprint
        );
        io_.DefineAttribute<std::int64_t>
        (
            "expected_dynamic_steps",
            attributes_.expectedDynamicSteps
        );
        io_.DefineAttribute<double>("source_dt", attributes_.sourceDt);
        io_.DefineAttribute<double>("time_origin", attributes_.timeOrigin);
        io_.DefineAttribute<double>
        (
            "fixed_dt_tolerance",
            attributes_.fixedDtTolerance
        );
        io_.DefineAttribute<std::int64_t>
        (
            "producer_rank_count",
            attributes_.producerRankCount
        );
        io_.DefineAttribute<std::int64_t>("spatial_dimension", 3);
        io_.DefineAttribute<std::string>("float_type", "float64");
        io_.DefineAttribute<std::int64_t>("nel_global", attributes_.nelGlobal);
        io_.DefineAttribute<std::int64_t>("lx", 1);
        io_.DefineAttribute<std::int64_t>("ly", 1);
        io_.DefineAttribute<std::int64_t>("lz", 1);
        io_.DefineAttribute<std::int64_t>("nq_global", attributes_.nelGlobal);
        io_.DefineAttribute<std::string>("layout_order", layoutOrder);
        io_.DefineAttribute<std::string>
        (
            "mesh_fingerprint",
            attributes_.meshFingerprint
        );
        io_.DefineAttribute<std::int64_t>
        (
            "region_count",
            attributes_.regionCount
        );
        io_.DefineAttribute<std::string>("region_policy", regionPolicy);
        io_.DefineAttribute<double>("rho0", attributes_.rho0);
        io_.DefineAttribute<double>("c0", attributes_.c0);
        io_.DefineAttribute<std::string>
        (
            "derivative_scheme",
            attributes_.derivativeScheme
        );
        io_.DefineAttribute<std::string>
        (
            "temporal_derivative_scheme",
            "none"
        );
        io_.DefineAttribute<std::string>("element_type", elementType);
        io_.DefineAttribute<std::string>
        (
            "gradient_scheme",
            attributes_.gradientScheme
        );
    }

    void defineVariables()
    {
        elementGid_ = defineElementVariable<std::int64_t>("element_gid", {});
        pointGid_ = defineElementVariable<std::int64_t>
        (
            "point_gid", {1, 1, 1}
        );
        x_ = defineElementVariable<double>("x", {1, 1, 1});
        y_ = defineElementVariable<double>("y", {1, 1, 1});
        z_ = defineElementVariable<double>("z", {1, 1, 1});
        volume_ = defineElementVariable<double>("w_jacobian", {1, 1, 1});
        window_ = defineElementVariable<double>("window_value", {1, 1, 1});

        const std::size_t regions = static_cast<std::size_t>(attributes_.regionCount);
        const std::size_t memberships = rank_ == 0
          ? metadata_.regionElementGid.size()
          : 0;
        std::uint64_t membershipCount = memberships;
        checkMpi
        (
            MPI_Bcast
            (
                &membershipCount,
                1,
                MPI_UINT64_T,
                0,
                communicator_
            ),
            "MPI_Bcast(region membership count)"
        );
        regionType_ = defineGlobalVariable<std::int32_t>
        (
            "region_type", {regions}
        );
        regionId_ = defineGlobalVariable<std::int32_t>("region_id", {regions});
        boxMin_ = defineGlobalVariable<double>("box_min", {regions, 3});
        boxMax_ = defineGlobalVariable<double>("box_max", {regions, 3});
        sphereCenter_ = defineGlobalVariable<double>
        (
            "sphere_center", {regions, 3}
        );
        sphereRadius_ = defineGlobalVariable<double>
        (
            "sphere_radius", {regions}
        );
        windowCore_ = defineGlobalVariable<double>("window_core", {regions, 3});
        windowWidth_ = defineGlobalVariable<double>
        (
            "window_width", {regions, 3}
        );
        regionElementOffsets_ = defineGlobalVariable<std::int64_t>
        (
            "region_element_offsets", {regions + 1}
        );
        regionElementGid_ = defineGlobalVariable<std::int64_t>
        (
            "region_element_gid", {static_cast<std::size_t>(membershipCount)}
        );
        derivativeStencilLayers_ = defineGlobalVariable<std::int32_t>
        (
            "derivative_stencil_layers", {3}
        );

        stepInt_ = io_.DefineVariable<std::int64_t>
        (
            "step_int",
            {static_cast<std::size_t>(rankCount_), 3},
            {static_cast<std::size_t>(rank_), 0},
            {1, 3},
            adios2::ConstantDims
        );
        stepReal_ = io_.DefineVariable<double>
        (
            "step_real",
            {static_cast<std::size_t>(rankCount_), 2},
            {static_cast<std::size_t>(rank_), 0},
            {1, 2},
            adios2::ConstantDims
        );
        source_ = defineElementVariable<double>("source", {1, 1, 1});
        h_ = defineElementVariable<double>("lighthill_h", {1, 1, 1, 3});
        integralSource_ = defineElementVariable<double>
        (
            "element_integral_source", {}
        );
        integralH_ = defineElementVariable<double>("element_integral_h", {3});
        crc64_ = defineElementVariable<std::uint64_t>("element_crc64", {});
        if (attributes_.gradients)
        {
            sourceGradient_ = defineElementVariable<double>
            (
                "source_gradient", {3}
            );
            hXGradient_ = defineElementVariable<double>
            (
                "lighthill_h_x_gradient", {3}
            );
            hYGradient_ = defineElementVariable<double>
            (
                "lighthill_h_y_gradient", {3}
            );
            hZGradient_ = defineElementVariable<double>
            (
                "lighthill_h_z_gradient", {3}
            );
        }
    }

    void beginStep(const char* label)
    {
        const adios2::StepStatus status = engine_.BeginStep();
        if (status != adios2::StepStatus::OK)
        {
            throw std::runtime_error
            (
                std::string(label) + " BeginStep returned status "
              + std::to_string(static_cast<int>(status))
            );
        }
    }

    void writeStatic()
    {
        beginStep("static setup");
        putLocal(elementGid_, static_.elementGid);
        putLocal(pointGid_, static_.pointGid);
        putLocal(x_, static_.x);
        putLocal(y_, static_.y);
        putLocal(z_, static_.z);
        putLocal(volume_, static_.volume);
        putLocal(window_, static_.window);
        const std::size_t regions = static_cast<std::size_t>(attributes_.regionCount);
        putRoot(regionType_, metadata_.regionType, {regions});
        putRoot(regionId_, metadata_.regionId, {regions});
        putRoot(boxMin_, metadata_.boxMin, {regions, 3});
        putRoot(boxMax_, metadata_.boxMax, {regions, 3});
        putRoot(sphereCenter_, metadata_.sphereCenter, {regions, 3});
        putRoot(sphereRadius_, metadata_.sphereRadius, {regions});
        putRoot(windowCore_, metadata_.windowCore, {regions, 3});
        putRoot(windowWidth_, metadata_.windowWidth, {regions, 3});
        putRoot
        (
            regionElementOffsets_,
            metadata_.regionElementOffsets,
            {regions + 1}
        );
        putRoot
        (
            regionElementGid_,
            metadata_.regionElementGid,
            {metadata_.regionElementGid.size()}
        );
        putRoot
        (
            derivativeStencilLayers_,
            metadata_.derivativeStencilLayers,
            {3}
        );
        engine_.EndStep();
    }

    void validateDynamic(const DynamicSlab& slab) const
    {
        const std::size_t count = static_.elementGid.size();
        if
        (
            slab.sequenceIndex != writeCount_
         || slab.sequenceIndex < 0
         || slab.sequenceIndex >= attributes_.expectedDynamicSteps
         || slab.producerStep < 0
         || !std::isfinite(slab.time)
         || !std::isfinite(slab.sourceDt)
         || slab.sourceDt != attributes_.sourceDt
        )
        {
            throw std::invalid_argument("invalid dynamic volume-source header");
        }
        const double expectedTime = attributes_.timeOrigin
          + static_cast<double>(slab.sequenceIndex) * attributes_.sourceDt;
        const double scale = std::max
        ({1.0, std::abs(expectedTime), std::abs(attributes_.sourceDt)});
        if
        (
            std::abs(slab.time - expectedTime)
            > attributes_.fixedDtTolerance * scale
        )
        {
            throw std::invalid_argument(
                "dynamic time does not match time_origin+sequence_index*source_dt");
        }
        requireSize(slab.source, count, "source");
        requireSize(slab.h, 3 * count, "lighthill_h");
        requireSize(slab.integralSource, count, "element_integral_source");
        requireSize(slab.integralH, 3 * count, "element_integral_h");
        requireSize(slab.crc64, count, "element_crc64");
        requireFinite(slab.source, "source");
        requireFinite(slab.h, "lighthill_h");
        requireFinite(slab.integralSource, "element_integral_source");
        requireFinite(slab.integralH, "element_integral_h");
        if (attributes_.gradients)
        {
            requireSize(slab.sourceGradient, 3 * count, "source_gradient");
            requireSize(slab.hXGradient, 3 * count, "lighthill_h_x_gradient");
            requireSize(slab.hYGradient, 3 * count, "lighthill_h_y_gradient");
            requireSize(slab.hZGradient, 3 * count, "lighthill_h_z_gradient");
            requireFinite(slab.sourceGradient, "source_gradient");
            requireFinite(slab.hXGradient, "lighthill_h_x_gradient");
            requireFinite(slab.hYGradient, "lighthill_h_y_gradient");
            requireFinite(slab.hZGradient, "lighthill_h_z_gradient");
        }
        else if
        (
            !slab.sourceGradient.empty()
         || !slab.hXGradient.empty()
         || !slab.hYGradient.empty()
         || !slab.hZGradient.empty()
        )
        {
            throw std::invalid_argument(
                "gradient buffers must be empty when emitGradients is false");
        }
    }

public:
    Implementation
    (
        const MPI_Comm communicator,
        SourceAttributes attributes,
        StaticSlab staticSlab,
        StaticMetadata metadata,
        WriterOptions options
    )
    :
        attributes_(std::move(attributes)),
        static_(std::move(staticSlab)),
        metadata_(std::move(metadata)),
        options_(std::move(options))
    {
        checkMpi(MPI_Comm_dup(communicator, &communicator_), "MPI_Comm_dup(volume writer)");
        try
        {
            checkMpi(MPI_Comm_rank(communicator_, &rank_), "MPI_Comm_rank(volume writer)");
            checkMpi(MPI_Comm_size(communicator_, &rankCount_), "MPI_Comm_size(volume writer)");
            if
            (
                attributes_.producerRankCount != rankCount_
             || options_.fileName.empty()
            )
            {
                throw std::invalid_argument("volume writer rank/options mismatch");
            }
            validateStatic(attributes_, static_, metadata_, rank_);
            const std::uint64_t localCount = static_.elementGid.size();
            std::uint64_t globalCount = 0;
            checkMpi
            (
                MPI_Allreduce
                (
                    &localCount,
                    &globalCount,
                    1,
                    MPI_UINT64_T,
                    MPI_SUM,
                    communicator_
                ),
                "MPI_Allreduce(volume static count)"
            );
            if (globalCount != static_.globalCount)
            {
                throw std::invalid_argument(
                    "volume static writer slabs do not cover nel_global");
            }
            std::uint64_t prefix = 0;
            checkMpi
            (
                MPI_Exscan
                (
                    &localCount,
                    &prefix,
                    1,
                    MPI_UINT64_T,
                    MPI_SUM,
                    communicator_
                ),
                "MPI_Exscan(volume static count)"
            );
            if (rank_ == 0)
            {
                prefix = 0;
            }
            if (prefix != static_.offset)
            {
                throw std::invalid_argument(
                    "volume static writer slabs are not contiguous by rank");
            }

            adios_ = std::make_unique<adios2::ADIOS>(communicator_);
            io_ = adios_->DeclareIO("volume_source_io");
            io_.SetEngine("BP5");
            // No min/max statistics, the region metadata holds NaN entries
            io_.SetParameter("StatsLevel", "0");
            defineAttributes();
            defineVariables();
            engine_ = io_.Open(options_.fileName, adios2::Mode::Write);
            opened_ = true;
            writeStatic();
        }
        catch (...)
        {
            abortClose();
            throw;
        }
    }

    ~Implementation()
    {
        abortClose();
    }

    void write(const DynamicSlab& slab)
    {
        if (!opened_ || ended_)
        {
            throw std::logic_error("volume-source writer is not open");
        }
        validateDynamic(slab);
        const std::array<std::int64_t, 3> stepInt
        {{1, slab.sequenceIndex, slab.producerStep}};
        const std::array<double, 2> stepReal{{slab.time, slab.sourceDt}};
        beginStep("dynamic volume source");
        engine_.Put(stepInt_, stepInt.data(), adios2::Mode::Sync);
        engine_.Put(stepReal_, stepReal.data(), adios2::Mode::Sync);
        putLocal(source_, slab.source);
        putLocal(h_, slab.h);
        if (attributes_.gradients)
        {
            putLocal(sourceGradient_, slab.sourceGradient);
            putLocal(hXGradient_, slab.hXGradient);
            putLocal(hYGradient_, slab.hYGradient);
            putLocal(hZGradient_, slab.hZGradient);
        }
        putLocal(integralSource_, slab.integralSource);
        putLocal(integralH_, slab.integralH);
        putLocal(crc64_, slab.crc64);
        engine_.EndStep();
        ++writeCount_;
    }

    void closeWithEnd()
    {
        if (ended_)
        {
            return;
        }
        if (!opened_)
        {
            throw std::logic_error("volume-source writer is not open");
        }
        if (writeCount_ != attributes_.expectedDynamicSteps)
        {
            throw std::logic_error
            (
                "volume-source end needs exactly "
              + std::to_string(attributes_.expectedDynamicSteps)
              + " dynamic steps, wrote " + std::to_string(writeCount_)
            );
        }
        const std::array<std::int64_t, 3> stepInt
        {{2, attributes_.expectedDynamicSteps, -1}};
        const std::array<double, 2> stepReal
        {{
            attributes_.timeOrigin
          + static_cast<double>(attributes_.expectedDynamicSteps)
            * attributes_.sourceDt,
            attributes_.sourceDt
        }};
        beginStep("volume-source end");
        engine_.Put(stepInt_, stepInt.data(), adios2::Mode::Sync);
        engine_.Put(stepReal_, stepReal.data(), adios2::Mode::Sync);
        engine_.EndStep();
        ended_ = true;
        engine_.Close();
        opened_ = false;
        engine_ = adios2::Engine();
        io_ = adios2::IO();
        adios_.reset();
        if (communicator_ != MPI_COMM_NULL)
        {
            checkMpi(MPI_Comm_free(&communicator_), "MPI_Comm_free(volume writer)");
        }
    }

    void abortClose() noexcept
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
        }
        opened_ = false;
        engine_ = adios2::Engine();
        io_ = adios2::IO();
        adios_.reset();
        if (communicator_ != MPI_COMM_NULL)
        {
            int finalised = 1;
            if (MPI_Finalized(&finalised) == MPI_SUCCESS && finalised == 0)
            {
                MPI_Comm_free(&communicator_);
            }
            communicator_ = MPI_COMM_NULL;
        }
    }
};

VolumeSourceWriter::VolumeSourceWriter
(
    const MPI_Comm communicator,
    SourceAttributes attributes,
    StaticSlab staticSlab,
    StaticMetadata metadata,
    WriterOptions options
)
:
    implementation_
    (
        std::make_unique<Implementation>
        (
            communicator,
            std::move(attributes),
            std::move(staticSlab),
            std::move(metadata),
            std::move(options)
        )
    )
{}

VolumeSourceWriter::~VolumeSourceWriter() = default;

void VolumeSourceWriter::write(const DynamicSlab& slab)
{
    implementation_->write(slab);
}

void VolumeSourceWriter::closeWithEnd()
{
    implementation_->closeWithEnd();
}

void VolumeSourceWriter::abortClose() noexcept
{
    if (implementation_)
    {
        implementation_->abortClose();
    }
}

} // namespace aconeko::volume
