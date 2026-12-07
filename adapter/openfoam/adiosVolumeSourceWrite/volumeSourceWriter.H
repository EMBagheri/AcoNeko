// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Eman Bagheri
#ifndef ACONEKO_OPENFOAM_VOLUME_SOURCE_WRITER_H
#define ACONEKO_OPENFOAM_VOLUME_SOURCE_WRITER_H

#ifndef OMPI_SKIP_MPICXX
#define OMPI_SKIP_MPICXX 1
#endif
#ifndef MPICH_SKIP_MPICXX
#define MPICH_SKIP_MPICXX 1
#endif
#include <mpi.h>

#include "volumeSourceContract.H"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace aconeko::volume
{

struct SourceAttributes
{
    std::int64_t expectedDynamicSteps{0};
    double sourceDt{0.0};
    double timeOrigin{0.0};
    double fixedDtTolerance{1.0e-13};
    std::int64_t producerRankCount{1};
    std::int64_t nelGlobal{0};
    std::int64_t regionCount{0};
    double rho0{0.0};
    double c0{0.0};
    std::string meshFingerprint;
    std::string windowFingerprint;
    std::string derivativeScheme;
    std::string gradientScheme;
    bool gradients{true};
};

struct StaticSlab
{
    std::size_t globalCount{0};
    std::size_t offset{0};
    std::vector<std::int64_t> elementGid;
    std::vector<std::int64_t> pointGid;
    std::vector<double> x;
    std::vector<double> y;
    std::vector<double> z;
    std::vector<double> volume;
    std::vector<double> window;
};

struct StaticMetadata
{
    std::vector<std::int32_t> regionType;
    std::vector<std::int32_t> regionId;
    std::vector<double> boxMin;
    std::vector<double> boxMax;
    std::vector<double> sphereCenter;
    std::vector<double> sphereRadius;
    std::vector<double> windowCore;
    std::vector<double> windowWidth;
    std::vector<std::int64_t> regionElementOffsets;
    std::vector<std::int64_t> regionElementGid;
    std::vector<std::int32_t> derivativeStencilLayers;
};

struct DynamicSlab
{
    std::int64_t sequenceIndex{0};
    std::int64_t producerStep{0};
    double time{0.0};
    double sourceDt{0.0};
    std::vector<double> source;
    std::vector<double> h;
    std::vector<double> integralSource;
    std::vector<double> integralH;
    std::vector<std::uint64_t> crc64;
    std::vector<double> sourceGradient;
    std::vector<double> hXGradient;
    std::vector<double> hYGradient;
    std::vector<double> hZGradient;
};

struct WriterOptions
{
    std::string fileName{"volume_source.bp"};
};

class VolumeSourceWriter
{
    class Implementation;
    std::unique_ptr<Implementation> implementation_;

public:
    VolumeSourceWriter
    (
        MPI_Comm communicator,
        SourceAttributes attributes,
        StaticSlab staticSlab,
        StaticMetadata metadata,
        WriterOptions options
    );

    VolumeSourceWriter(const VolumeSourceWriter&) = delete;
    VolumeSourceWriter& operator=(const VolumeSourceWriter&) = delete;
    ~VolumeSourceWriter();

    void write(const DynamicSlab& slab);
    void closeWithEnd();
    void abortClose() noexcept;
};

} // namespace aconeko::volume

#endif
