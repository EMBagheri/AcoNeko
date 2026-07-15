// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Eman Bagheri
#ifndef ACONEKO_PERMEABLE_STREAM_H
#define ACONEKO_PERMEABLE_STREAM_H

#ifdef __cplusplus
/* Skip the C++ bindings of mpi.h */
#ifndef OMPI_SKIP_MPICXX
#define OMPI_SKIP_MPICXX 1
#endif
#ifndef MPICH_SKIP_MPICXX
#define MPICH_SKIP_MPICXX 1
#endif
#endif

#include <mpi.h>

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C"
{
#define ACONEKO_PERMEABLE_NOEXCEPT noexcept
#else
#define ACONEKO_PERMEABLE_NOEXCEPT
#endif

/*
 * C interface of libaconekoPermeableStream.
 *
 * The validation and writer functions catch every C++ exception and
 * return a status. A given error_message receives the error text up to
 * error_message_capacity characters. The arrays of the views are only read
 * during the call.
 */

typedef enum aconeko_permeable_status
{
    ACONEKO_PERMEABLE_OK = 0,
    ACONEKO_PERMEABLE_INVALID_ARGUMENT = 1,
    ACONEKO_PERMEABLE_INVALID_STATE = 2,
    ACONEKO_PERMEABLE_MPI_ERROR = 3,
    ACONEKO_PERMEABLE_ADIOS2_ERROR = 4,
    ACONEKO_PERMEABLE_INTERNAL_ERROR = 5
} aconeko_permeable_status;

typedef struct aconeko_permeable_double_view
{
    const double* data;
    uint64_t size;
} aconeko_permeable_double_view;

typedef struct aconeko_permeable_int32_view
{
    const int32_t* data;
    uint64_t size;
} aconeko_permeable_int32_view;

typedef struct aconeko_permeable_int64_view
{
    const int64_t* data;
    uint64_t size;
} aconeko_permeable_int64_view;

/*
 * Surface metadata of the stream attributes.
 *
 * contract_name, contract_version, contract_real_type, index_order and
 * box_quadrature come from the library. The sphere entries are used only
 * if has_sphere is 1. The box arrays hold the boxes in ascending surface id
 * order. box_open_faces is empty for closed boxes, version 1.0 of the stream.
 * Otherwise it holds one face mask per box and the version is 1.1. Bits 0 to
 * 5 of a mask leave out the faces x_min, x_max, y_min, y_max, z_min and z_max.
 */
typedef struct aconeko_permeable_contract
{
    aconeko_permeable_int32_view surface_ids;
    aconeko_permeable_int32_view surface_types;
    aconeko_permeable_int64_view surface_offsets;

    int32_t has_sphere;
    int32_t sphere_surface_id;
    aconeko_permeable_double_view sphere_center;
    double sphere_radius;
    int32_t sphere_n_points;

    uint64_t box_count;
    aconeko_permeable_int32_view box_surface_ids;
    aconeko_permeable_double_view box_min_corners;
    aconeko_permeable_double_view box_max_corners;
    aconeko_permeable_int32_view box_resolutions;

    /* incompressible_unit or compressible_actual. */
    const char* density_policy;
    double pressure_reference;

    /* One face mask per box or empty. */
    aconeko_permeable_int32_view box_open_faces;
} aconeko_permeable_contract;

/* Static surface points of this rank, a contiguous range of all points. */
typedef struct aconeko_permeable_static_slab
{
    uint64_t global_count;
    uint64_t offset;
    uint64_t count;

    aconeko_permeable_double_view x;
    aconeko_permeable_double_view y;
    aconeko_permeable_double_view z;
    aconeko_permeable_double_view nx;
    aconeko_permeable_double_view ny;
    aconeko_permeable_double_view nz;
    aconeko_permeable_double_view area;
    aconeko_permeable_int32_view surface_id;
} aconeko_permeable_static_slab;

/*
 * Sampled fields of this rank at one timestep. local_count and the size of
 * every view equal the static count of the writer. tstep is an integer here
 * and a float64 in the stream.
 */
typedef struct aconeko_permeable_dynamic_slab
{
    uint64_t local_count;

    aconeko_permeable_double_view p;
    aconeko_permeable_double_view p_dot;
    aconeko_permeable_double_view u_x;
    aconeko_permeable_double_view u_y;
    aconeko_permeable_double_view u_z;
    aconeko_permeable_double_view u_dot_x;
    aconeko_permeable_double_view u_dot_y;
    aconeko_permeable_double_view u_dot_z;
    aconeko_permeable_double_view rho;
    aconeko_permeable_double_view rho_dot;

    double time;
    double sample_dt;
    int64_t tstep;
} aconeko_permeable_dynamic_slab;

typedef struct aconeko_permeable_writer_options
{
    /* Null or empty names select permeable_fwh_insitu_io and PermeableFwhStream. */
    const char* io_name;
    const char* stream_name;
    const char* data_transport;
} aconeko_permeable_writer_options;

typedef struct aconeko_permeable_writer aconeko_permeable_writer;

const char* aconeko_permeable_status_string(
    aconeko_permeable_status status) ACONEKO_PERMEABLE_NOEXCEPT;

/* Checks a dynamic slab without MPI or ADIOS2. */
aconeko_permeable_status aconeko_permeable_validate_dynamic_slab(
    const aconeko_permeable_dynamic_slab* slab,
    char* error_message,
    size_t error_message_capacity) ACONEKO_PERMEABLE_NOEXCEPT;

/*
 * Checks the contract and the static slabs on all ranks of communicator.
 * Then opens the SST stream and writes the static step. On failure *writer
 * is null.
 */
aconeko_permeable_status aconeko_permeable_writer_open(
    MPI_Comm communicator,
    const aconeko_permeable_contract* contract,
    const aconeko_permeable_static_slab* static_slab,
    const aconeko_permeable_writer_options* options,
    aconeko_permeable_writer** writer,
    char* error_message,
    size_t error_message_capacity) ACONEKO_PERMEABLE_NOEXCEPT;

/* Writes one dynamic step after checking every field of the slab. */
aconeko_permeable_status aconeko_permeable_writer_write(
    aconeko_permeable_writer* writer,
    const aconeko_permeable_dynamic_slab* dynamic_slab,
    char* error_message,
    size_t error_message_capacity) ACONEKO_PERMEABLE_NOEXCEPT;

/* Writes the final marker and closes the stream once. */
aconeko_permeable_status aconeko_permeable_writer_close(
    aconeko_permeable_writer* writer,
    char* error_message,
    size_t error_message_capacity) ACONEKO_PERMEABLE_NOEXCEPT;

/* Closes and frees the writer and sets *writer to null. */
aconeko_permeable_status aconeko_permeable_writer_destroy(
    aconeko_permeable_writer** writer,
    char* error_message,
    size_t error_message_capacity) ACONEKO_PERMEABLE_NOEXCEPT;

#ifdef __cplusplus
}
#endif

#undef ACONEKO_PERMEABLE_NOEXCEPT

#endif
