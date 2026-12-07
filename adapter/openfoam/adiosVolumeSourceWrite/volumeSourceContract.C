// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Eman Bagheri
#include "volumeSourceContract.H"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <type_traits>

namespace aconeko::volume
{
namespace
{

static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559,
    "the volume-source contract requires IEEE-754 binary64 doubles");
static_assert(sizeof(std::int32_t) == 4 && sizeof(std::int64_t) == 8,
    "the volume-source contract requires fixed-width integer types");

constexpr std::uint64_t crcPolynomial = UINT64_C(0x42F0E1EBA9EA3693);

std::array<std::uint64_t, 256> makeCrcTable()
{
    std::array<std::uint64_t, 256> table{};
    for (std::size_t byte = 0; byte < table.size(); ++byte)
    {
        std::uint64_t crc = static_cast<std::uint64_t>(byte) << 56;
        for (int bit = 0; bit < 8; ++bit)
        {
            crc = (crc & (UINT64_C(1) << 63)) != 0
              ? (crc << 1) ^ crcPolynomial
              : crc << 1;
        }
        table[byte] = crc;
    }
    return table;
}

const std::array<std::uint64_t, 256> crcTable = makeCrcTable();

class Sha256
{
    std::array<std::uint32_t, 8> state_
    {{
        UINT32_C(0x6a09e667), UINT32_C(0xbb67ae85),
        UINT32_C(0x3c6ef372), UINT32_C(0xa54ff53a),
        UINT32_C(0x510e527f), UINT32_C(0x9b05688c),
        UINT32_C(0x1f83d9ab), UINT32_C(0x5be0cd19)
    }};
    std::array<unsigned char, 64> buffer_{};
    std::size_t buffered_{0};
    std::uint64_t byteCount_{0};

    static std::uint32_t rotateRight(const std::uint32_t value, const int bits)
    {
        return (value >> bits) | (value << (32 - bits));
    }

    void transform(const unsigned char* block)
    {
        static constexpr std::array<std::uint32_t, 64> constants
        {{
            0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
            0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
            0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
            0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
            0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
            0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
            0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
            0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
            0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
            0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
            0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
            0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
            0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
            0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
            0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
            0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
        }};

        std::array<std::uint32_t, 64> words{};
        for (std::size_t index = 0; index < 16; ++index)
        {
            const std::size_t offset = 4 * index;
            words[index] =
                (static_cast<std::uint32_t>(block[offset]) << 24)
              | (static_cast<std::uint32_t>(block[offset + 1]) << 16)
              | (static_cast<std::uint32_t>(block[offset + 2]) << 8)
              | static_cast<std::uint32_t>(block[offset + 3]);
        }
        for (std::size_t index = 16; index < words.size(); ++index)
        {
            const std::uint32_t s0 =
                rotateRight(words[index - 15], 7)
              ^ rotateRight(words[index - 15], 18)
              ^ (words[index - 15] >> 3);
            const std::uint32_t s1 =
                rotateRight(words[index - 2], 17)
              ^ rotateRight(words[index - 2], 19)
              ^ (words[index - 2] >> 10);
            words[index] = words[index - 16] + s0
              + words[index - 7] + s1;
        }

        std::uint32_t a = state_[0];
        std::uint32_t b = state_[1];
        std::uint32_t c = state_[2];
        std::uint32_t d = state_[3];
        std::uint32_t e = state_[4];
        std::uint32_t f = state_[5];
        std::uint32_t g = state_[6];
        std::uint32_t h = state_[7];
        for (std::size_t index = 0; index < words.size(); ++index)
        {
            const std::uint32_t sum1 = rotateRight(e, 6)
              ^ rotateRight(e, 11) ^ rotateRight(e, 25);
            const std::uint32_t choice = (e & f) ^ ((~e) & g);
            const std::uint32_t temporary1 = h + sum1 + choice
              + constants[index] + words[index];
            const std::uint32_t sum0 = rotateRight(a, 2)
              ^ rotateRight(a, 13) ^ rotateRight(a, 22);
            const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temporary2 = sum0 + majority;
            h = g;
            g = f;
            f = e;
            e = d + temporary1;
            d = c;
            c = b;
            b = a;
            a = temporary1 + temporary2;
        }
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

public:
    void update(const void* rawData, const std::size_t size)
    {
        const auto* data = static_cast<const unsigned char*>(rawData);
        byteCount_ += static_cast<std::uint64_t>(size);
        std::size_t consumed = 0;
        while (consumed < size)
        {
            const std::size_t count = std::min
            (
                buffer_.size() - buffered_,
                size - consumed
            );
            std::memcpy(buffer_.data() + buffered_, data + consumed, count);
            buffered_ += count;
            consumed += count;
            if (buffered_ == buffer_.size())
            {
                transform(buffer_.data());
                buffered_ = 0;
            }
        }
    }

    std::string finish()
    {
        const std::uint64_t bitCount = byteCount_ * 8;
        const unsigned char marker = 0x80;
        update(&marker, 1);
        const unsigned char zero = 0;
        while (buffered_ != 56)
        {
            update(&zero, 1);
        }
        std::array<unsigned char, 8> length{};
        for (std::size_t index = 0; index < length.size(); ++index)
        {
            length[7 - index] = static_cast<unsigned char>
            (
                (bitCount >> (8 * index)) & UINT64_C(0xff)
            );
        }
        update(length.data(), length.size());

        std::ostringstream stream;
        stream << std::hex << std::setfill('0');
        for (const std::uint32_t value : state_)
        {
            stream << std::setw(8) << value;
        }
        return stream.str();
    }
};

bool hostIsLittleEndian()
{
    const std::uint16_t value = 1;
    return *reinterpret_cast<const unsigned char*>(&value) == 1;
}

template<class Value>
void updateLittle(Sha256& hash, const Value* values, const std::size_t count)
{
    static_assert(std::is_trivially_copyable<Value>::value, "hashed values must be trivially copyable");
    if (count == 0)
    {
        return;
    }
    if (hostIsLittleEndian())
    {
        hash.update(values, count * sizeof(Value));
        return;
    }
    std::array<unsigned char, sizeof(Value)> bytes{};
    for (std::size_t index = 0; index < count; ++index)
    {
        std::memcpy(bytes.data(), values + index, sizeof(Value));
        std::reverse(bytes.begin(), bytes.end());
        hash.update(bytes.data(), bytes.size());
    }
}

template<class Value>
void updateLittle(Sha256& hash, const std::vector<Value>& values)
{
    updateLittle(hash, values.data(), values.size());
}

template<class Value>
void appendLittle
(
    std::vector<unsigned char>& bytes,
    const Value& value
)
{
    std::array<unsigned char, sizeof(Value)> encoded{};
    std::memcpy(encoded.data(), &value, sizeof(Value));
    if (!hostIsLittleEndian())
    {
        std::reverse(encoded.begin(), encoded.end());
    }
    bytes.insert(bytes.end(), encoded.begin(), encoded.end());
}

double halfHann(const double distance, const double core, const double width)
{
    if (distance < core)
    {
        return 1.0;
    }
    if (distance <= core + width)
    {
        const double pi = std::acos(-1.0);
        return 0.5 * (1.0 + std::cos(pi * (distance - core) / width));
    }
    return 0.0;
}

void requireCanonicalSize(const CanonicalStaticData& data)
{
    const std::size_t count = data.elementGid.size();
    if
    (
        count == 0
     || data.pointGid.size() != count
     || data.x.size() != count
     || data.y.size() != count
     || data.z.size() != count
     || data.volume.size() != count
     || data.window.size() != count
    )
    {
        throw std::invalid_argument(
            "canonical one-point static arrays have inconsistent sizes");
    }
}

} // namespace

bool Region::contains(const std::array<double, 3>& point) const
{
    if (type == regionBox)
    {
        for (std::size_t axis = 0; axis < point.size(); ++axis)
        {
            if (point[axis] < boxMin[axis] || point[axis] > boxMax[axis])
            {
                return false;
            }
        }
        return true;
    }
    if (type == regionSphere)
    {
        double distanceSquared = 0.0;
        for (std::size_t axis = 0; axis < point.size(); ++axis)
        {
            const double delta = point[axis] - sphereCenter[axis];
            distanceSquared += delta * delta;
        }
        return distanceSquared <= sphereRadius * sphereRadius;
    }
    throw std::invalid_argument("region type must be 1=box or 2=sphere");
}

double Region::windowValue(const std::array<double, 3>& point) const
{
    if (type == regionBox)
    {
        double value = 1.0;
        for (std::size_t axis = 0; axis < point.size(); ++axis)
        {
            const double center = 0.5 * (boxMin[axis] + boxMax[axis]);
            value *= halfHann
            (
                std::abs(point[axis] - center),
                windowCore[axis],
                windowWidth[axis]
            );
        }
        return value;
    }
    if (type == regionSphere)
    {
        double distanceSquared = 0.0;
        for (std::size_t axis = 0; axis < point.size(); ++axis)
        {
            const double delta = point[axis] - sphereCenter[axis];
            distanceSquared += delta * delta;
        }
        return halfHann
        (
            std::sqrt(distanceSquared),
            windowCore[0],
            windowWidth[0]
        );
    }
    throw std::invalid_argument("region type must be 1=box or 2=sphere");
}

double canonicalNan()
{
    const std::uint64_t bits = UINT64_C(0x7ff8000000000000);
    double value = 0.0;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

double combinedWindowValue
(
    const std::vector<Region>& regions,
    const std::array<double, 3>& point
)
{
    double complement = 1.0;
    for (const Region& region : regions)
    {
        complement *= 1.0 - region.windowValue(point);
    }
    return 1.0 - complement;
}

std::string meshFingerprint(const CanonicalStaticData& data)
{
    requireCanonicalSize(data);
    Sha256 hash;
    updateLittle(hash, data.elementGid);
    updateLittle(hash, data.pointGid);
    updateLittle(hash, data.x);
    updateLittle(hash, data.y);
    updateLittle(hash, data.z);
    const std::array<std::int64_t, 3> orders{{1, 1, 1}};
    updateLittle(hash, orders.data(), orders.size());
    updateLittle(hash, data.volume);
    return hash.finish();
}

std::string windowFingerprint
(
    const CanonicalStaticData& data,
    const std::vector<Region>& regions
)
{
    requireCanonicalSize(data);
    if
    (
        data.regionType.size() != regions.size()
     || data.regionId.size() != regions.size()
    )
    {
        throw std::invalid_argument(
            "canonical region metadata does not match the region list");
    }
    Sha256 hash;
    updateLittle(hash, data.regionType);
    updateLittle(hash, data.regionId);
    updateLittle(hash, data.boxMin);
    updateLittle(hash, data.boxMax);
    updateLittle(hash, data.sphereCenter);
    updateLittle(hash, data.sphereRadius);
    updateLittle(hash, data.windowCore);
    updateLittle(hash, data.windowWidth);
    updateLittle(hash, data.regionElementOffsets);
    updateLittle(hash, data.regionElementGid);
    updateLittle
    (
        hash,
        data.derivativeStencilLayers.data(),
        data.derivativeStencilLayers.size()
    );
    std::vector<double> reconstructed(data.x.size());
    for (std::size_t index = 0; index < reconstructed.size(); ++index)
    {
        reconstructed[index] = combinedWindowValue
        (
            regions,
            {{data.x[index], data.y[index], data.z[index]}}
        );
    }
    updateLittle(hash, reconstructed);
    return hash.finish();
}

std::uint64_t crc64Ecma182(const void* rawData, const std::size_t size)
{
    const auto* data = static_cast<const unsigned char*>(rawData);
    std::uint64_t crc = 0;
    for (std::size_t index = 0; index < size; ++index)
    {
        const auto tableIndex = static_cast<unsigned char>
        (
            (crc >> 56) ^ data[index]
        );
        crc = crcTable[tableIndex] ^ (crc << 8);
    }
    return crc;
}

std::uint64_t lighthillElementCrc64
(
    const double source,
    const std::array<double, 3>& h,
    const double integralSource,
    const std::array<double, 3>& integralH,
    const std::array<double, 3>* sourceGradient,
    const std::array<std::array<double, 3>, 3>* hGradients
)
{
    if ((sourceGradient == nullptr) != (hGradients == nullptr))
    {
        throw std::invalid_argument(
            "Lighthill CRC requires its complete atomic gradient family");
    }
    std::vector<unsigned char> bytes;
    bytes.reserve(sourceGradient == nullptr ? 64 : 160);
    appendLittle(bytes, source);
    for (const double value : h)
    {
        appendLittle(bytes, value);
    }
    if (sourceGradient != nullptr)
    {
        for (const double value : *sourceGradient)
        {
            appendLittle(bytes, value);
        }
        for (const auto& gradient : *hGradients)
        {
            for (const double value : gradient)
            {
                appendLittle(bytes, value);
            }
        }
    }
    appendLittle(bytes, integralSource);
    for (const double value : integralH)
    {
        appendLittle(bytes, value);
    }
    return crc64Ecma182(bytes.data(), bytes.size());
}

} // namespace aconeko::volume
