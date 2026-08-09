#ifndef ALICE_V2_TRAINING_DATA_H
#define ALICE_V2_TRAINING_DATA_H

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace alice_v2 {

constexpr std::uint16_t SchemaVersion = 1;
constexpr std::uint16_t HeaderBytes = 64;
constexpr std::uint16_t RecordBytes = 84;
constexpr std::uint8_t EndianLittle = 1;
constexpr std::uint8_t HeaderFlagEpForbidden = 1;
constexpr std::uint8_t RecordFlagHasMove = 1;
constexpr std::uint32_t RulesIdHash = 0x73F822ABU;
constexpr std::uint32_t FeatureHash = 0x5280C41EU;
constexpr int FeatureDimensions = 45056;
constexpr int MaxActiveFeatures = 32;

#pragma pack(push, 1)
struct FileHeader {
    char magic[8];
    std::uint16_t version;
    std::uint16_t headerBytes;
    std::uint16_t recordBytes;
    std::uint8_t endian;
    std::uint8_t flags;
    std::uint32_t rulesHash;
    std::uint32_t featureHash;
    std::uint64_t recordCount;
    std::uint8_t reserved[28];
    std::uint32_t crc32;
};

struct PackedRecord {
    std::uint8_t cells[64];
    std::uint32_t move;
    std::int16_t score;
    std::uint16_t gamePly;
    std::int8_t result;
    std::uint8_t sideToMove;
    std::uint8_t castling;
    std::uint8_t flags;
    std::uint16_t halfmove;
    std::uint16_t fullmove;
    std::uint32_t crc32;
};
#pragma pack(pop)

static_assert(sizeof(FileHeader) == HeaderBytes, "Alice v2 header layout drift");
static_assert(sizeof(PackedRecord) == RecordBytes, "Alice v2 record layout drift");

inline std::uint32_t crc32(const std::uint8_t* data, std::size_t size) {
    std::uint32_t value = 0xFFFFFFFFU;
    for (std::size_t i = 0; i < size; ++i) {
        value ^= data[i];
        for (int bit = 0; bit < 8; ++bit)
            value = (value >> 1) ^ (0xEDB88320U & (0U - (value & 1U)));
    }
    return value ^ 0xFFFFFFFFU;
}

inline bool valid_piece_code(std::uint8_t code) {
    return (code >= 1 && code <= 6) || (code >= 9 && code <= 14);
}

struct Entry {
    std::array<std::uint8_t, 64> cells{};
    std::uint32_t move{};
    std::int16_t score{};
    std::uint16_t gamePly{};
    std::int8_t result{};
    std::uint8_t sideToMove{};
    std::uint8_t castling{};
    std::uint8_t flags{};
    std::uint16_t halfmove{};
    std::uint16_t fullmove{};

    int piece_count() const {
        int count = 0;
        for (const auto cell : cells)
            count += cell != 0;
        return count;
    }
};

inline Entry decode(const PackedRecord& record) {
    const auto* raw = reinterpret_cast<const std::uint8_t*>(&record);
    if (crc32(raw, RecordBytes - sizeof(record.crc32)) != record.crc32)
        throw std::runtime_error("Alice v2 record CRC32 mismatch");
    if (record.sideToMove > 1 || (record.castling & 0xF0) != 0)
        throw std::runtime_error("Alice v2 side-to-move or castling bits are invalid");
    if (record.result < -1 || record.result > 1)
        throw std::runtime_error("Alice v2 result must be -1, 0, or 1");
    if ((record.flags & ~RecordFlagHasMove) != 0)
        throw std::runtime_error("Alice v2 record contains unknown flags");
    if (!(record.flags & RecordFlagHasMove) && record.move != 0)
        throw std::runtime_error("Alice v2 record without HAS_MOVE contains a move");
    if (record.fullmove == 0)
        throw std::runtime_error("Alice v2 fullmove must be at least one");

    Entry entry;
    int pieces = 0;
    int whiteKings = 0;
    int blackKings = 0;
    for (int square = 0; square < 64; ++square) {
        const auto cell = record.cells[square];
        entry.cells[square] = cell;
        if (cell == 0)
            continue;
        if ((cell & 0xE0) != 0 || !valid_piece_code(cell & 0x0F))
            throw std::runtime_error("Alice v2 cell contains an unknown piece or reserved bits");
        ++pieces;
        whiteKings += (cell & 0x0F) == 6;
        blackKings += (cell & 0x0F) == 14;
    }
    if (pieces < 2 || pieces > MaxActiveFeatures || whiteKings != 1 || blackKings != 1)
        throw std::runtime_error("Alice v2 material bounds or king counts are invalid");

    if (record.flags & RecordFlagHasMove) {
        if ((record.move >> 17) != 0)
            throw std::runtime_error("Alice v2 move contains reserved bits");
        const auto from = record.move & 0x3F;
        const auto promotion = (record.move >> 12) & 0x07;
        const auto fromBoard = (record.move >> 15) & 1;
        if (promotion > 4 || entry.cells[from] == 0 || ((entry.cells[from] >> 4) & 1) != fromBoard)
            throw std::runtime_error("Alice v2 move source or promotion is invalid");
    }

    entry.move = record.move;
    entry.score = record.score;
    entry.gamePly = record.gamePly;
    entry.result = record.result;
    entry.sideToMove = record.sideToMove;
    entry.castling = record.castling;
    entry.flags = record.flags;
    entry.halfmove = record.halfmove;
    entry.fullmove = record.fullmove;
    return entry;
}

class InputStream {
  public:
    InputStream(const std::string& filename, bool cyclic) : filename_(filename), cyclic_(cyclic) {
        open_and_validate();
    }

    std::optional<Entry> next() {
        if (index_ == header_.recordCount) {
            if (!cyclic_ || reopened_)
                return std::nullopt;
            reopened_ = true;
            open_and_validate();
        }
        PackedRecord record{};
        if (!stream_.read(reinterpret_cast<char*>(&record), sizeof(record)))
            throw std::runtime_error("Alice v2 record file ended before record_count");
        ++index_;
        return decode(record);
    }

    void fill(std::vector<Entry>& entries, std::size_t count) {
        for (std::size_t i = 0; i < count; ++i) {
            auto entry = next();
            if (!entry)
                break;
            entries.emplace_back(*entry);
        }
    }

  private:
    void open_and_validate() {
        stream_.close();
        stream_.clear();
        stream_.open(filename_, std::ios::in | std::ios::binary);
        if (!stream_)
            throw std::runtime_error("Unable to open Alice v2 record file");
        if (!stream_.read(reinterpret_cast<char*>(&header_), sizeof(header_)))
            throw std::runtime_error("Truncated Alice v2 record header");
        static constexpr char Magic[8] = {'A', 'L', 'I', 'C', 'E', 'V', '2', '\0'};
        if (std::memcmp(header_.magic, Magic, sizeof(Magic)) != 0
            || header_.version != SchemaVersion || header_.headerBytes != HeaderBytes
            || header_.recordBytes != RecordBytes || header_.endian != EndianLittle
            || header_.flags != HeaderFlagEpForbidden || header_.rulesHash != RulesIdHash
            || header_.featureHash != FeatureHash)
            throw std::runtime_error("Unsupported Alice v2 record header identity");
        for (const auto byte : header_.reserved)
            if (byte != 0)
                throw std::runtime_error("Alice v2 reserved header bytes must be zero");
        const auto* raw = reinterpret_cast<const std::uint8_t*>(&header_);
        if (crc32(raw, HeaderBytes - sizeof(header_.crc32)) != header_.crc32)
            throw std::runtime_error("Alice v2 header CRC32 mismatch");

        stream_.seekg(0, std::ios::end);
        const auto size = stream_.tellg();
        const auto expected = static_cast<std::streamoff>(HeaderBytes)
                            + static_cast<std::streamoff>(header_.recordCount) * RecordBytes;
        if (size != expected)
            throw std::runtime_error("Alice v2 file length disagrees with record_count");
        stream_.seekg(HeaderBytes, std::ios::beg);
        index_ = 0;
    }

    std::string filename_;
    bool cyclic_{};
    bool reopened_{};
    std::ifstream stream_;
    FileHeader header_{};
    std::uint64_t index_{};
};

}  // namespace alice_v2

#endif
