#include "../lib/nnue_training_data_formats.h"

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

char piece_symbol(chess::Piece piece) {
    static constexpr char Symbols[] = "PNBRQKpnbrqk";
    const auto value = static_cast<unsigned>(piece);
    if (value >= sizeof(Symbols) - 1)
        throw std::runtime_error("Legacy packed position contains an unknown piece");
    return Symbols[value];
}

std::string square_name(chess::Square square) {
    const auto value = static_cast<unsigned>(square);
    if (value >= 64)
        throw std::runtime_error("Legacy packed move contains an invalid square");
    std::string result = "a1";
    result[0] = static_cast<char>('a' + value % 8);
    result[1] = static_cast<char>('1' + value / 8);
    return result;
}

std::string move_name(const chess::Move& move) {
    std::string result = square_name(move.from) + square_name(move.to);
    if (move.type == chess::MoveType::Promotion) {
        static constexpr char Promotions[] = {'n', 'b', 'r', 'q'};
        const auto type = static_cast<unsigned>(chess::type_of(move.promotedPiece));
        const auto knight = static_cast<unsigned>(chess::PieceType::Knight);
        if (type < knight || type > static_cast<unsigned>(chess::PieceType::Queen))
            throw std::runtime_error("Legacy packed move contains an invalid promotion");
        result += Promotions[type - knight];
    }
    return result;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "usage: alice_legacy_probe DATASET START COUNT OUTPUT_JSONL\n";
        return 2;
    }
    const std::string filename = argv[1];
    const auto start = static_cast<std::uint64_t>(std::strtoull(argv[2], nullptr, 10));
    const auto count = static_cast<std::uint64_t>(std::strtoull(argv[3], nullptr, 10));
    std::ofstream output(argv[4], std::ios::binary);
    if (!output)
        throw std::runtime_error("Unable to create the legacy Alice probe output");
    std::ifstream stream(filename, std::ios::binary);
    if (!stream)
        throw std::runtime_error("Unable to open the legacy Alice dataset");
    stream.seekg(0, std::ios::end);
    const auto bytes = static_cast<std::uint64_t>(stream.tellg());
    if (bytes % sizeof(bin::nodchip::PackedSfenValue) != 0)
        throw std::runtime_error("Legacy Alice dataset length is not record-aligned");
    const auto records = bytes / sizeof(bin::nodchip::PackedSfenValue);
    if (start > records || count > records - start)
        throw std::runtime_error("Requested legacy probe range is outside the dataset");
    stream.seekg(static_cast<std::streamoff>(start * sizeof(bin::nodchip::PackedSfenValue)));

    for (std::uint64_t offset = 0; offset < count; ++offset) {
        bin::nodchip::PackedSfenValue packed{};
        if (!stream.read(reinterpret_cast<char*>(&packed), sizeof(packed)))
            throw std::runtime_error("Legacy Alice dataset ended inside the requested range");
        const auto entry = bin::packedSfenValueToTrainingDataEntry(packed);
        std::string flat(64, '.');
        for (unsigned square = 0; square < 64; ++square) {
            const auto piece = entry.pos.pieceAt(static_cast<chess::Square>(square));
            if (piece != chess::Piece::None)
                flat[square] = piece_symbol(piece);
        }
        output << "{\"index\":" << start + offset
                  << ",\"flat\":\"" << flat
                  << "\",\"stm\":\"" << (entry.pos.sideToMove() == chess::Color::White ? 'w' : 'b')
                  << "\",\"score\":" << entry.score
                  << ",\"move\":\"" << move_name(entry.move)
                  << "\",\"gamePly\":" << entry.ply
                  << ",\"result\":" << static_cast<int>(entry.result)
                  << ",\"halfmove\":" << static_cast<unsigned>(entry.pos.rule50Counter())
                  << ",\"fullmove\":" << entry.pos.fullMove()
                  << ",\"pieceCount\":" << static_cast<unsigned>(entry.pos.pieceCount())
                  << "}\n";
    }
    return 0;
}
