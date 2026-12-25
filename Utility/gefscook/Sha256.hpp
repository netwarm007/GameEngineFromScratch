#pragma once

#include <cstdint>
#include <string>

namespace My::Cook {

// SHA-256 (FIPS 180-4) over a byte string, lowercase hex.
std::string Sha256Hex(const std::string& bytes);

// SHA-256 of a file's contents, lowercase hex. Returns false when the file
// cannot be opened or read.
bool Sha256File(const std::string& path, std::string& outHex);

}  // namespace My::Cook
