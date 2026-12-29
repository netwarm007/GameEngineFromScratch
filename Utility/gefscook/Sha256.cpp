#include "Sha256.hpp"

#include <array>
#include <cstdio>
#include <fstream>
#include <vector>

namespace {
constexpr std::uint32_t kK[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
    0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
    0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
    0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
    0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
    0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
    0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
    0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
    0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

std::uint32_t RotateRight(std::uint32_t v, unsigned n) {
    return (v >> n) | (v << (32 - n));
}

void Compress(std::array<std::uint32_t, 8>& h,
              const std::array<std::uint32_t, 16>& w) {
    std::uint32_t msg[64];
    for (int i = 0; i < 16; ++i) msg[i] = w[i];
    for (int i = 16; i < 64; ++i) {
        const std::uint32_t s0 = RotateRight(msg[i - 15], 7) ^
                                RotateRight(msg[i - 15], 18) ^ (msg[i - 15] >> 3);
        const std::uint32_t s1 = RotateRight(msg[i - 2], 17) ^
                                RotateRight(msg[i - 2], 19) ^ (msg[i - 2] >> 10);
        msg[i] = msg[i - 16] + s0 + msg[i - 7] + s1;
    }
    std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    std::uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
        const std::uint32_t S1 =
            RotateRight(e, 6) ^ RotateRight(e, 11) ^ RotateRight(e, 25);
        const std::uint32_t ch = (e & f) ^ (~e & g);
        const std::uint32_t temp1 = hh + S1 + ch + kK[i] + msg[i];
        const std::uint32_t S0 =
            RotateRight(a, 2) ^ RotateRight(a, 13) ^ RotateRight(a, 22);
        const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const std::uint32_t temp2 = S0 + maj;
        hh = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
}

std::array<std::uint32_t, 16> LoadBlock(const unsigned char* p) {
    std::array<std::uint32_t, 16> w{};
    for (int i = 0; i < 16; ++i) {
        w[i] = (std::uint32_t(p[i * 4]) << 24) | (std::uint32_t(p[i * 4 + 1]) << 16) |
               (std::uint32_t(p[i * 4 + 2]) << 8) | std::uint32_t(p[i * 4 + 3]);
    }
    return w;
}
}  // namespace

namespace My::Cook {
namespace {
class Sha256 {
   public:
    Sha256() : h_{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u} {}

    void Update(const unsigned char* data, std::size_t len) {
        total_ += len;
        for (std::size_t i = 0; i < len; ++i) {
            buffer_[bufferLen_++] = data[i];
            if (bufferLen_ == 64) {
                Compress(h_, LoadBlock(buffer_.data()));
                bufferLen_ = 0;
            }
        }
    }

    std::string Final() {
        const std::uint64_t bitLen = total_ * 8;
        const unsigned char pad = 0x80;
        Update(&pad, 1);
        const unsigned char zero = 0x00;
        while (bufferLen_ != 56) Update(&zero, 1);
        unsigned char tail[8];
        for (int i = 0; i < 8; ++i)
            tail[i] = unsigned((bitLen >> (56 - 8 * i)) & 0xff);
        Update(tail, 8);
        static const char* hex = "0123456789abcdef";
        std::string out;
        out.reserve(64);
        for (auto word : h_) {
            for (int shift = 24; shift >= 0; shift -= 8) {
                out.push_back(hex[(word >> (shift + 4)) & 0xf]);
                out.push_back(hex[(word >> shift) & 0xf]);
            }
        }
        return out;
    }

   private:
    std::array<std::uint32_t, 8> h_;
    std::array<unsigned char, 64> buffer_{};
    std::size_t bufferLen_ = 0;
    std::uint64_t total_ = 0;
};
}  // namespace

std::string Sha256Hex(const std::string& bytes) {
    Sha256 sha;
    sha.Update(reinterpret_cast<const unsigned char*>(bytes.data()), bytes.size());
    return sha.Final();
}

bool Sha256File(const std::string& path, std::string& outHex) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return false;
    Sha256 sha;
    std::vector<char> chunk(64u * 1024u);
    while (file) {
        file.read(chunk.data(), std::streamsize(chunk.size()));
        const std::streamsize got = file.gcount();
        if (got > 0) {
            sha.Update(reinterpret_cast<const unsigned char*>(chunk.data()),
                       std::size_t(got));
        }
    }
    outHex = sha.Final();
    return true;
}

}  // namespace My::Cook
