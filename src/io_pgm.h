#ifndef IO_PGM_H
#define IO_PGM_H

#include <cctype>
#include <cstddef>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

struct ImagePGM {
    int width = 0;
    int height = 0;
    std::vector<unsigned char> data;
};

namespace pgm_detail {

// Read the next non-comment header token from a PGM stream.
// Does NOT consume trailing whitespace after the token, so when reading maxval
// the caller can consume exactly one separator whitespace byte before raw data.
inline bool read_header_token(std::istream& is, std::string& token) {
    token.clear();
    int ch = 0;

    // Skip leading whitespace and '#' comments.
    while ((ch = is.peek()) != std::char_traits<char>::eof()) {
        if (std::isspace(static_cast<unsigned char>(ch))) {
            is.get();
        } else if (ch == '#') {
            is.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
        } else {
            break;
        }
    }

    // Read token characters until whitespace, '#', or EOF.
    while ((ch = is.peek()) != std::char_traits<char>::eof()) {
        if (std::isspace(static_cast<unsigned char>(ch)) || ch == '#') {
            break;
        }
        token.push_back(static_cast<char>(is.get()));
    }

    return !token.empty();
}

} // namespace pgm_detail

inline ImagePGM read_pgm(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Failed to open PGM file for reading: " + path);
    }

    std::string magic, w_tok, h_tok, max_tok;
    if (!pgm_detail::read_header_token(file, magic) || magic != "P5") {
        throw std::runtime_error("Unsupported or invalid PGM format (expected P5): " + path);
    }
    if (!pgm_detail::read_header_token(file, w_tok) ||
        !pgm_detail::read_header_token(file, h_tok) ||
        !pgm_detail::read_header_token(file, max_tok)) {
        throw std::runtime_error("Incomplete PGM header in: " + path);
    }

    int width = std::stoi(w_tok);
    int height = std::stoi(h_tok);
    int maxval = std::stoi(max_tok);

    if (width <= 0 || height <= 0) {
        throw std::runtime_error("Invalid PGM dimensions in: " + path);
    }
    if (maxval <= 0 || maxval > 255) {
        throw std::runtime_error("Unsupported PGM maxval (expected 1..255) in: " + path);
    }

    // Consume the single whitespace byte separating header from binary raster data.
    int sep = file.get();
    if (sep == std::char_traits<char>::eof() ||
        !std::isspace(static_cast<unsigned char>(sep))) {
        throw std::runtime_error("Missing whitespace separator after PGM maxval in: " + path);
    }

    ImagePGM img;
    img.width = width;
    img.height = height;
    const std::size_t num_pixels =
        static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    img.data.resize(num_pixels);

    file.read(reinterpret_cast<char*>(img.data.data()),
              static_cast<std::streamsize>(num_pixels));
    if (static_cast<std::size_t>(file.gcount()) != num_pixels) {
        throw std::runtime_error("Unexpected EOF while reading PGM pixel data: " + path);
    }

    return img;
}

inline void write_pgm(const std::string& path,
                      int width,
                      int height,
                      const std::vector<unsigned char>& data) {
    if (width <= 0 || height <= 0) {
        throw std::runtime_error("Invalid dimensions for write_pgm: " + path);
    }
    const std::size_t expected =
        static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    if (data.size() < expected) {
        throw std::runtime_error("Buffer too small for write_pgm: " + path);
    }

    std::ofstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Failed to open PGM file for writing: " + path);
    }

    file << "P5\n" << width << " " << height << "\n255\n";
    file.write(reinterpret_cast<const char*>(data.data()),
               static_cast<std::streamsize>(expected));
    if (!file) {
        throw std::runtime_error("Failed while writing PGM file: " + path);
    }
}

#endif // IO_PGM_H
