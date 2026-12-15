#include "stegano/io/fixture_files.hpp"
#include "stegano/io/pgm_codec.hpp"
#include "write_new.hpp"

#include <array>
#include <charconv>
#include <fstream>
#include <iomanip>
#include <locale>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace stegano::io {

std::string FixtureFiles::hex_id(std::uint64_t value) {
    std::ostringstream s;
    s.imbue(std::locale::classic());
    s << std::hex << std::setfill('0') << std::setw(16) << value;
    return s.str();
}

namespace {

using domain::FixtureManifest;

[[noreturn]] void malformed() {
    throw std::invalid_argument("invalid fixture manifest");
}

// Restricted v1 grammar: one flat JSON object, ASCII identifiers, decimal
// numbers and fixed unescaped strings. No arbitrary text fields or nesting.
class Fields {
public:
    explicit Fields(std::string_view text) : rest_(text) {
        expect('{');
        do {
            const auto key = unquote(token());
            expect(':');
            const auto value = token();
            if (values_.size() >= 10 || !values_.emplace(key, value).second) {
                malformed();
            }
        } while (consume(','));
        expect('}');
        if (!rest_.empty() || values_.size() != 10) {
            malformed();
        }
    }

    std::string_view get(std::string_view key) const {
        const auto it = values_.find(key);
        if (it == values_.end()) {
            malformed();
        }
        return it->second;
    }

    std::string_view string(std::string_view key) const {
        return unquote(get(key));
    }

    template<class Integer>
    Integer number(std::string_view key, int base = 10) const {
        const auto text = base == 16 ? string(key) : get(key);
        if (base == 16) {
            if (text.size() != 16 || text.find_first_not_of("0123456789abcdef") != text.npos) {
                malformed();
            }
        } else if (text.size() > 1 && text.front() == '0') {
            malformed();
        }
        Integer result{};
        const auto end = text.data() + text.size();
        const auto parsed = std::from_chars(text.data(), end, result, base);
        if (parsed.ec != std::errc{} || parsed.ptr != end) {
            malformed();
        }
        return result;
    }

private:
    static std::string_view unquote(std::string_view value) {
        if (value.size() < 2 || value.front() != '"' || value.back() != '"') {
            malformed();
        }
        return value.substr(1, value.size() - 2);
    }

    void space() {
        while (!rest_.empty() && whitespace.find(rest_.front()) != rest_.npos) {
            rest_.remove_prefix(1);
        }
    }

    bool consume(char c) {
        space();
        if (rest_.empty() || rest_.front() != c) {
            return false;
        }
        rest_.remove_prefix(1);
        space();
        return true;
    }

    void expect(char c) {
        if (!consume(c)) {
            malformed();
        }
    }

    std::string_view token() {
        if (rest_.empty()) {
            malformed();
        }
        auto end = rest_.find_first_not_of("0123456789.");
        if (rest_.front() == '"') {
            end = rest_.find('"', 1);
            if (end == rest_.npos) {
                malformed();
            }
            ++end;
        }
        if (end == 0 || end == rest_.npos) {
            malformed();
        }
        const auto value = rest_.substr(0, end);
        rest_.remove_prefix(end);
        return value;
    }

    static constexpr std::string_view whitespace = " \t\r\n";
    std::string_view rest_;
    std::map<std::string_view, std::string_view> values_;
};

} // namespace

std::string FixtureFiles::manifest_json(const FixtureManifest& m) {
    m.validate();
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "{\n  \"schema\": \"" << m.schema << "\",\n  \"method\": \"" << m.method
        << "\",\n  \"width\": " << m.width << ",\n  \"height\": " << m.height
        << ",\n  \"rate_bpp\": " << m.config.rate_text() << ",\n  \"seed\": " << m.config.seed
        << ",\n  \"bit_count\": " << m.bit_count
        << ",\n  \"cover_id\": \"" << hex_id(m.cover_id)
        << "\",\n  \"fixture_id\": \"" << hex_id(m.fixture_id)
        << "\",\n  \"experiment_id\": \"" << hex_id(m.experiment_id()) << "\"\n}\n";
    return out.str();
}

FixtureManifest FixtureFiles::read_manifest(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("cannot open fixture manifest");
    }
    std::array<char, 4097> buffer{};
    input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    if (input.bad() || !input.eof()) {
        throw std::runtime_error("unreadable manifest or larger than 4096 bytes");
    }
    const Fields fields({buffer.data(), static_cast<std::size_t>(input.gcount())});
    if (fields.string("schema") != FixtureManifest::schema ||
        fields.string("method") != FixtureManifest::method) {
        throw std::invalid_argument("unsupported fixture schema or generation method");
    }
    FixtureManifest m{fields.number<std::size_t>("width"), fields.number<std::size_t>("height"),
                      domain::FixtureConfig::parse(fields.get("rate_bpp"), fields.get("seed")),
                      fields.number<std::uint64_t>("bit_count"),
                      fields.number<std::uint64_t>("cover_id", 16),
                      fields.number<std::uint64_t>("fixture_id", 16)};
    m.validate();
    if (fields.number<std::uint64_t>("experiment_id", 16) != m.experiment_id()) {
        throw std::invalid_argument("inconsistent experiment identifier");
    }
    return m;
}

void FixtureFiles::save(const std::filesystem::path& image_path,
                        const std::filesystem::path& manifest_path,
                        const domain::GeneratedFixture& fixture) {
    const auto& m = fixture.manifest;
    const auto& image = fixture.image;
    if (m.width != image.width() || m.height != image.height() ||
        m.fixture_id != domain::raster_id(image)) {
        throw std::invalid_argument("generated image does not match manifest");
    }
    const auto json = manifest_json(m);
    if (image_path == manifest_path || std::filesystem::exists(manifest_path)) {
        throw std::invalid_argument("choose two distinct new fixture and manifest paths");
    }

    // Both creates are exclusive. Roll back only the file created by this call.
    PgmCodec::write(image_path, image);
    try {
        const auto saved = PgmCodec::read(image_path);
        if (saved.width() != m.width || saved.height() != m.height ||
            saved.pixels() != image.pixels()) {
            throw std::runtime_error("saved fixture differs from generated image");
        }
        write_new(manifest_path, json);
    } catch (...) {
        std::filesystem::remove(image_path);
        throw;
    }
}

} // namespace stegano::io
