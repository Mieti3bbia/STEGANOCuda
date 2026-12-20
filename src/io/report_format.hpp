#pragma once

#include "stegano/domain/analysis.hpp"
#include "stegano/execution/config.hpp"

#include <iomanip>
#include <limits>
#include <locale>
#include <optional>
#include <sstream>
#include <string_view>
#include <type_traits>

namespace stegano::io::detail {

inline std::ostringstream report_stream() {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out.exceptions(std::ios::failbit | std::ios::badbit);
    return out;
}

inline void quote(std::ostream& out, std::string_view value) {
    constexpr char hex[] = "0123456789abcdef";
    out << '"';
    for (char ch : value) {
        const auto byte = static_cast<unsigned char>(ch);
        if (ch == '"' || ch == '\\') {
            out << '\\' << ch;
        } else if (byte < 32) {
            out << "\\u00" << hex[byte >> 4] << hex[byte & 15];
        } else {
            out << ch;
        }
    }
    out << '"';
}

// Small streaming writer for the fixed report schemas. Each object owns
// its separator state. Text fields and option names share the same escaping.
class JsonObject {
public:
    explicit JsonObject(std::ostream& out) : out_(out) {}

    void field(std::string_view key, std::string_view value) {
        quote(member(key), value);
    }

    template<class T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    void field(std::string_view key, T value) {
        member(key) << value;
    }

    void null(std::string_view key) { member(key) << "null"; }

    template<class T>
    void field(std::string_view key, const std::optional<T>& value) {
        if (value) field(key, *value);
        else null(key);
    }

    // Only for the canonical fixed-point decimal produced by FixtureConfig.
    void decimal(std::string_view key, std::string_view digits) {
        member(key) << digits;
    }

    template<class Write>
    void object(std::string_view key, Write write) {
        member(key) << '{';
        JsonObject nested(out_);
        write(nested);
        out_ << '}';
    }

    template<class Range>
    void numbers(std::string_view key, const Range& values) {
        member(key) << '[';
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (i) out_ << ',';
            out_ << values[i];
        }
        out_ << ']';
    }

    template<class Write>
    void objects(std::string_view key, std::size_t count, Write write) {
        member(key) << '[';
        for (std::size_t i = 0; i < count; ++i) {
            if (i) out_ << ',';
            out_ << '{';
            JsonObject nested(out_);
            write(nested, i);
            out_ << '}';
        }
        out_ << ']';
    }

private:
    std::ostream& member(std::string_view key) {
        if (!first_) out_ << ',';
        first_ = false;
        quote(out_, key);
        return out_ << ':';
    }

    std::ostream& out_;
    bool first_{true};
};

// Shared between individual reports and the ordered batch records.
void analysis_json(JsonObject& out, const domain::AnalysisResult& result, std::string_view source);
void effective_json(JsonObject& out, std::string_view backend, const execution::DeviceRun* run,
                    std::string_view command, const execution::CpuRun* cpu = nullptr);
void cpu_policy(JsonObject& out, const execution::CpuConfig& config);
void cpu_workers(JsonObject& out, const std::vector<execution::CpuWorker>& workers);
void cpu_stage(JsonObject& out, const execution::CpuStage& stage);

template<class Write>
std::string json_report(Write write) {
    auto out = report_stream();
    out << std::boolalpha << std::setprecision(std::numeric_limits<double>::max_digits10) << '{';
    JsonObject root(out);
    write(root);
    out << "}\n";
    return out.str();
}

} // namespace stegano::io::detail
