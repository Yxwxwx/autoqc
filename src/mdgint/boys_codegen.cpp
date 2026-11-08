#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <system_error>

#include "boys.hpp"

namespace mdgint {
static int Run(int argc, char** argv) {
  if (argc != 2) {
    throw std::invalid_argument("output path required");
  }
  std::unique_ptr<std::FILE, decltype(&std::fclose)> file(
      std::fopen(argv[1], "wb"), std::fclose);
  if (!file) {
    throw std::runtime_error("cannot create Boys source");
  }
  const auto write = [&](std::string_view text) {
    if (std::fwrite(text.data(), 1, text.size(), file.get()) != text.size()) {
      throw std::runtime_error("cannot write Boys source");
    }
  };
  write(
      "// Generated mathematical constants; existing mdgint interpolation "
      "and LGPL attribution remain in boys.hpp.\n"
      "#include <array>\n#include \"boys.hpp\"\nnamespace mdgint {\n"
      "extern constinit const std::array<BoysPolynomial,820*26> "
      "kBoys25 = {{\n");
  const auto table = mdgint::MakeBoysInterpolationTable<25>();
  for (const auto& row : table) {
    write("  {{{");
    for (std::size_t i = 0; i < 8; ++i) {
      if (!std::isfinite(row.coefficients[i])) {
        throw std::runtime_error("non-finite table coefficient");
      }
      write(i ? "," : "");
      write(std::signbit(row.coefficients[i]) ? "-0x" : "0x");
      std::array<char, 64> digits{};
      const auto parsed = std::to_chars(
          digits.data(), digits.data() + digits.size(),
          std::abs(row.coefficients[i]), std::chars_format::hex, 13);
      if (parsed.ec != std::errc{}) {
        throw std::runtime_error("cannot format Boys coefficient");
      }
      write({digits.data(),
             static_cast<std::size_t>(parsed.ptr - digits.data())});
    }
    write("}}},\n");
  }
  write("}};\n}\n");
  if (std::fflush(file.get()) != 0 || std::fclose(file.release()) != 0) {
    throw std::runtime_error("cannot flush Boys source");
  }
  return 0;
}
}  // namespace mdgint
int main(int argc, char** argv) {
  try {
    return mdgint::Run(argc, argv);
  } catch (const std::exception& error) {
    const auto* message = error.what();
    (void)std::fwrite(message, 1, std::strlen(message), stderr);
    (void)std::fputc('\n', stderr);
    return 1;
  }
}
