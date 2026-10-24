#include <array>
#include <cmath>
#include <cstdio>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string_view>

#include "boys.hpp"
#include "utils/msg.hpp"

namespace autoqc {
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
    if (msg::write(file.get(), text) != text.size()) {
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
      msg::print<0>(file.get(), "{}{}0x{:.13a}", i ? "," : "",
                    std::signbit(row.coefficients[i]) ? "-" : "",
                    std::abs(row.coefficients[i]));
    }
    write("}}},\n");
  }
  write("}};\n}\n");
  if (std::fflush(file.get()) != 0 || std::fclose(file.release()) != 0) {
    throw std::runtime_error("cannot flush Boys source");
  }
  return 0;
}
}  // namespace autoqc
int main(int argc, char** argv) {
  try {
    return autoqc::Run(argc, argv);
  } catch (const std::exception& error) {
    autoqc::msg::println<0>(stderr, "{}", error.what());
    return 1;
  }
}
