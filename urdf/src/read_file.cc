#include <axode/robot/robot_model.h>
#include <axode/spatial/internal/require.h>
#include <axode/urdf/urdf.h>

#include <filesystem>
#include <fstream>
#include <ios>
#include <sstream>
#include <string>
#include <system_error>

namespace axode {

// The streams are much larger than the rest of the library. This function has a file of its own, so
// that a program for a microcontroller, which only uses `ParseUrdf`, does without them.
std::string internal::ReadFile(const std::filesystem::path& file) {
  std::ostringstream text;
  std::error_code error;
  // For `<<`, it is also a failure if there is nothing to read
  if (!(text << std::ifstream(file, std::ios::binary).rdbuf()) &&
      std::filesystem::file_size(file, error) != 0) {
    Throw<ModelError>("the file '" + NameOf(file) + "' cannot be read");
  }
  return text.str();
}

std::string internal::NameOf(const std::filesystem::path& file) {
  const std::u8string name = file.u8string();
  return {name.begin(), name.end()};
}

}  // namespace axode
