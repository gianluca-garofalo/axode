#include <axode/mechanics/status.h>
#include <axode/spatial/internal/require.h>

#include <stdexcept>

namespace axode {

void Check(const Status& status) {
  if (!status.ok()) internal::Throw<std::runtime_error>(status.message());
}

}  // namespace axode
