#include "test_support/expect_message.h"

#include <axode/mechanics/status.h>

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

namespace axode {
namespace {

TEST(StatusTest, Success) {
  constexpr Status kStatus;
  static_assert(kStatus.ok());
  EXPECT_EQ(std::string(kStatus.message()), "");
  EXPECT_NO_THROW(Check(kStatus));
}

TEST(StatusTest, Failure) {
  constexpr Status kStatus("the arm is stretched out");
  static_assert(!kStatus.ok());
  EXPECT_EQ(std::string(kStatus.message()), "the arm is stretched out");
  test_support::ExpectMessage<std::runtime_error>("the arm is stretched out",
                                                  [&] { Check(kStatus); });
}

}  // namespace
}  // namespace axode
