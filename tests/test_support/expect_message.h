/// @file
/// Expectations for the messages of errors.
#ifndef TEST_SUPPORT_EXPECT_MESSAGE_H_
#define TEST_SUPPORT_EXPECT_MESSAGE_H_

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

namespace test_support {

/// Expects that a function throws an exception of the given type whose message contains `words`.
template <typename Exception = std::invalid_argument, typename Function>
void ExpectMessage(const std::string& words, const Function& function) {
  try {
    function();
    ADD_FAILURE() << "there is no error: " << words;
  } catch (const Exception& error) {
    EXPECT_NE(std::string(error.what()).find(words), std::string::npos) << error.what();
  }
}

}  // namespace test_support

#endif  // TEST_SUPPORT_EXPECT_MESSAGE_H_
