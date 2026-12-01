#include "flowtell/version.hpp"

#include <gtest/gtest.h>

#include <string>

namespace {

TEST(Version, StringMatchesNumericComponents) {
  const std::string expected = std::to_string(flowtell::kVersionMajor) + "." +
                               std::to_string(flowtell::kVersionMinor) + "." +
                               std::to_string(flowtell::kVersionPatch);
  const std::string actual = flowtell::kVersionString;
  ASSERT_GE(actual.size(), expected.size());
  EXPECT_EQ(actual.substr(0, expected.size()), expected);
}

}  // namespace
