#include <axode/robot/inertia.h>
#include <axode/robot/internal/screw_tree.h>
#include <axode/robot/joint.h>
#include <axode/robot/model_operations.h>
#include <axode/robot/robot_builder.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/internal/require.h>
#include <axode/spatial/pose.h>
#include <axode/urdf/urdf.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <tinyxml2.h>

#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <vector>
#include <version>
#ifdef __cpp_lib_to_chars
#include <charconv>
#include <system_error>
#else
#include <locale>
#include <sstream>
#endif

namespace axode {

using Eigen::AngleAxisd;
using Eigen::Matrix3d;
using Eigen::Vector3d;
using tinyxml2::XMLElement;

namespace {

// --- XML ----------------------------------------------------------------------------------------

/// Where an element is, as the beginning of a sentence: "arm.urdf, line 3: <link> 'hand' ". The
/// document has to know the name of the file as its user data.
std::string Locate(const XMLElement& element) {
  std::string where = *static_cast<const std::string*>(element.GetDocument()->GetUserData());
  where += ", line " + std::to_string(element.GetLineNum()) + ": <" + element.Name() + "> ";
  if (const char* const name = element.Attribute("name")) where += std::string("'") + name + "' ";
  return where;
}

/// Says where the mistake is. The message continues the sentence that begins with the element.
[[noreturn]] void Fail(const XMLElement& element, const std::string& message) {
  internal::Throw<ModelError>(Locate(element) + message);
}

/// What is wrong with a text that is no XML.
std::string DescribeError(const tinyxml2::XMLDocument& document) {
  const std::string details = document.ErrorStr();  // the name of the element is only in this text
  const std::size_t start = details.rfind("name=");
  if (document.ErrorID() != tinyxml2::XML_ERROR_MISMATCHED_ELEMENT || start == std::string::npos) {
    return std::string("the XML is not valid, ") + document.ErrorName();
  }
  return "<" + details.substr(start + 5) + "> has no end, or the name at its end is another one";
}

/// An attribute that has to exist.
std::string ReadText(const XMLElement& element, const char* attribute) {
  const char* const text = element.Attribute(attribute);
  if (text == nullptr || *text == '\0') {
    Fail(element, std::string("needs the attribute '") + attribute + "'");
  }
  const std::string value = text;
  if (value.find("${") != std::string::npos || value.find("$(") != std::string::npos) {
    Fail(element, std::string("has the attribute '") + attribute + "' with the value '" + value +
                      "', which xacro has to replace first");
  }
  return value;
}

/// Removes the first word from a text. The result is empty if there is none.
std::string_view TakeWord(std::string_view& text) {
  constexpr std::string_view kSpace = " \t\n\v\f\r";
  text.remove_prefix(std::min(text.find_first_not_of(kSpace), text.size()));
  const std::string_view word = text.substr(0, text.find_first_of(kSpace));
  text.remove_prefix(word.size());
  return word;
}

/// The number that is written as the given word, or NaN if it is something else.
double ParseNumber(std::string_view word) {
  constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
  double number = kNan;
#ifdef __cpp_lib_to_chars
  if (word.starts_with('+') && !word.starts_with("+-")) word.remove_prefix(1);
  const char* const end = word.data() + word.size();
  const auto [rest, error] = std::from_chars(word.data(), end, number);
  return error == std::errc() && rest == end ? number : kNan;
#else
  // Some versions of the standard library cannot do this for the type `double` yet. The streams add
  // about 200 kB to a program for a microcontroller.
  std::istringstream stream{std::string(word)};
  stream.imbue(std::locale::classic());
  return stream >> number && stream.peek() == std::istringstream::traits_type::eof() ? number
                                                                                     : kNan;
#endif
}

/// An attribute that has to exist and to consist of finite numbers with white space between them.
template <int kSize>
Eigen::Vector<double, kSize> ReadNumbers(const XMLElement& element, const char* attribute) {
  const std::string text = ReadText(element, attribute);
  std::string_view rest = text;
  Eigen::Vector<double, kSize> values;
  for (double& value : values) value = ParseNumber(TakeWord(rest));
  if (!values.allFinite() || !TakeWord(rest).empty()) {
    Fail(element, std::string("has the attribute '") + attribute + "' with the value '" + text +
                      "' instead of " + std::to_string(kSize) + " finite number(s)");
  }
  return values;
}

double ReadNumber(const XMLElement& element, const char* attribute) {
  return ReadNumbers<1>(element, attribute).value();
}
double ReadNumberOr(double fallback, const XMLElement& element, const char* attribute) {
  return element.Attribute(attribute) == nullptr ? fallback : ReadNumber(element, attribute);
}
Vector3d ReadVectorOr(const Vector3d& fallback, const XMLElement& element, const char* attribute) {
  return element.Attribute(attribute) == nullptr ? fallback : ReadNumbers<3>(element, attribute);
}

/// All elements with the given name that are directly inside of another one.
std::vector<const XMLElement*> ChildrenOf(const XMLElement& parent, const char* name) {
  std::vector<const XMLElement*> children;
  for (const XMLElement* child = parent.FirstChildElement(name); child != nullptr;
       child = child->NextSiblingElement(name)) {
    children.push_back(child);
  }
  return children;
}

/// The element with the given name directly inside of another one, or null. There can only be one:
/// other programs disagree about which of several counts.
const XMLElement* FindChild(const XMLElement& parent, const char* name) {
  const XMLElement* const child = parent.FirstChildElement(name);
  if (child != nullptr && child->NextSiblingElement(name) != nullptr) {
    Fail(parent, std::string("has more than one <") + name + ">");
  }
  return child;
}

// --- Spelling -----------------------------------------------------------------------------------

/// Number of typos that turn one name into the other one: letters that are missing, superfluous or
/// replaced by another one, and neighbors that are swapped. Capital and small letters are the same.
int CountTypos(std::string_view a, std::string_view b) {
  const auto to_lower = [](char c) {
    return 'A' <= c && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
  };
  const auto are_same = [&](std::size_t i, std::size_t j) {
    return to_lower(a[i - 1]) == to_lower(b[j - 1]);
  };
  // The number for the first i letters of one name and the first j letters of the other one
  std::vector<std::vector<int>> typos(a.size() + 1, std::vector<int>(b.size() + 1));
  for (std::size_t i = 0; i <= a.size(); ++i) {
    for (std::size_t j = 0; j <= b.size(); ++j) {
      if (i == 0 || j == 0) {
        typos[i][j] = static_cast<int>(i + j);
        continue;
      }
      typos[i][j] = std::min({typos[i - 1][j] + 1, typos[i][j - 1] + 1,
                              typos[i - 1][j - 1] + (are_same(i, j) ? 0 : 1)});
      if (i > 1 && j > 1 && are_same(i, j - 1) && are_same(i - 1, j)) {
        typos[i][j] = std::min(typos[i][j], typos[i - 2][j - 2] + 1);
      }
    }
  }
  return typos[a.size()][b.size()];
}

using Names = std::initializer_list<std::string_view>;

/// The name that was probably meant by one that is not known, or nothing if it is not similar to
/// any of them.
std::string_view FindSimilar(std::string_view name, const Names& known_names) {
  if (std::ranges::find(known_names, name) != known_names.end()) return {};
  const auto distance = [name](std::string_view known) { return CountTypos(name, known); };
  const auto nearest = std::ranges::min_element(known_names, {}, distance);
  constexpr int kMaxNumTypos = 2;
  return nearest != known_names.end() && distance(*nearest) <= kMaxNumTypos ? *nearest
                                                                            : std::string_view();
}

/// Rejects misspelled names of elements and attributes directly inside of an element, and what the
/// program xacro would replace by a part of the robot. All others that the format does not know are
/// extensions for some program, and ignored. So is an attribute if the right one is there as well,
/// such as `iyx` next to `ixy`.
void CheckSpelling(const XMLElement& element, const Names& children, const Names& attributes) {
  for (const XMLElement* child = element.FirstChildElement(); child != nullptr;
       child = child->NextSiblingElement()) {
    if (std::string_view(child->Name()).starts_with("xacro:")) {
      Fail(*child,
           "is an instruction for xacro, which has to process this file first; if the robot is "
           "complete without it, remove it");
    }
    if (const std::string_view similar = FindSimilar(child->Name(), children); !similar.empty()) {
      Fail(*child, "is unknown; did you mean <" + std::string(similar) + ">?");
    }
  }
  for (const tinyxml2::XMLAttribute* attribute = element.FirstAttribute(); attribute != nullptr;
       attribute = attribute->Next()) {
    const std::string name = attribute->Name();
    const std::string similar(FindSimilar(name, attributes));
    if (!similar.empty() && element.Attribute(similar.c_str()) == nullptr) {
      Fail(element, "has the unknown attribute '" + name + "'; did you mean '" + similar + "'?");
    }
  }
}

// --- Elements of the format ---------------------------------------------------------------------

/// The version of the format. A file that does not mention it has the first one.
double VersionOf(const XMLElement& element) {
  return ReadNumberOr(1.0, *element.GetDocument()->FirstChildElement("robot"), "version");
}

Matrix3d ReadRotation(const XMLElement& origin) {
  if (origin.Attribute("quat_xyzw") == nullptr) {
    // Roll, pitch and yaw are rotations about fixed axes in this order
    const Vector3d rpy = ReadVectorOr(Vector3d::Zero(), origin, "rpy");
    return (AngleAxisd(rpy.z(), Vector3d::UnitZ()) * AngleAxisd(rpy.y(), Vector3d::UnitY()) *
            AngleAxisd(rpy.x(), Vector3d::UnitX()))
        .toRotationMatrix();
  }
  // Other programs ignore the quaternion if the version is lower, and would see another robot
  if (VersionOf(origin) < 1.1) Fail(origin, "needs <robot version=\"1.1\"> to use 'quat_xyzw'");
  if (origin.Attribute("rpy") != nullptr) Fail(origin, "has both 'rpy' and 'quat_xyzw'");
  const Eigen::Vector4d quaternion = ReadNumbers<4>(origin, "quat_xyzw");
  const double size = quaternion.lpNorm<Eigen::Infinity>();
  if (size < 1e-9) Fail(origin, "has a quaternion of length zero");
  // The division avoids the square of a huge number
  return Eigen::Quaterniond(quaternion / size).normalized().toRotationMatrix();
}

Pose<double> ReadOrigin(const XMLElement& parent) {
  Pose<double> pose = Pose<double>::Identity();
  if (const XMLElement* const origin = FindChild(parent, "origin")) {
    CheckSpelling(*origin, {}, {"xyz", "rpy", "quat_xyzw"});
    pose.translation() = ReadVectorOr(Vector3d::Zero(), *origin, "xyz");
    pose.linear() = ReadRotation(*origin);
  }
  return pose;
}

Inertia ReadInertia(const XMLElement& link) {
  const XMLElement* const inertial = FindChild(link, "inertial");
  if (inertial == nullptr) return {};
  CheckSpelling(*inertial, {"origin", "mass", "inertia"}, {});
  const XMLElement* const mass = FindChild(*inertial, "mass");
  const XMLElement* const inertia = FindChild(*inertial, "inertia");
  if (mass == nullptr || inertia == nullptr) Fail(*inertial, "needs <mass> and <inertia>");
  CheckSpelling(*mass, {}, {"value"});
  CheckSpelling(*inertia, {}, {"ixy", "ixz", "iyz", "ixx", "iyy", "izz"});

  // All numbers are read before `<<`: Eigen stops a debug build if an exception interrupts it
  const double mass_value = ReadNumber(*mass, "value");
  const Vector3d moments{ReadNumber(*inertia, "ixx"), ReadNumber(*inertia, "iyy"),
                         ReadNumber(*inertia, "izz")};
  const Vector3d products{ReadNumberOr(0.0, *inertia, "ixy"), ReadNumberOr(0.0, *inertia, "ixz"),
                          ReadNumberOr(0.0, *inertia, "iyz")};
  if (mass_value < 0.0) Fail(*mass, "must not be negative");
  InertialParameters parameters;
  parameters << mass_value, Vector3d::Zero(), moments, products;
  return MapInertia(ReadOrigin(*inertial), Inertia::FromParameters(parameters));
}

Joint ReadJoint(const XMLElement& element, const std::string& type) {
  if (type == "fixed") return Joint::Fixed();
  if (type == "floating") return Joint::Free();
  Vector3d axis = Vector3d::UnitX();
  if (const XMLElement* const node = FindChild(element, "axis")) {
    CheckSpelling(*node, {}, {"xyz"});
    axis = ReadNumbers<3>(*node, "xyz");
    const double size = axis.lpNorm<Eigen::Infinity>();
    if (size < 1e-9) Fail(*node, "must not be zero");
    axis /= size;  // avoids the square of a huge number
  }
  if (type == "planar") return Joint::Planar(axis);
  if (type == "prismatic") return Joint::Prismatic(axis);
  if (type == "revolute" || type == "continuous") return Joint::Revolute(axis);
  Fail(element, "has the unknown type '" + type + "'");
}

/// The limits of a joint with one degree of freedom.
DofLimits ReadLimits(const XMLElement& joint, const std::string& type) {
  DofLimits limits;
  const XMLElement* const limit = FindChild(joint, "limit");
  if (limit == nullptr) return limits;
  CheckSpelling(*limit, {}, {"lower", "upper", "velocity", "effort"});
  if (type != "continuous") {
    const bool is_optional = VersionOf(joint) < 1.2;
    limits.lower = is_optional ? ReadNumberOr(0.0, *limit, "lower") : ReadNumber(*limit, "lower");
    limits.upper = is_optional ? ReadNumberOr(0.0, *limit, "upper") : ReadNumber(*limit, "upper");
    if (limits.lower > limits.upper) Fail(*limit, "has a lower limit above the upper one");
  }
  const auto read_size = [limit](const char* attribute) {
    const double size = ReadNumberOr(DofLimits::kNone, *limit, attribute);
    if (size < 0.0) Fail(*limit, std::string("has a negative '") + attribute + "'");
    return size;
  };
  limits.velocity = read_size("velocity");
  limits.effort = read_size("effort");
  return limits;
}

// --- The tree -----------------------------------------------------------------------------------

class UrdfReader {
 public:
  UrdfReader(const XMLElement& robot, const UrdfOptions& options)
      : robot_(robot), options_(options) {
    CheckSpelling(robot_, {"link", "joint"}, {"name", "version"});
    if (const double version = VersionOf(robot_); version < 1.0 || version > 1.2) {
      Fail(robot_, "has the unknown version '" + ReadText(robot_, "version") +
                       "', the known ones are 1.0 to 1.2");
    }
    if (const XMLElement* const inertial = FindChild(robot_, "inertial")) {
      Fail(*inertial, "has to be inside of a <link>");
    }
    for (const XMLElement* const link : ChildrenOf(robot_, "link")) {
      CheckSpelling(*link, {"inertial"}, {"name"});
      if (!link_elements_.emplace(ReadText(*link, "name"), link).second) {
        Fail(*link, "exists more than once");
      }
    }
    const std::vector<const XMLElement*> joints = ChildrenOf(robot_, "joint");
    for (const XMLElement* const joint : joints) {
      if (!joints_.insert(ReadText(*joint, "name")).second) Fail(*joint, "exists more than once");
    }
    for (const XMLElement* const joint : joints) AddJoint(*joint);
    AddRoot();
  }

  [[nodiscard]] RobotModel Build() const {
    const RobotModel model = Assemble();
    if (options_.require_physical_inertias) CheckInertias(model);
    return options_.merge_fixed_joints ? MergeFixedJoints(model) : model;
  }

 private:
  /// The name of the link that the `<parent>` or the `<child>` of a joint refers to.
  [[nodiscard]] std::string FindLink(const XMLElement& joint, const char* role) const {
    const XMLElement* const node = FindChild(joint, role);
    if (node == nullptr) Fail(joint, std::string("needs <") + role + ">");
    CheckSpelling(*node, {}, {"link"});
    const std::string name = ReadText(*node, "link");
    if (!link_elements_.contains(name)) {
      Fail(*node, "refers to the unknown link '" + name + "'" +
                      (name == kWorldName ? "; add <link name=\"world\"/>" : ""));
    }
    return name;
  }

  /// Which joint the given one follows, if it does.
  [[nodiscard]] Mimic ReadMimic(const XMLElement& joint) const {
    const XMLElement* const node = FindChild(joint, "mimic");
    if (node == nullptr || options_.ignore_mimic) return {};
    CheckSpelling(*node, {}, {"joint", "multiplier", "offset"});
    const std::string leader = ReadText(*node, "joint");
    if (!joints_.contains(leader)) {
      Fail(*node, "refers to the unknown joint '" + leader +
                      "'; correct it, or see UrdfOptions::ignore_mimic");
    }
    return {.joint = leader,
            .multiplier = ReadNumberOr(1.0, *node, "multiplier"),
            .offset = ReadNumberOr(0.0, *node, "offset")};
  }

  void AddJoint(const XMLElement& joint) {
    CheckSpelling(joint, {"parent", "child", "origin", "axis", "limit", "mimic"}, {"name", "type"});
    const std::string name = ReadText(joint, "name");
    const std::string type = ReadText(joint, "type");
    const std::string child = FindLink(joint, "child");
    if (!moved_links_.insert(child).second) {
      Fail(joint, "is the second joint that moves the link '" + child + "'");
    }
    links_.push_back({.name = child,
                      .parent = FindLink(joint, "parent"),
                      .joint = ReadJoint(joint, type),
                      .placement = ReadOrigin(joint),
                      .inertia = ReadInertia(*link_elements_.at(child)),
                      .joint_name = name});
    Link& link = links_.back();
    if (link.joint.nv() == 0) return;
    link.mimic = ReadMimic(joint);
    if (link.joint.nv() == 1 && link.mimic.joint.empty()) link.limits = {ReadLimits(joint, type)};
  }

  /// The root is the only link that is not moved by a joint of the file.
  void AddRoot() {
    std::string root;
    for (const XMLElement* const link : ChildrenOf(robot_, "link")) {
      const std::string name = ReadText(*link, "name");
      if (moved_links_.contains(name)) continue;
      if (!root.empty()) Fail(*link, "is not connected to the root link '" + root + "'");
      root = name;
    }
    if (root.empty() && moved_links_.empty()) {
      Fail(robot_,
           "has no links; if xacro wrote this file, its input only defines macros and never calls "
           "one");
    }
    if (root.empty()) {
      Fail(robot_, "has no root link, because every link is the child of a joint");
    }
    if (root == kWorldName && moved_links_.empty()) Fail(robot_, "has no link besides the world");
    if (root == kWorldName) {
      if (options_.root_joint.nv() > 0) {
        Fail(robot_, "is fixed to the world, which contradicts UrdfOptions::root_joint");
      }
      return;
    }
    std::string joint_name = "root_joint";
    while (joints_.contains(joint_name)) joint_name += '_';
    links_.push_back({.name = root,
                      .joint = options_.root_joint,
                      .inertia = ReadInertia(*link_elements_.at(root)),
                      .joint_name = joint_name});
  }

  [[nodiscard]] RobotModel Assemble() const {
    const char* const name = robot_.Attribute("name");
    // The builder finds the remaining mistakes, for example links that form a loop
    RobotBuilder builder(name == nullptr ? "" : name, Locate(robot_) + "is not valid: ");
    for (const Link& link : links_) builder.AddLink(link);
    return builder.Build();
  }

  void CheckInertias(const RobotModel& model) const {
    const internal::ScrewTree tree(model);
    for (const Body& body : model.bodies()) {
      if (tree.Last(body.id) >= 0 && body.inertia.mass() > 0.0 &&
          !body.inertia.IsPhysicallyConsistent()) {
        Fail(*link_elements_.at(body.name), "has an inertia that no rigid body can have");
      }
    }
  }

  const XMLElement& robot_;
  const UrdfOptions& options_;
  std::map<std::string, const XMLElement*> link_elements_;
  std::set<std::string> joints_;
  std::set<std::string> moved_links_;
  std::vector<Link> links_;
};

}  // namespace

RobotModel internal::ReadUrdf(std::string_view xml, std::string source,
                              const UrdfOptions& options) {
  if (xml.find('<') == std::string_view::npos) {
    Throw<ModelError>(source + ", line 1: the text is " +
                      (xml.empty() ? "empty" : "no XML, but maybe the name of a file"));
  }
  tinyxml2::XMLDocument document;
  document.SetUserData(&source);
  if (document.Parse(xml.data(), xml.size()) != tinyxml2::XML_SUCCESS) {
    Throw<ModelError>(source + ", line " + std::to_string(document.ErrorLineNum()) + ": " +
                      DescribeError(document));
  }
  const XMLElement* const robot = document.FirstChildElement("robot");
  if (robot == nullptr) Throw<ModelError>(source + ", line 1: there is no <robot>");
  return UrdfReader(*robot, options).Build();
}

}  // namespace axode
