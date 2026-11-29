#include "itu/retarget.hpp"

#include "golden_common.hpp"

#include <gtest/gtest.h>

using namespace itu;

TEST(Retarget, FullUpperBodyGolden) {
  LOAD_GOLDEN_OR_SKIP("retarget.json", data);
  for (const auto& c : data) {
    AlignedFrame aligned;
    for (auto it = c["aligned_keypoints"].begin(); it != c["aligned_keypoints"].end(); ++it)
      aligned.keypoints[it.key()] = golden::vec3(it.value());
    aligned.rotation = Eigen::Matrix3d::Identity();
    aligned.rpy = Eigen::Vector3d(c["rpy"][0].get<double>(), c["rpy"][1].get<double>(),
                                  c["rpy"][2].get<double>());

    RobotGeometry robot{c["robot"]["upper"].get<double>(), c["robot"]["lower"].get<double>(),
                        {0.0, 0.0, 0.0}};
    if (c.contains("kinematics")) robot.kinematics = c["kinematics"].get<std::string>();
    Calibration cal;
    cal.operator_arm_length = c["calibration"]["operator_arm_length"].get<double>();
    for (auto it = c["calibration"]["rest_offsets"].begin();
         it != c["calibration"]["rest_offsets"].end(); ++it)
      cal.rest_offsets[it.key()] = it.value().get<double>();

    JointMap out = retarget_full_upper_body(aligned, robot, cal, c["decouple"].get<bool>());

    const auto& expected = c["expected"];
    ASSERT_EQ(out.size(), expected.size()) << c["name"];
    for (auto it = expected.begin(); it != expected.end(); ++it) {
      ASSERT_TRUE(out.count(it.key())) << c["name"] << " missing joint " << it.key();
      EXPECT_NEAR(out[it.key()], it.value().get<double>(), 1e-9)
          << c["name"] << " joint " << it.key();
    }
  }
}

// Noisy near-singular sequences with prev = previous output (branch choice,
// nearest representative, singularity cone blends).
TEST(Retarget, ContinuitySequencesGolden) {
  LOAD_GOLDEN_OR_SKIP("retarget_seq.json", data);
  for (const auto& seq : data) {
    RobotGeometry robot{0.25, 0.25, {0.0, 0.0, 0.0}};
    robot.kinematics = seq["kinematics"].get<std::string>();
    const Side side = seq["side"].get<std::string>() == "right" ? Side::Right : Side::Left;
    Calibration cal;
    cal.operator_arm_length = 0.5;
    for (auto it = seq["rest_offsets"].begin(); it != seq["rest_offsets"].end(); ++it)
      cal.rest_offsets[it.key()] = it.value().get<double>();
    int i = 0;
    for (const auto& st : seq["steps"]) {
      AlignedFrame a;
      for (auto it = st["keypoints"].begin(); it != st["keypoints"].end(); ++it)
        a.keypoints[it.key()] = golden::vec3(it.value());
      a.rotation = Eigen::Matrix3d::Identity();
      a.rpy = Eigen::Vector3d::Zero();
      JointMap prev;
      const bool has_prev = !st["prev"].is_null();
      if (has_prev)
        for (auto it = st["prev"].begin(); it != st["prev"].end(); ++it)
          prev[it.key()] = it.value().get<double>();
      JointRangeMap limits;
      if (seq.contains("limits"))
        for (auto it = seq["limits"].begin(); it != seq["limits"].end(); ++it)
          limits[it.key()] = {it.value()[0].get<double>(), it.value()[1].get<double>()};
      const JointMap out = retarget_arm(a, side, robot, cal, false, has_prev ? &prev : nullptr,
                                        limits.empty() ? nullptr : &limits);
      const auto& exp = st["expected"];
      ASSERT_EQ(out.size(), exp.size());
      for (auto it = exp.begin(); it != exp.end(); ++it)
        EXPECT_NEAR(out.at(it.key()), it.value().get<double>(), 1e-9)
            << robot.kinematics << " step " << i << " " << it.key();
      ++i;
    }
  }
}

TEST(Retarget, MissingArmKeypointThrows) {
  AlignedFrame aligned;
  aligned.keypoints["right_shoulder"] = {-0.2, -0.3, 0.0};
  aligned.keypoints["right_elbow"] = {0, 0, 0};  // zero-vector -> rejected
  aligned.keypoints["right_wrist"] = {-0.7, -0.3, 0.0};
  RobotGeometry robot{0.25, 0.25, {0, 0, 0}};
  Calibration cal;
  cal.operator_arm_length = 0.5;
  EXPECT_THROW(retarget_arm(aligned, Side::Right, robot, cal), SingularConfigurationError);
  AlignedFrame no_arm;  // key absent -> unusable arm, not std::out_of_range
  EXPECT_THROW(retarget_arm(no_arm, Side::Left, robot, cal), SingularConfigurationError);
}

TEST(Retarget, UnknownKinematicsThrows) {
  EXPECT_NO_THROW(check_kinematics("ubp"));
  EXPECT_NO_THROW(check_kinematics("upperbody_sim"));
  EXPECT_THROW(check_kinematics("nope"), std::invalid_argument);
}

namespace {
AlignedFrame aligned_from_json(const golden::json& f) {
  AlignedFrame a;
  for (auto it = f["keypoints"].begin(); it != f["keypoints"].end(); ++it)
    a.keypoints[it.key()] = golden::vec3(it.value());
  a.rotation = Eigen::Matrix3d::Identity();
  a.rpy = golden::vec3(f["rpy"]);
  return a;
}

void expect_joints(const JointMap& got, const golden::json& exp, const std::string& ctx) {
  ASSERT_EQ(got.size(), exp.size()) << ctx;
  for (auto it = exp.begin(); it != exp.end(); ++it) {
    ASSERT_TRUE(got.count(it.key())) << ctx << " missing " << it.key();
    EXPECT_NEAR(got.at(it.key()), it.value().get<double>(), 1e-9) << ctx << " " << it.key();
  }
}
}  // namespace

// CalibrationCollector over a seeded noisy sequence: deque eviction, a frame
// whose right arm fails, finalise with/without robot (circular-mean rest
// offsets), then retargeting with those offsets.
TEST(Retarget, CalibrationCollectorGolden) {
  LOAD_GOLDEN_OR_SKIP("calibration.json", data);
  const int target = data["target_frames"].get<int>();
  std::vector<AlignedFrame> frames;
  for (const auto& f : data["frames"]) frames.push_back(aligned_from_json(f));
  RobotGeometry robot{data["robot"]["upper"].get<double>(), data["robot"]["lower"].get<double>(),
                      {0.0, 0.0, 0.0}};

  {
    CalibrationCollector col(target);
    for (const auto& f : frames) col.push(f);
    ASSERT_TRUE(col.ready());
    Calibration cal = col.finalise();
    EXPECT_NEAR(cal.operator_arm_length,
                data["no_robot"]["operator_arm_length"].get<double>(), 1e-9);
    EXPECT_TRUE(cal.rest_offsets.empty());
  }
  auto check = [&](const std::vector<AlignedFrame>& seq, const golden::json& with_robot,
                   const std::string& tag) {
    for (const auto& r : with_robot) {
      const bool decouple = r["decouple"].get<bool>();
      const std::string ctx = tag + (decouple ? " decoupled" : " coupled");
      CalibrationCollector col(target);
      for (const auto& f : seq) col.push(f);
      Calibration cal = col.finalise(robot, decouple);
      EXPECT_NEAR(cal.operator_arm_length, r["operator_arm_length"].get<double>(), 1e-9) << ctx;
      expect_joints(cal.rest_offsets, r["rest_offsets"], ctx + " rest_offsets");
      const auto& after = r["retarget_last4"];
      for (std::size_t i = 0; i < after.size(); ++i) {
        const auto& f = seq[seq.size() - after.size() + i];
        expect_joints(retarget_full_upper_body(f, robot, cal, decouple), after[i],
                      ctx + " retarget[" + std::to_string(i) + "]");
      }
    }
  };
  check(frames, data["with_robot"], "mixed");
  if (data.contains("rest_frames")) {
    std::vector<AlignedFrame> rest;
    for (const auto& f : data["rest_frames"]) rest.push_back(aligned_from_json(f));
    ASSERT_FALSE(data["rest_with_robot"][0]["rest_offsets"].empty());  // positive path covered
    check(rest, data["rest_with_robot"], "rest");
  }
}

TEST(Retarget, EstimateArmLengthGolden) {
  LOAD_GOLDEN_OR_SKIP("calibration.json", data);
  for (const auto& c : data["arm_length"]) {
    KeypointMap kp;
    for (auto it = c["keypoints"].begin(); it != c["keypoints"].end(); ++it)
      kp[it.key()] = golden::vec3(it.value());
    EXPECT_NEAR(estimate_arm_length(kp), c["expected"].get<double>(), 1e-9);
  }
}
