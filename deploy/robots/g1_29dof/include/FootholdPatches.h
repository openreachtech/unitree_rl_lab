// G1-Fpm: the foothold_patches observation (tasks/locomotion/mdp/foothold_prediction.py).
//
// 1. The FPM (exported/fpm.onnx) maps proprioception and the command to the next two footholds
//    (x, y) in the yaw-aligned pelvis frame. Input, unscaled: ang vel (base), projected gravity,
//    command, joint pos - default, joint vel (policy joint order).
// 2. Around each foothold, k x k points on the 5 cm lattice (snapped, x outer, y inner) are read
//    from the height map by nearest cell, as pelvis_z - z - offset.
// Output: [p1 (2), patch1 (k*k), p2 (2), patch2 (k*k)]; deploy.yaml clips it to [-1, 1].
//
// The map comes from g1_perception's fpm_map over DDS (ROS 2 /fpm/map, /fpm/pose):
//   rt/fpm/map   PointCloud2, odom: the m x m grid as (x, y, z) points, x outer
//   rt/fpm/pose  PoseStamped, odom -> pelvis
// Without a map younger than kMaxAge the patches read flat ground (0), with a warning.
//
// For the MuJoCo viewer (unitree_mujoco draws them green / red against the true terrain):
//   rt/fpm/patches  PointCloud2, the 2 k^2 points read this step as float32 (x, y, z): x, y in
//                   the yaw-aligned pelvis frame, z the ground height the map gave, minus pelvis z.
//                   Not sent while there is no map.

#pragma once

#include <unitree/idl/ros2/PointCloud2_.hpp>
#include <unitree/idl/ros2/PoseStamped_.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <spdlog/spdlog.h>
#include "onnxruntime_cxx_api.h"
#include "isaaclab/envs/manager_based_rl_env.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace fpm
{

/// The command the policy saw this step (keyboard_velocity_commands sets it); the FPM takes the same.
inline std::array<float, 3> velocity_command = {0.0f, 0.0f, 0.0f};

class MapReceiver
{
public:
    static constexpr double kMaxAge = 0.5;  // s

    struct Snapshot
    {
        bool ok = false;
        int m = 0;
        float x0 = 0.0f, y0 = 0.0f;      // odom position of cell [0, 0]
        std::vector<float> z;            // m * m, x outer
        float px = 0.0f, py = 0.0f, pz = 0.0f, yaw = 0.0f;  // pelvis in odom
    };

    static MapReceiver& instance()
    {
        static MapReceiver receiver;
        return receiver;
    }

    Snapshot get()
    {
        std::lock_guard<std::mutex> lock(mtx_);
        Snapshot s = snap_;
        const auto now = clock::now();
        s.ok = s.m > 0 && age(now, map_time_) < kMaxAge && age(now, pose_time_) < kMaxAge;
        return s;
    }

private:
    using clock = std::chrono::steady_clock;

    static double age(clock::time_point now, clock::time_point t)
    {
        return std::chrono::duration<double>(now - t).count();
    }

    MapReceiver()
    {
        map_sub_ = std::make_shared<unitree::robot::ChannelSubscriber<sensor_msgs::msg::dds_::PointCloud2_>>("rt/fpm/map");
        map_sub_->InitChannel([this](const void* msg) { on_map(*static_cast<const sensor_msgs::msg::dds_::PointCloud2_*>(msg)); }, 1);
        pose_sub_ = std::make_shared<unitree::robot::ChannelSubscriber<geometry_msgs::msg::dds_::PoseStamped_>>("rt/fpm/pose");
        pose_sub_->InitChannel([this](const void* msg) { on_pose(*static_cast<const geometry_msgs::msg::dds_::PoseStamped_*>(msg)); }, 1);
    }

    void on_map(const sensor_msgs::msg::dds_::PointCloud2_& msg)
    {
        const size_t n = size_t(msg.width()) * msg.height();
        const int m = int(std::lround(std::sqrt(double(n))));
        if (n == 0 || size_t(m) * m != n || msg.point_step() < 12 || msg.data().size() < n * msg.point_step()) return;
        std::vector<float> z(n);
        float x0, y0;
        const uint8_t* p = msg.data().data();
        std::memcpy(&x0, p, 4);
        std::memcpy(&y0, p + 4, 4);
        for (size_t i = 0; i < n; ++i) std::memcpy(&z[i], p + i * msg.point_step() + 8, 4);
        std::lock_guard<std::mutex> lock(mtx_);
        snap_.m = m;
        snap_.x0 = x0;
        snap_.y0 = y0;
        snap_.z = std::move(z);
        map_time_ = clock::now();
    }

    void on_pose(const geometry_msgs::msg::dds_::PoseStamped_& msg)
    {
        const auto& p = msg.pose().position();
        const auto& q = msg.pose().orientation();
        std::lock_guard<std::mutex> lock(mtx_);
        snap_.px = float(p.x());
        snap_.py = float(p.y());
        snap_.pz = float(p.z());
        snap_.yaw = float(std::atan2(2.0 * (q.w() * q.z() + q.x() * q.y()), 1.0 - 2.0 * (q.y() * q.y() + q.z() * q.z())));
        pose_time_ = clock::now();
    }

    std::mutex mtx_;
    Snapshot snap_;
    clock::time_point map_time_{}, pose_time_{};
    std::shared_ptr<unitree::robot::ChannelSubscriber<sensor_msgs::msg::dds_::PointCloud2_>> map_sub_;
    std::shared_ptr<unitree::robot::ChannelSubscriber<geometry_msgs::msg::dds_::PoseStamped_>> pose_sub_;
};

/// The points the patches read, for the sim viewer (rt/fpm/patches; see the top of this file).
inline void publish_patch_points(const std::vector<float>& xyz)
{
    static auto pub = [] {
        auto p = std::make_shared<unitree::robot::ChannelPublisher<sensor_msgs::msg::dds_::PointCloud2_>>("rt/fpm/patches");
        p->InitChannel();
        return p;
    }();
    sensor_msgs::msg::dds_::PointCloud2_ msg;
    msg.height(1);
    msg.width(uint32_t(xyz.size() / 3));
    msg.point_step(12);
    msg.row_step(uint32_t(xyz.size() * 4));
    msg.is_dense(true);
    msg.data().resize(xyz.size() * 4);
    std::memcpy(msg.data().data(), xyz.data(), xyz.size() * 4);
    pub->Write(msg);
}

/// The foothold prediction model: x (1, n) -> footholds (1, 4).
class FootholdModel
{
public:
    explicit FootholdModel(const std::string& path)
    : env_(ORT_LOGGING_LEVEL_WARNING, "fpm")
    {
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(1);
        session_ = std::make_unique<Ort::Session>(env_, path.c_str(), options);
        num_inputs_ = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape()[1];
        spdlog::info("FPM: {} ({} inputs)", path, num_inputs_);
    }

    std::array<float, 4> operator()(std::vector<float>& x)
    {
        if (int64_t(x.size()) != num_inputs_)
            throw std::runtime_error("FPM: " + std::to_string(x.size()) + " inputs, model takes " + std::to_string(num_inputs_));
        auto mem = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
        const int64_t shape[2] = {1, num_inputs_};
        auto input = Ort::Value::CreateTensor<float>(mem, x.data(), x.size(), shape, 2);
        const char* in_names[] = {"x"};
        const char* out_names[] = {"footholds"};
        auto out = session_->Run(Ort::RunOptions{nullptr}, in_names, &input, 1, out_names, 1);
        const float* f = out.front().GetTensorData<float>();
        return {f[0], f[1], f[2], f[3]};
    }

private:
    Ort::Env env_;
    std::unique_ptr<Ort::Session> session_;
    int64_t num_inputs_ = 0;
};

}  // namespace fpm

namespace isaaclab
{

// params: patch_size, resolution, offset, fpm (absolute path; State_RLBase resolves it)
REGISTER_OBSERVATION(foothold_patches)
{
    const int k = params["patch_size"].as<int>();
    const float res = params["resolution"].as<float>();
    const float offset = params["offset"].as<float>();
    static fpm::FootholdModel model(params["fpm"].as<std::string>());

    const auto& d = env->robot->data;
    std::vector<float> x;
    x.insert(x.end(), d.root_ang_vel_b.data(), d.root_ang_vel_b.data() + 3);
    x.insert(x.end(), d.projected_gravity_b.data(), d.projected_gravity_b.data() + 3);
    x.insert(x.end(), fpm::velocity_command.begin(), fpm::velocity_command.end());
    for (int i = 0; i < d.joint_pos.size(); ++i) x.push_back(d.joint_pos[i] - d.default_joint_pos[i]);
    for (int i = 0; i < d.joint_vel.size(); ++i) x.push_back(d.joint_vel[i]);
    const auto foot = model(x);

    const auto map = fpm::MapReceiver::instance().get();
    static bool had_map = false;
    if (!map.ok)
    {
        static auto last = std::chrono::steady_clock::time_point{};
        if (std::chrono::steady_clock::now() - last > std::chrono::seconds(2))
        {
            spdlog::error("foothold_patches: no height map on rt/fpm/map + rt/fpm/pose; reading flat ground");
            last = std::chrono::steady_clock::now();
        }
    }
    else if (!had_map) spdlog::info("foothold_patches: height map OK");
    had_map = map.ok;
    const float c = std::cos(map.yaw), s = std::sin(map.yaw);
    const int cx0 = int(std::nearbyint(map.x0 / res)), cy0 = int(std::nearbyint(map.y0 / res));

    std::vector<float> out, points;
    out.reserve(2 * (2 + k * k));
    points.reserve(2 * k * k * 3);
    for (int f = 0; f < 2; ++f)
    {
        out.push_back(foot[2 * f]);
        out.push_back(foot[2 * f + 1]);
        const float sx = std::nearbyint(foot[2 * f] / res), sy = std::nearbyint(foot[2 * f + 1] / res);
        for (int a = 0; a < k; ++a)
        {
            for (int b = 0; b < k; ++b)
            {
                if (!map.ok) { out.push_back(0.0f); continue; }
                const float bx = (sx + a - k / 2) * res, by = (sy + b - k / 2) * res;
                const float ox = map.px + c * bx - s * by, oy = map.py + s * bx + c * by;
                const int ix = std::clamp(int(std::nearbyint(ox / res)) - cx0, 0, map.m - 1);
                const int iy = std::clamp(int(std::nearbyint(oy / res)) - cy0, 0, map.m - 1);
                out.push_back(map.pz - map.z[ix * map.m + iy] - offset);
                points.insert(points.end(), {bx, by, map.z[ix * map.m + iy] - map.pz});
            }
        }
    }
    if (map.ok) fpm::publish_patch_points(points);
    return out;
}

}  // namespace isaaclab
