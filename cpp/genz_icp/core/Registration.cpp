// MIT License
//
// Copyright (c) 2022 Ignacio Vizzo, Tiziano Guadagnino, Benedikt Mersch, Cyrill Stachniss.
// Modified by Daehan Lee, Hyungtae Lim, and Soohee Han, 2024
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "Registration.hpp"

#include <tbb/blocked_range.h>
#include <tbb/parallel_reduce.h>

#include <algorithm>
#include <cmath>
#include <iomanip>  // Added for std::setprecision
#include <iostream>
#include <sophus/se3.hpp>
#include <sophus/so3.hpp>
#include <tuple>

namespace Eigen {
using Matrix6d = Eigen::Matrix<double, 6, 6>;
using Matrix3_6d = Eigen::Matrix<double, 3, 6>;
using Vector6d = Eigen::Matrix<double, 6, 1>;
}  // namespace Eigen

namespace {

// Helper function for squaring
inline double square(double x) { return x * x; }

// Structure to hold JTJ and JTr for parallel reduction
struct ResultTuple {
    Eigen::Matrix6d JTJ;
    Eigen::Vector6d JTr;

    ResultTuple() : JTJ(Eigen::Matrix6d::Zero()), JTr(Eigen::Vector6d::Zero()) {}

    ResultTuple operator+(const ResultTuple &other) const {
        ResultTuple result;
        result.JTJ = JTJ + other.JTJ;
        result.JTr = JTr + other.JTr;
        return result;
    }
};

// Optimized TransformPoints using Eigen matrix operations
void TransformPoints(const Sophus::SE3d &T, std::vector<Eigen::Vector3d> &points) {
    if (points.empty()) return;
    Eigen::Map<Eigen::Matrix3Xd> points_map(reinterpret_cast<double*>(points.data()), 3, points.size());
    points_map = T.rotationMatrix() * points_map;
    points_map.colwise() += T.translation();
}

/**
 * [功能描述]：构建GenZ-ICP算法的线性系统方程组，用于求解变换增量
 * @param src_planar：源点云中的平面点集合
 * @param tgt_planar：目标点云中的平面点集合
 * @param normals：平面点对应的法向量集合
 * @param src_non_planar：源点云中的非平面点集合
 * @param tgt_non_planar：目标点云中的非平面点集合
 * @param kernel：核函数参数，用于鲁棒性权重计算
 * @param alpha：混合权重因子，控制平面约束和点对点约束的平衡
 * @return 返回元组：(JTJ矩阵, JTr向量)，用于求解线性系统 JTJ * dx = -JTr
 */
std::tuple<Eigen::Matrix6d, Eigen::Vector6d> BuildLinearSystem(
    const std::vector<Eigen::Vector3d> &src_planar,
    const std::vector<Eigen::Vector3d> &tgt_planar,
    const std::vector<Eigen::Vector3d> &normals,
    const std::vector<Eigen::Vector3d> &src_non_planar,
    const std::vector<Eigen::Vector3d> &tgt_non_planar,
    double kernel,
    double alpha) {

    // 预计算核函数的平方，避免重复计算
    double kernel_squared = kernel * kernel;

    // Lambda函数：计算平面约束的雅可比矩阵和残差
    auto compute_jacobian_and_residual_planar = [&](size_t i) {
        // 计算平面约束残差：点到平面的距离
        double r_planar = (src_planar[i] - tgt_planar[i]).dot(normals[i]);
        
        // 构建平面约束的雅可比矩阵 (1x6)
        Eigen::Matrix<double, 1, 6> J_planar;
        // 平移部分：法向量的转置
        J_planar.block<1, 3>(0, 0) = normals[i].transpose();
        // 旋转部分：源点与法向量的叉积
        J_planar.block<1, 3>(0, 3) = (src_planar[i].cross(normals[i])).transpose();
        
        return std::make_tuple(J_planar, r_planar);
    };

    // Lambda函数：计算非平面约束的雅可比矩阵和残差
    auto compute_jacobian_and_residual_non_planar = [&](size_t i) {
        // 计算非平面约束残差：点对点距离向量
        const Eigen::Vector3d r_non_planar = src_non_planar[i] - tgt_non_planar[i];
        
        // 构建非平面约束的雅可比矩阵 (3x6)
        Eigen::Matrix3_6d J_non_planar;
        // 平移部分：3x3单位矩阵
        J_non_planar.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity();
        // 旋转部分：源点的反对称矩阵（负号）
        J_non_planar.block<3, 3>(0, 3) = -1.0 * Sophus::SO3d::hat(src_non_planar[i]);
        
        return std::make_tuple(J_non_planar, r_non_planar);
    };

    // 并行计算的主要函数：处理每个数据块
    auto compute = [&](const tbb::blocked_range<size_t> &r, ResultTuple J) -> ResultTuple {
        // 内部Lambda函数：计算鲁棒性权重
        auto Weight = [&](double residual_squared) {
            // 使用Cauchy核函数计算权重：kernel²/(kernel + residual²)²
            double denom = kernel + residual_squared;
            return kernel_squared / (denom * denom);
        };
        
        // 解构获取私有的JTJ和JTr矩阵
        auto &[JTJ_private, JTr_private] = J;
        
        // 遍历当前数据块中的所有索引
        for (size_t i = r.begin(); i < r.end(); ++i) {
            // 判断当前索引是否属于平面点
            if (i < src_planar.size()) {
                // 处理平面约束
                const auto &[J_planar, r_planar] = compute_jacobian_and_residual_planar(i);
                
                // 计算平面约束的鲁棒权重
                double w_planar = Weight(r_planar * r_planar);
                
                // 累积平面约束的贡献到JTJ和JTr
                // 使用alpha权重平衡平面约束的影响
                JTJ_private.noalias() += alpha * J_planar.transpose() * w_planar * J_planar;
                JTr_private.noalias() += alpha * J_planar.transpose() * w_planar * r_planar;
            } else {
                // 处理非平面约束
                size_t index = i - src_planar.size();  // 计算在非平面点集合中的索引
                if (index < src_non_planar.size()) {
                    const auto &[J_non_planar, r_non_planar] = compute_jacobian_and_residual_non_planar(index);
                    
                    // 计算非平面约束的鲁棒权重
                    const double w_non_planar = Weight(r_non_planar.squaredNorm());
                    
                    // 累积非平面约束的贡献到JTJ和JTr
                    // 使用(1-alpha)权重平衡非平面约束的影响
                    JTJ_private.noalias() += (1 - alpha) * J_non_planar.transpose() * w_non_planar * J_non_planar;
                    JTr_private.noalias() += (1 - alpha) * J_non_planar.transpose() * w_non_planar * r_non_planar;
                }
            }
        }
        return J;
    };

    // 计算总的数据点数量（平面点 + 非平面点）
    size_t total_size = src_planar.size() + src_non_planar.size();
    
    // 使用TBB并行归约计算JTJ矩阵和JTr向量
    // 将数据分块并行处理，最后合并结果
    const auto &[JTJ, JTr] = tbb::parallel_reduce(
        tbb::blocked_range<size_t>(0, total_size),           // 数据范围
        ResultTuple(),                                        // 初始值
        compute,                                              // 计算函数
        [](const ResultTuple &a, const ResultTuple &b) { return a + b; });  // 归约函数
    
    // 返回构建好的线性系统
    return std::make_tuple(JTJ, JTr);
}

// Visualization function
void VisualizeStatus(size_t planar_count, size_t non_planar_count, double alpha) {
    const int bar_width = 52;
    const std::string planar_color = "\033[1;38;2;0;119;187m";
    const std::string non_planar_color = "\033[1;38;2;238;51;119m";
    const std::string alpha_color = "\033[1;32m";

    printf("\033[2J\033[1;1H"); // Clear terminal
    std::cout << "====================== GenZ-ICP ======================\n";
    std::cout << non_planar_color << "# of non-planar points: " << non_planar_count << ", ";
    std::cout << planar_color << "# of planar points: " << planar_count << "\033[0m\n";

    std::cout << "Unstructured  <-----  ";
    std::cout << alpha_color << "alpha: " << std::fixed << std::setprecision(3) << alpha << "\033[0m";
    std::cout << "  ----->  Structured\n";

    const int alpha_location = static_cast<int>(bar_width * alpha);
    std::cout << "[";
    for (int i = 0; i < bar_width; ++i) {
        if (i == alpha_location) {
            std::cout << "\033[1;32m█\033[0m";
        } else {
            std::cout << "-";
        }
    }
    std::cout << "]\n";
    std::cout.flush();
}

}  // namespace

namespace genz_icp {

Registration::Registration(int max_num_iteration, double convergence_criterion)
    : max_num_iterations_(max_num_iteration),
      convergence_criterion_(convergence_criterion) {}

/**
 * [功能描述]：执行GenZ-ICP算法的帧配准，通过迭代优化求解最优变换矩阵
 * @param frame：输入的点云帧数据，包含待配准的3D点集合
 * @param voxel_map：目标体素哈希地图，用于寻找对应点关系
 * @param initial_guess：初始变换矩阵猜测值，作为迭代优化的起始点
 * @param max_correspondence_distance：最大对应距离阈值，超过此距离的点对将被排除
 * @param kernel：核函数参数，用于鲁棒性权重计算
 * @return 返回元组：(最终变换矩阵, 最终平面点集, 最终非平面点集)
 */
std::tuple<Sophus::SE3d, std::vector<Eigen::Vector3d>, std::vector<Eigen::Vector3d>> Registration::RegisterFrame(
    const std::vector<Eigen::Vector3d> &frame,
    const VoxelHashMap &voxel_map,
    const Sophus::SE3d &initial_guess,
    double max_correspondence_distance,
    double kernel) {

    // 初始化最终结果点集容器
    std::vector<Eigen::Vector3d> final_planar_points;      // 存储最终的平面点
    std::vector<Eigen::Vector3d> final_non_planar_points;  // 存储最终的非平面点
    final_planar_points.clear();
    final_non_planar_points.clear();

    // 边界条件检查：如果体素地图为空，直接返回初始猜测
    if (voxel_map.Empty()) return std::make_tuple(initial_guess, final_planar_points, final_non_planar_points);

    // 复制源点云并应用初始变换
    std::vector<Eigen::Vector3d> source = frame;
    TransformPoints(initial_guess, source);  // 将源点云变换到初始猜测位置

    // 初始化ICP变换矩阵为单位矩阵
    Sophus::SE3d T_icp = Sophus::SE3d();
    
    // 开始迭代优化循环
    for (int j = 0; j < max_num_iterations_; ++j) {
        // 第一步：寻找对应点关系
        // 从体素地图中获取平面点对应关系、非平面点对应关系和法向量
        const auto &[src_planar, tgt_planar, normals, src_non_planar, tgt_non_planar, planar_count, non_planar_count] =
            voxel_map.GetCorrespondences(source, max_correspondence_distance);
        
        // 第二步：计算混合权重因子alpha
        // alpha表示平面约束在总约束中的占比，用于平衡结构化和非结构化约束
        double alpha = static_cast<double>(planar_count) / static_cast<double>(planar_count + non_planar_count);
        
        // 第三步：构建线性系统方程组
        // 建立雅可比矩阵JTJ和残差向量JTr，用于求解变换增量
        const auto &[JTJ, JTr] = BuildLinearSystem(src_planar, tgt_planar, normals, src_non_planar, tgt_non_planar, kernel, alpha);
        
        // 第四步：求解线性系统
        // 使用LDLT分解求解变换增量dx（6维向量：3维平移 + 3维旋转）
        const Eigen::Vector6d dx = JTJ.ldlt().solve(-JTr);
        
        // 第五步：更新变换矩阵
        // 将增量dx转换为SE3群上的变换矩阵
        const Sophus::SE3d estimation = Sophus::SE3d::exp(dx);
        
        // 第六步：应用变换增量到源点云
        TransformPoints(estimation, source);
        
        // 累积变换矩阵（右乘更新）
        T_icp = estimation * T_icp;
        
        // 第七步：收敛性检查
        // 如果变换增量足够小或达到最大迭代次数，则停止迭代
        if (dx.norm() < convergence_criterion_ || j == max_num_iterations_ - 1) {
            // 显示配准状态信息（平面点数量、非平面点数量、alpha值）
            VisualizeStatus(planar_count, non_planar_count, alpha);
            
            // 保存最终的对应点集用于返回
            final_planar_points = src_planar;
            final_non_planar_points = src_non_planar;
            break;  // 跳出迭代循环
        }
    }
    
    // 返回最终结果：总变换矩阵 = ICP变换 * 初始猜测
    return std::make_tuple(T_icp * initial_guess, final_planar_points, final_non_planar_points);
}

}  // namespace genz_icp
