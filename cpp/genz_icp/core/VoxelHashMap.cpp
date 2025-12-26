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
#include "VoxelHashMap.hpp"

#include <tbb/blocked_range.h>
#include <tbb/parallel_reduce.h>

#include <Eigen/Core>
#include <algorithm>
#include <limits>
#include <tuple>
#include <utility>
#include <vector>

namespace {
static const std::array<Eigen::Vector3i, 27> voxel_shifts{
    Eigen::Vector3i(0, 0, 0),   Eigen::Vector3i(1, 0, 0),   Eigen::Vector3i(-1, 0, 0),
    Eigen::Vector3i(0, 1, 0),   Eigen::Vector3i(0, -1, 0),  Eigen::Vector3i(0, 0, 1),
    Eigen::Vector3i(0, 0, -1),  Eigen::Vector3i(1, 1, 0),   Eigen::Vector3i(1, -1, 0),
    Eigen::Vector3i(-1, 1, 0),  Eigen::Vector3i(-1, -1, 0), Eigen::Vector3i(1, 0, 1),
    Eigen::Vector3i(1, 0, -1),  Eigen::Vector3i(-1, 0, 1),  Eigen::Vector3i(-1, 0, -1),
    Eigen::Vector3i(0, 1, 1),   Eigen::Vector3i(0, 1, -1),  Eigen::Vector3i(0, -1, 1),
    Eigen::Vector3i(0, -1, -1), Eigen::Vector3i(1, 1, 1),   Eigen::Vector3i(1, 1, -1),
    Eigen::Vector3i(1, -1, 1),  Eigen::Vector3i(1, -1, -1), Eigen::Vector3i(-1, 1, 1),
    Eigen::Vector3i(-1, 1, -1), Eigen::Vector3i(-1, -1, 1), Eigen::Vector3i(-1, -1, -1)
};
}  // namespace

namespace genz_icp {

/**
 * [功能描述]：在体素哈希地图中寻找查询点的最近邻居，同时计算局部几何特征
 * @param query：查询点的3D坐标
 * @return 返回4元组：(最近邻居点, 邻居点数量, 协方差矩阵, 最近距离)
 */
std::tuple<Eigen::Vector3d, size_t, Eigen::Matrix3d, double> VoxelHashMap::GetClosestNeighbor(
    const Eigen::Vector3d &query) const {
    
    // 初始化最近邻居搜索的相关变量
    Eigen::Vector3d closest_neighbor = Eigen::Vector3d::Zero();  // 最近邻居点坐标
    double closest_squared_distance = std::numeric_limits<double>::max();  // 最近距离的平方（初始为最大值）
    
    // 初始化用于计算局部几何特征的累积变量
    Eigen::Vector3d total_sum_points = Eigen::Vector3d::Zero();  // 所有邻居点的坐标和
    Eigen::Matrix3d total_sum_outer = Eigen::Matrix3d::Zero();   // 所有邻居点的外积和（用于协方差计算）
    size_t total_n = 0;  // 总的邻居点数量

    // 计算查询点所在的体素坐标
    // 通过将世界坐标除以体素尺寸并取整得到体素索引
    auto kx = static_cast<int>(query.x() / voxel_size_);
    auto ky = static_cast<int>(query.y() / voxel_size_);
    auto kz = static_cast<int>(query.z() / voxel_size_);

    // 遍历查询点周围的所有体素（包括自身和邻近体素）
    // voxel_shifts包含了预定义的体素偏移量，用于搜索邻域
    for (const auto &voxel_shift : voxel_shifts) {
        // 计算当前搜索体素的坐标
        Voxel voxel(kx + voxel_shift.x(), ky + voxel_shift.y(), kz + voxel_shift.z());
        
        // 在哈希地图中查找当前体素
        auto search = map_.find(voxel);
        if (search != map_.end()) {
            // 找到体素，获取体素块的引用
            const auto &voxel_block = search->second;
            
            // 累积体素块的几何统计信息
            total_sum_points += voxel_block.sum_points;  // 累加点坐标和
            total_sum_outer += voxel_block.sum_outer;    // 累加外积和
            total_n += voxel_block.points.size();        // 累加点数量
            
            // 遍历当前体素块中的每个点
            for (const auto &neighbor : voxel_block.points) {
                // 计算邻居点与查询点之间的平方距离
                double squared_distance = (neighbor - query).squaredNorm();
                
                // 更新最近邻居信息
                if (squared_distance < closest_squared_distance) {
                    closest_squared_distance = squared_distance;
                    closest_neighbor = neighbor;
                }
            }
        }
    }

    // 计算局部几何特征：质心和协方差矩阵
    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();    // 局部点云的质心
    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero(); // 局部点云的协方差矩阵
    
    if (total_n >= 1) {
        // 计算质心：所有点的平均坐标
        centroid = total_sum_points / static_cast<double>(total_n);
        
        // 计算协方差矩阵：E[XX^T] - E[X]E[X]^T
        // 这里使用了协方差的计算公式：Cov = E[XX^T] - μμ^T
        covariance = (total_sum_outer / static_cast<double>(total_n)) - (centroid * centroid.transpose());
    }
    
    // 计算最终的最近距离（开平方）
    // 如果找到了邻居点，计算真实距离；否则返回最大值
    double closest_distance = (total_n > 0) ? std::sqrt(closest_squared_distance) : std::numeric_limits<double>::max();

    // 返回搜索结果：最近邻居点、邻居数量、协方差矩阵、最近距离
    return std::make_tuple(closest_neighbor, total_n, covariance, closest_distance);
}

std::pair<bool, Eigen::Vector3d> VoxelHashMap::DeterminePlanarity(
    const Eigen::Matrix3d &covariance) const {
    Eigen::Vector3d normal = Eigen::Vector3d::Zero();
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(covariance, Eigen::ComputeEigenvectors);
    normal = solver.eigenvectors().col(0).normalized();

    const auto &eigenvalues = solver.eigenvalues();
    double lambda3 = eigenvalues[0];
    double lambda2 = eigenvalues[1];
    double lambda1 = eigenvalues[2];
    bool is_planar = (lambda3 / (lambda1 + lambda2 + lambda3)) < planarity_threshold_;

    return {is_planar, normal};
}

/**
 * [功能描述]：获取输入点云与体素地图之间的对应关系，区分平面点和非平面点
 * @param points：输入的3D点云数据，需要寻找对应关系的点集合
 * @param max_correspondance_distance：最大对应距离阈值，超过此距离的点对将被排除
 * @return 返回7元组：(源平面点集, 目标平面点集, 法向量集, 源非平面点集, 目标非平面点集, 平面点数量, 非平面点数量)
 */
VoxelHashMap::Vector3dVectorTuple7 VoxelHashMap::GetCorrespondences(
    const Vector3dVector &points, double max_correspondance_distance) const {

    // 结果存储结构体：用于并行计算中的数据聚合
    struct ResultTuple {
        Vector3dVector source;              // 源点云中的平面点
        Vector3dVector target;              // 目标点云中的平面点
        Vector3dVector normals;             // 平面点对应的法向量
        Vector3dVector non_planar_source;   // 源点云中的非平面点
        Vector3dVector non_planar_target;   // 目标点云中的非平面点
        size_t planar_count = 0;            // 平面点对应关系的数量
        size_t non_planar_count = 0;        // 非平面点对应关系的数量

        // 默认构造函数
        ResultTuple() = default;
        
        // 带容量预分配的构造函数：提高内存分配效率
        ResultTuple(size_t n) {
            source.reserve(n);
            target.reserve(n);
            normals.reserve(n);
            non_planar_source.reserve(n);
            non_planar_target.reserve(n);
        }

        // 重载加法运算符：用于并行归约操作中合并结果
        ResultTuple operator+(ResultTuple other) const {
            ResultTuple result(*this);
            // 合并源平面点集
            result.source.insert(result.source.end(),
                std::make_move_iterator(other.source.begin()), std::make_move_iterator(other.source.end()));
            // 合并目标平面点集
            result.target.insert(result.target.end(),
                std::make_move_iterator(other.target.begin()), std::make_move_iterator(other.target.end()));
            // 合并法向量集
            result.normals.insert(result.normals.end(),
                std::make_move_iterator(other.normals.begin()), std::make_move_iterator(other.normals.end()));
            // 合并源非平面点集
            result.non_planar_source.insert(result.non_planar_source.end(),
                std::make_move_iterator(other.non_planar_source.begin()), std::make_move_iterator(other.non_planar_source.end()));
            // 合并目标非平面点集
            result.non_planar_target.insert(result.non_planar_target.end(),
                std::make_move_iterator(other.non_planar_target.begin()), std::make_move_iterator(other.non_planar_target.end()));
            // 累加计数
            result.planar_count += other.planar_count;
            result.non_planar_count += other.non_planar_count;
            return result;
        }
    };

    // 并行计算的核心函数：处理每个数据块中的点
    auto compute = [&](const tbb::blocked_range<size_t> &r, ResultTuple result) -> ResultTuple {
        // 遍历当前数据块中的每个点
        for (size_t i = r.begin(); i != r.end(); ++i) {
            const Eigen::Vector3d &point = points[i];
            
            // 在体素地图中寻找当前点的最近邻居
            // 返回：最近邻居点、邻居数量、协方差矩阵、最近距离
            const auto &[closest_neighbor, n_neighbors, covariance, closest_distance] = GetClosestNeighbor(point);
            
            // 距离筛选：如果距离超过阈值，跳过当前点
            if (closest_distance > max_correspondance_distance) continue;

            // 设置进行法向量估计所需的最小邻居数量
            const size_t min_neighbors_for_normal_estimation = 5;
            
            // 如果邻居数量足够进行法向量估计
            if (n_neighbors >= min_neighbors_for_normal_estimation) {
                // 基于协方差矩阵判断点的平面性
                const auto &[is_planar, normal] = DeterminePlanarity(covariance);
                
                if (is_planar) {
                    // 处理平面点：添加到平面点对应关系中
                    result.source.emplace_back(point);              // 源平面点
                    result.target.emplace_back(closest_neighbor);    // 目标平面点
                    result.normals.emplace_back(normal);             // 平面法向量
                    result.planar_count++;                           // 平面点计数增加
                } else if (closest_distance < max_correspondance_distance) {
                    // 处理非平面点：添加到非平面点对应关系中
                    result.non_planar_source.emplace_back(point);           // 源非平面点
                    result.non_planar_target.emplace_back(closest_neighbor); // 目标非平面点
                    result.non_planar_count++;                               // 非平面点计数增加
                }
            } else if (closest_distance < max_correspondance_distance) {
                // 邻居数量不足以估计法向量，直接作为非平面点处理
                result.non_planar_source.emplace_back(point);           // 源非平面点
                result.non_planar_target.emplace_back(closest_neighbor); // 目标非平面点
                result.non_planar_count++;                               // 非平面点计数增加
            }
        }
        return result;
    };

    // 使用TBB并行归约处理所有点
    // 将点云数据分块并行处理，最后合并所有结果
    const auto &[source, target, normals, non_planar_source, non_planar_target, planar_count, non_planar_count] = tbb::parallel_reduce(
        tbb::blocked_range<size_t>(0, points.size()),  // 处理范围：所有输入点
        ResultTuple(points.size()),                     // 初始结果（预分配容量）
        compute,                                        // 计算函数
        [&](const ResultTuple &a, const ResultTuple &b) { return a + b; });  // 归约函数：合并结果

    // 返回所有对应关系数据
    return std::make_tuple(source, target, normals, non_planar_source, non_planar_target, planar_count, non_planar_count);
}

std::vector<Eigen::Vector3d> VoxelHashMap::Pointcloud() const {
    std::vector<Eigen::Vector3d> points;
    points.reserve(max_points_per_voxel_ * map_.size());
    for (const auto &[voxel, voxel_block] : map_) {
        (void)voxel;
        for (const auto &point : voxel_block.points) {
            points.emplace_back(point);
        }
    }
    return points;
}

void VoxelHashMap::Update(const Vector3dVector &points, const Eigen::Vector3d &origin) {
    AddPoints(points);
    RemovePointsFarFromLocation(origin);
}

void VoxelHashMap::Update(const Vector3dVector &points, const Sophus::SE3d &pose) {
    Vector3dVector points_transformed(points.size());
    std::transform(points.cbegin(), points.cend(), points_transformed.begin(),
                   [&](const auto &point) { return pose * point; });
    const Eigen::Vector3d &origin = pose.translation();
    Update(points_transformed, origin);
}

void VoxelHashMap::AddPoints(const std::vector<Eigen::Vector3d> &points) {
    for (const auto &point : points) {
        auto voxel = Voxel((point / voxel_size_).template cast<int>());
        if (map_.count(voxel)) {
            map_.at(voxel).AddPoint(point);
        } else {
            map_.emplace(voxel, VoxelBlock(point, max_points_per_voxel_));
        }
    }
}

void VoxelHashMap::RemovePointsFarFromLocation(const Eigen::Vector3d &origin) {
    const auto max_distance2 = map_cleanup_radius_ * map_cleanup_radius_;
    for (auto it = map_.begin(); it != map_.end(); ) {
        const auto &voxel_block = it->second;
        if (voxel_block.points.empty() || (voxel_block.points.front() - origin).squaredNorm() > max_distance2) {
            it = map_.erase(it);
        } else {
            ++it;
        }
    }
}
}  // namespace genz_icp
