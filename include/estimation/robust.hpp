#pragma once

#include <ceres/ceres.h>

#include <algorithm>
#include <cstddef>
#include <vector>

namespace delay_estimator
{

inline double median(std::vector<double> values)
{
    const auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
    std::nth_element(values.begin(), middle, values.end());
    return *middle;
}

inline double huber(double delta, double squared_norm)
{
    double rho[3];
    ceres::HuberLoss(delta).Evaluate(squared_norm, rho);
    return 0.5 * rho[0];
}

}
