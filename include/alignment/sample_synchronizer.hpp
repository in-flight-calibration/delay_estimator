#pragma once

#include <alignment/data_shifter.hpp>
#include <ifc_tools/msg/features.hpp>
#include <ifc_tools/msg/horizon.hpp>
#include <ifc_tools/msg/autopilot_attitude.hpp>
#include <ifc_tools/msg/autopilot_local_position.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace delay_estimator
{

struct FlowSample
{
    ifc_tools::Features features;
    std::array<ifc_tools::AutopilotAttitude, 2> attitude;
    std::array<ifc_tools::AutopilotLocalPosition, 2> local_position;
};

struct HorizonSample
{
    ifc_tools::Horizon horizon;
    ifc_tools::AutopilotAttitude attitude;
};

class SampleSynchronizer
{
public:
    SampleSynchronizer() = default;

    void set(
        std::vector<ifc_tools::Features> features,
        std::vector<ifc_tools::Horizon> horizon,
        std::vector<ifc_tools::AutopilotAttitude> attitude,
        std::vector<ifc_tools::AutopilotLocalPosition> position)
    {
        _flow_overlap = overlap(features, _features, [](const ifc_tools::Features& pair) { return pair.timestamp[1]; });
        _horizon_overlap = overlap(horizon, _horizon, [](const ifc_tools::Horizon& sample) { return sample.timestamp; });
        _flow_window = features.empty() ? 0 : features.back().timestamp[1] - features.front().timestamp[0];
        _horizon_window = horizon.empty() ? 0 : horizon.back().timestamp - horizon.front().timestamp;
        
        _features = std::move(features);
        _horizon = std::move(horizon);
        
        _attitude_shifter = DataShifter<ifc_tools::AutopilotAttitude>(std::move(attitude), _attitude_utils);
        _position_shifter = DataShifter<ifc_tools::AutopilotLocalPosition>(std::move(position), _position_utils);
    }

    std::vector<FlowSample> get_flow(int64_t delay_ns) const
    {
        std::vector<int64_t> timestamps;
        timestamps.reserve(2 * _features.size());

        for (const ifc_tools::Features& features : _features)
        {
            timestamps.insert(timestamps.end(), features.timestamp.begin(), features.timestamp.end());
        }

        timestamps.erase(std::unique(timestamps.begin(), timestamps.end()), timestamps.end());

        const std::vector<std::optional<ifc_tools::AutopilotAttitude>> attitude = _attitude_shifter.get(timestamps, delay_ns);
        const std::vector<std::optional<ifc_tools::AutopilotLocalPosition>> position = _position_shifter.get(timestamps, delay_ns);
        std::vector<FlowSample> samples;
        samples.reserve(_features.size());

        for (const ifc_tools::Features& features : _features)
        {
            const auto first = std::lower_bound(timestamps.begin(), timestamps.end(), features.timestamp[0]);
            const auto i = static_cast<std::size_t>(std::distance(timestamps.begin(), first));
            const auto j = static_cast<std::size_t>(std::distance(timestamps.begin(), std::lower_bound(first, timestamps.end(), features.timestamp[1])));

            if (!attitude[i] || !attitude[j] || !position[i] || !position[j]
                || !position[i]->position.allFinite() || !position[j]->position.allFinite())
            {
                continue;
            }

            samples.push_back({features, {*attitude[i], *attitude[j]}, {*position[i], *position[j]}});
        }

        return samples;
    }

    double get_flow_overlap() const
    {
        return _flow_overlap;
    }

    int64_t get_flow_window() const
    {
        return _flow_window;
    }

    std::vector<HorizonSample> get_horizon(int64_t delay_ns) const
    {
        std::vector<int64_t> timestamps;
        timestamps.reserve(_horizon.size());

        for (const ifc_tools::Horizon& horizon : _horizon)
        {
            timestamps.push_back(horizon.timestamp);
        }

        const std::vector<std::optional<ifc_tools::AutopilotAttitude>> attitude = _attitude_shifter.get(timestamps, delay_ns);
        std::vector<HorizonSample> samples;
        samples.reserve(_horizon.size());

        for (std::size_t k = 0; k < _horizon.size(); ++k)
        {
            if (attitude[k])
            {
                samples.push_back({_horizon[k], *attitude[k]});
            }
        }

        return samples;
    }

    double get_horizon_overlap() const
    {
        return _horizon_overlap;
    }

    int64_t get_horizon_window() const
    {
        return _horizon_window;
    }

private:
    std::vector<ifc_tools::Features> _features;
    std::vector<ifc_tools::Horizon> _horizon;

    std::shared_ptr<const ifc_tools::AutopilotAttitudeUtils> _attitude_utils = std::make_shared<ifc_tools::AutopilotAttitudeUtils>();
    std::shared_ptr<const ifc_tools::AutopilotLocalPositionUtils> _position_utils = std::make_shared<ifc_tools::AutopilotLocalPositionUtils>();
    
    DataShifter<ifc_tools::AutopilotAttitude> _attitude_shifter {{}, _attitude_utils};
    DataShifter<ifc_tools::AutopilotLocalPosition> _position_shifter {{}, _position_utils};
    
    double _flow_overlap = 0.0;
    double _horizon_overlap = 0.0;
    int64_t _flow_window = 0;
    int64_t _horizon_window = 0;

    template <typename T, typename Key>
    static double overlap(const std::vector<T>& current, const std::vector<T>& previous, Key key)
    {
        if (current.empty())
        {
            return 0.0;
        }

        const auto shared = std::ranges::count_if(current, [&](const T& sample) { return std::ranges::binary_search(previous, key(sample), {}, key); });
        return static_cast<double>(shared) / static_cast<double>(current.size());
    }
};

}
