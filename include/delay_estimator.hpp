#pragma once

#include <alignment/sample_synchronizer.hpp>
#include <debug.hpp>
#include <estimation/estimate.hpp>
#include <estimation/grid_search.hpp>
#include <ifc_tools/common/performance_monitor.hpp>
#include <ifc_tools/msg/features.hpp>
#include <ifc_tools/msg/horizon.hpp>
#include <ifc_tools/msg/autopilot_attitude.hpp>
#include <ifc_tools/msg/autopilot_local_position.hpp>
#include <ifc_tools/receiver/buffered_receiver.hpp>
#include <method/flow_method.hpp>
#include <method/horizon_method.hpp>

#include <ifc_msgs/msg/delay.hpp>
#include <ifc_msgs/msg/status.hpp>
#include <rclcpp/rclcpp.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <cstdint>
#include <format>
#include <memory>
#include <optional>
#include <stop_token>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace delay_estimator
{

class DelayEstimator : public rclcpp::Node
{
public:
    DelayEstimator()
        : Node("delay_estimator"),
          _flow_method(std::make_shared<FlowMethod>("delay_estimator_flow")),
          _horizon_method(std::make_shared<HorizonMethod>("delay_estimator_horizon_method")),
          _performance_monitor(std::make_shared<ifc_tools::PerformanceMonitor>("delay_estimator"))
    {
        SearchParameters<int64_t> search;
        search.min = -declare_parameter<int64_t>("delay_estimator.search.max_delay_ns", 500'000'000);
        search.max = 0;
        search.neighbours = static_cast<std::size_t>(declare_parameter<int>("delay_estimator.search.neighbours", 5));
        search.steps = declare_parameter<std::vector<int64_t>>("delay_estimator.search.steps_ns", {20'000'000, 5'000'000, 1'000'000});

        _search.setParameters(search);

        _features_size = static_cast<std::size_t>(declare_parameter<int>("delay_estimator.feature_buffer_size", 300));
        _horizon_size = static_cast<std::size_t>(declare_parameter<int>("delay_estimator.horizon_buffer_size", 300));

        _attitude = std::make_shared<ifc_tools::AutopilotAttitudeReceiver>(
            "delay_estimator_attitude",
            std::make_shared<ifc_tools::AutopilotAttitudeUtils>(),
            static_cast<std::size_t>(declare_parameter<int>("delay_estimator.attitude_buffer_size", 4000)),
            declare_parameter<std::string>("autopilot.attitude", "/mavlink_bridge/attitude"));

        _position = std::make_shared<ifc_tools::AutopilotLocalPositionReceiver>(
            "delay_estimator_local_position",
            std::make_shared<ifc_tools::AutopilotLocalPositionUtils>(),
            static_cast<std::size_t>(declare_parameter<int>("delay_estimator.local_position_buffer_size", 2000)),
            declare_parameter<std::string>("autopilot.local_position", "/mavlink_bridge/local_position"));

        _features = std::make_shared<ifc_tools::FeaturesReceiver>(
            "delay_estimator_features",
            std::make_shared<ifc_tools::FeaturesUtils>(),
            _features_size,
            declare_parameter<std::string>("feature_tracker.topic", "/feature_tracker/features"),
            rclcpp::ServicesQoS());

        _horizon = std::make_shared<ifc_tools::HorizonReceiver>(
            "delay_estimator_horizon",
            std::make_shared<ifc_tools::HorizonUtils>(),
            _horizon_size,
            declare_parameter<std::string>("horizon_detection.topic", "/horizon_detection/horizon"),
            rclcpp::ServicesQoS());

        _flow_publisher = create_publisher<ifc_msgs::msg::Delay>(
            declare_parameter<std::string>("delay_estimator.flow_topic", "/delay_estimator/flow"),
            rclcpp::ServicesQoS());
        _horizon_publisher = create_publisher<ifc_msgs::msg::Delay>(
            declare_parameter<std::string>("delay_estimator.horizon_topic", "/delay_estimator/horizon"),
            rclcpp::ServicesQoS());

        _debug = declare_parameter<bool>("delay_estimator.debug", false);

        if (declare_parameter<bool>("delay_estimator.debug_view", false))
        {
            _plot.emplace(cv::Size(640, 320));
            _plot->setAxis(
                static_cast<double>(search.min) * 1e-6,
                static_cast<double>(search.max) * 1e-6,
                0.0,
                std::max(_flow_method->max_cost(), _horizon_method->max_cost()));
            _plot_thread = std::jthread([this](std::stop_token stop)
            {
                while (!stop.stop_requested())
                {
                    _plot->show();
                    std::this_thread::sleep_for(std::chrono::milliseconds(30));
                }
            });
        }

        const std::string performance_topic = declare_parameter<std::string>("delay_estimator.performance_topic", "/delay_estimator/performance");

        if (!performance_topic.empty())
        {
            _performance_monitor->setTopic(performance_topic);
        }

        _timer = create_wall_timer(
            std::chrono::milliseconds(declare_parameter<int>("delay_estimator.update_ms", 1000)),
            [this]() { update(); });
    }

    std::vector<rclcpp::Node::SharedPtr> children() const
    {
        return {_attitude, _position, _features, _horizon, _flow_method, _horizon_method, _performance_monitor};
    }

private:
    std::size_t _features_size = 0;
    std::size_t _horizon_size = 0;
    bool _debug = false;
    
    std::shared_ptr<ifc_tools::AutopilotAttitudeReceiver> _attitude;
    std::shared_ptr<ifc_tools::AutopilotLocalPositionReceiver> _position;
    std::shared_ptr<ifc_tools::FeaturesReceiver> _features;
    std::shared_ptr<ifc_tools::HorizonReceiver> _horizon;

    rclcpp::TimerBase::SharedPtr _timer;
    GridSearch<int64_t, double> _search;
    SampleSynchronizer _synchronizer;
    std::shared_ptr<FlowMethod> _flow_method;
    std::shared_ptr<HorizonMethod> _horizon_method;

    rclcpp::Publisher<ifc_msgs::msg::Delay>::SharedPtr _flow_publisher;
    rclcpp::Publisher<ifc_msgs::msg::Delay>::SharedPtr _horizon_publisher;

    std::optional<SearchPlot> _plot;
    std::jthread _plot_thread;

    std::shared_ptr<ifc_tools::PerformanceMonitor> _performance_monitor;

    void update()
    {
        _performance_monitor->start();
        std::vector<ifc_tools::AutopilotAttitude> attitude = _attitude->snapshot();
        std::vector<ifc_tools::AutopilotLocalPosition> position = _position->snapshot();
        std::vector<ifc_tools::Features> features = _features->snapshot();
        std::vector<ifc_tools::Horizon> horizon = _horizon->snapshot();
        const bool flow_ready = features.size() >= _features_size && !attitude.empty() && !position.empty();
        const bool horizon_ready = horizon.size() >= _horizon_size && !attitude.empty();
        const std::string flow_waiting = std::format("waiting for data (pairs {}/{}, attitude {}, position {})", features.size(), _features_size, attitude.size(), position.size());
        const std::string horizon_waiting = std::format("waiting for data (horizons {}/{}, attitude {})", horizon.size(), _horizon_size, attitude.size());

        if (!flow_ready && !horizon_ready)
        {
            publish(*_flow_publisher, Estimate{});
            publish(*_horizon_publisher, Estimate{});
            _performance_monitor->stop();

            if (_debug)
            {
                RCLCPP_WARN(get_logger(), "no delay: flow %s; horizon %s", flow_waiting.c_str(), horizon_waiting.c_str());
            }

            return;
        }

        _synchronizer.set(std::move(features), std::move(horizon), std::move(attitude), std::move(position));
        SearchResult<int64_t, double> flow_result;
        SearchResult<int64_t, double> horizon_result;
        Estimate flow;
        Estimate horizon_estimate;
        if (flow_ready)
        {
            flow_result = _search.run(
                [&](int64_t delay_ns) -> Evaluation<double>
                {
                    const std::vector<FlowSample> samples = _synchronizer.get_flow(delay_ns);
                    return {samples.size(), _flow_method->fit(samples)};
                },
                [&](std::size_t samples) { return _flow_method->degrees_of_freedom(samples); });
            flow = estimate(flow_result);
            flow.overlap = _synchronizer.get_flow_overlap();
            flow.window = _synchronizer.get_flow_window();
        }

        if (horizon_ready)
        {
            horizon_result = _search.run(
                [&](int64_t delay_ns) -> Evaluation<double>
                {
                    const std::vector<HorizonSample> samples = _synchronizer.get_horizon(delay_ns);
                    return {samples.size(), _horizon_method->fit(samples)};
                },
                [&](std::size_t samples) { return _horizon_method->degrees_of_freedom(samples); });
            horizon_estimate = estimate(horizon_result);
            horizon_estimate.overlap = _synchronizer.get_horizon_overlap();
            horizon_estimate.window = _synchronizer.get_horizon_window();
        }

        _performance_monitor->stop();
        publish(*_flow_publisher, flow);
        publish(*_horizon_publisher, horizon_estimate);

        if (_debug)
        {
            const std::string details = std::format(
                "flow {}; horizon {}",
                flow_ready ? describe(flow_result, flow) : flow_waiting,
                horizon_ready ? describe(horizon_result, horizon_estimate) : horizon_waiting);

            if (flow.valid || horizon_estimate.valid)
            {
                RCLCPP_INFO(get_logger(), "delay: %s", details.c_str());
            }
            else
            {
                RCLCPP_WARN(get_logger(), "no delay: %s", details.c_str());
            }
        }

        if (_plot)
        {
            plot("flow", flow_result);
            plot("horizon", horizon_result);
            _plot->draw();
        }
    }

    static std::string describe(const SearchResult<int64_t, double>& result, const Estimate& estimate)
    {
        const std::size_t valid = static_cast<std::size_t>(std::count_if(
            result.evaluations.begin(),
            result.evaluations.end(),
            [](const auto& evaluation) { return std::isfinite(evaluation.second); }));
        const std::string search = std::format(
            "best {:.0f} ms, J {:.3g}, {}/{} delays fitted",
            static_cast<double>(result.value) * 1e-6,
            result.cost,
            valid,
            result.evaluations.size());

        if (!estimate.valid)
        {
            return std::format("invalid ({})", search);
        }

        return std::format("{:.1f} ± {:.1f} ms ({})", static_cast<double>(estimate.delay) * 1e-6, estimate.sd * 1e-6, search);
    }

    void plot(const std::string& name, const SearchResult<int64_t, double>& result)
    {
        std::vector<double> x;
        std::vector<double> y;

        for (const auto& [delay, fitness] : result.evaluations)
        {
            x.push_back(static_cast<double>(delay) * 1e-6);
            y.push_back(fitness);
        }

        _plot->add(name, x, y);
    }

    void publish(rclcpp::Publisher<ifc_msgs::msg::Delay>& publisher, const Estimate& estimate)
    {
        ifc_msgs::msg::Delay message;
        message.delay = std::numeric_limits<double>::quiet_NaN();;
        message.delay_sd = std::numeric_limits<double>::quiet_NaN();;
        message.overlap = std::numeric_limits<double>::quiet_NaN();
        message.window = std::numeric_limits<double>::quiet_NaN();
        message.header.stamp = now();
        message.status.value = estimate.valid ? ifc_msgs::msg::Status::VALID : ifc_msgs::msg::Status::INVALID;

        if (estimate.valid)
        {
            message.delay = static_cast<double>(estimate.delay);
            message.delay_sd = estimate.sd;
            message.overlap = estimate.overlap;
            message.window = static_cast<double>(estimate.window);
        }

        publisher.publish(message);
    }
};

}
