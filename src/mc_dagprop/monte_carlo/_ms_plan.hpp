#pragma once

#include "_ms_histogram.hpp"
#include <optional>

namespace millisecond {

using Incoming = std::vector<std::vector<std::pair<std::size_t, std::size_t>>>;

// Immutable, presolved execution plan. Each run owns all mutable state.
class AnalyticPlan {
    Time step;
    Times lower, upper;
    std::vector<std::size_t> order, edges, consumers;
    Incoming incoming;
    std::vector<Histogram> laws;
    Policy underflow, overflow;
    bool compact;

    static Policy policy(int code) {
        if (code < int(Policy::truncate) || code > int(Policy::redistribute))
            throw std::invalid_argument("invalid clipping rule");
        return Policy(code);
    }

public:
    AnalyticPlan(Time grid, Times releases, Times latest, std::vector<std::size_t> topology,
                 Incoming predecessors, std::vector<std::size_t> activities,
                 std::vector<Histogram> increments, int low_rule, int high_rule, bool trim)
        : step(grid), lower(std::move(releases)), upper(std::move(latest)), order(std::move(topology)),
          edges(std::move(activities)), consumers(lower.size()), incoming(std::move(predecessors)),
          laws(std::move(increments)), underflow(policy(low_rule)), overflow(policy(high_rule)), compact(trim) {
        auto n = lower.size();
        if (step <= 0 || upper.size() != n || order.size() != n || incoming.size() != n)
            throw std::invalid_argument("inconsistent plan dimensions");
        std::vector<bool> seen(n);
        for (auto node : order) {
            if (seen.at(node) || lower[node] > upper[node] || lower[node] % step || upper[node] % step)
                throw std::invalid_argument("invalid node or time window");
            for (auto [source, edge] : incoming[node]) {
                if (!seen.at(source) || edges.at(edge) >= laws.size())
                    throw std::invalid_argument("invalid predecessor or increment");
                ++consumers[source];
            }
            seen[node] = true;
        }
    }

    template<class Visitor>
    void visit(const std::vector<std::size_t> &selected, Visitor visitor) const {
        std::vector<bool> wanted(lower.size());
        for (auto index : selected) wanted.at(index) = true;
        Arithmetic arithmetic(step, compact, underflow, overflow);
        auto remaining = consumers;
        std::vector<std::optional<Histogram>> live(lower.size());
        for (auto node : order) {
            std::optional<Histogram> merged;
            for (auto [source, edge] : incoming[node]) {
                auto branch = arithmetic.product(*live[source], laws[edges[edge]], false);
                if (!--remaining[source]) live[source].reset();
                if (merged) merged = arithmetic.product(*merged, branch, true);
                else merged = std::move(branch);
            }
            if (!merged) merged = Histogram::point(lower[node], unit);
            auto result = arithmetic.clip(std::move(*merged), lower[node], upper[node]);
            if (wanted[node]) visitor(node, result);
            if (remaining[node]) live[node] = std::move(result.pmf);
        }
    }
};

}  // namespace millisecond
