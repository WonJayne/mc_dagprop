#pragma once

#include "_ms_products.hpp"
#include <memory>

namespace millisecond {

enum class Policy { truncate = 1, remove = 2, redistribute = 3 };

// Unsigned differences handle grids spanning negative and positive times.
// Callers only request ticks between checked endpoints.
inline Count distance_ms(Time first, Time last) {
    return Count(last) - Count(first);
}

inline Time advance_tick(Time first, std::size_t steps, Time step) {
    return Time(Count(first) + steps * Count(step));
}

struct Histogram {
    Time first, last;
    Times sparse;
    std::size_t offset;
    std::shared_ptr<const Counts> weights;
    Count mass;
    bool packed = false;
    // Shifts and clipping of implicit zeros preserve the original input block.
    std::optional<std::size_t> input_edge = std::nullopt;

    bool dense() const { return sparse.empty(); }

    static Histogram block(Time first, Time last, std::size_t offset, Counts counts, Count mass) {
        if (!mass) {
            counts = {};
            offset = 0;
        } else if (!counts.front() || !counts.back()) {
            auto begin = std::find_if(counts.begin(), counts.end(), [](Count n) { return n != 0; });
            auto end = std::find_if(counts.rbegin(), counts.rend(), [](Count n) { return n != 0; }).base();
            offset += begin - counts.begin();
            counts = Counts(begin, end);
        }
        return {first, last, {}, offset, std::make_shared<const Counts>(std::move(counts)), mass};
    }

    static Histogram atoms(Times times, Counts counts, Count mass, bool packed) {
        return {times.front(), times.back(), std::move(times), 0,
                std::make_shared<const Counts>(std::move(counts)), mass, packed};
    }

    static Histogram point(Time t, Count mass) {
        return block(t, t, 0, {mass}, mass);
    }

    Histogram shifted(Time delta) const {
        Histogram result = *this;
        result.first = checked_sum(first, delta);
        result.last = checked_sum(last, delta);
        for (Time &t : result.sparse) t += delta;
        return result;
    }
};

struct EventResult {
    Histogram pmf;
    Count below = 0, above = 0;
};

// REDISTRIBUTE has an arbitrary surviving denominator. The high word is
// strictly smaller than the divisor because the quotient fits in a Count.
inline std::pair<Count, Count> divide_by(Wide value, Count divisor) {
#if defined(_MSC_VER) && defined(_M_X64)
    Count rem;
    Count quotient = _udiv128(value.hi, value.lo, divisor, &rem);
    return {quotient, rem};
#elif defined(__SIZEOF_INT128__)
    auto full = (static_cast<unsigned __int128>(value.hi) << 64) | value.lo;
    return {Count(full / divisor), Count(full % divisor)};
#else
    Count quotient = 0, rem = value.hi;
    for (int bit = 63; bit >= 0; --bit) {
        bool carry = rem >> 63;
        rem = (rem << 1) | ((value.lo >> bit) & 1);
        if (carry || rem >= divisor) {
            rem -= divisor;
            quotient |= Count{1} << bit;
        }
    }
    return {quotient, rem};
#endif
}

inline void redistribute(Counts &counts, Count retained, Count target) {
    if (!retained || retained == target) return;
    std::vector<Wide> remainders;
    remainders.reserve(counts.size());
    Count missing = target;
    for (std::size_t i = 0; i < counts.size(); ++i) {
        Wide product;
        product.add_product(counts[i], target);
        auto [count, remainder] = divide_by(product, retained);
        counts[i] = count;
        missing -= count;
        remainders.push_back({remainder, i});
    }
    award(remainders, missing, counts.data());
}

class Arithmetic {
    Time step;
    bool compact;
    Policy lower_rule, upper_rule;
    Workspace work;

    Histogram from_atoms(Times times, Counts counts, Count mass, bool fill_gaps) const {
        const Time first = times.front(), last = times.back();
        const auto width = distance_ms(first, last);
        auto intervals = width / step;
        if (intervals == times.size() - 1)
            return Histogram::block(first, last, 0, std::move(counts), mass);
        if (fill_gaps && intervals < 2 * times.size() && width <= Count(std::numeric_limits<Time>::max())) {
            Counts filled(intervals + 1);
            for (std::size_t i = 0; i < times.size(); ++i)
                filled[distance_ms(first, times[i]) / step] = counts[i];
            return Histogram::block(first, last, 0, std::move(filled), mass);
        }
        return Histogram::atoms(std::move(times), std::move(counts), mass, fill_gaps);
    }

    // Dense inputs only need explicit times on the sparse merge path.
    struct Operand {
        Times times;
        Counts padded;
        const Counts &weights;

        Operand(const Histogram &h, Time step, bool compact)
            : weights(h.dense() && !compact ? padded : *h.weights) {
            if (!h.dense()) {
                times = h.sparse;
                return;
            }
            if (!compact) {
                padded.resize(distance_ms(h.first, h.last) / step + 1);
                std::copy(h.weights->begin(), h.weights->end(), padded.begin() + h.offset);
            }
            times.reserve(weights.size());
            for (std::size_t i = 0; i < weights.size(); ++i)
                times.push_back(advance_tick(h.first, (compact ? h.offset : 0) + i, step));
        }
    };

    Histogram sparse_product(const Histogram &a, const Histogram &b, bool maximum, Wide mass) {
        Count target = rounded_mass(mass);
        if (compact && !target)
            return Histogram::point(maximum ? std::max(a.first, b.first) : checked_sum(a.first, b.first), 0);
        Operand x(a, step, compact), y(b, step, compact);
        auto [times, counts] = sparse_counts(x.times.data(), x.weights.data(), x.times.size(),
                                            y.times.data(), y.weights.data(), y.times.size(),
                                            mass, maximum, compact, work);
        return from_atoms(std::move(times), std::move(counts), target, compact);
    }

    Histogram dense_product(const Histogram &a, const Histogram &b, bool maximum, Wide mass) {
        Time first = maximum ? std::min(a.first, b.first) : checked_sum(a.first, b.first);
        Time last = maximum ? std::max(a.last, b.last) : checked_sum(a.last, b.last);
        Count target = rounded_mass(mass);
        if (!target) return Histogram::block(first, last, 0, {}, 0);
        Occupied x(*a.weights, a.offset + (maximum ? distance_ms(first, a.first) / step : 0));
        Occupied y(*b.weights, b.offset + (maximum ? distance_ms(first, b.first) / step : 0));
        if (!maximum && x.size() > y.size()) std::swap(x, y);
        auto offset = maximum ? std::max(x.first, y.first) : x.first + y.first;
        return Histogram::block(first, last, offset, occupied_product(x, y, mass, maximum, work), target);
    }

    Histogram shifted_sum(const Histogram &parent, const Histogram &law, Wide mass) {
        Time first = checked_sum(parent.first, law.first);
        Time last = checked_sum(parent.last, law.last);
        Count target = rounded_mass(mass);
        if (!target) return Histogram::block(first, last, 0, {}, 0);
        std::vector<Shift> shifts;
        shifts.reserve(law.sparse.size());
        for (std::size_t i = 0; i < law.sparse.size(); ++i)
            if (auto n = (*law.weights)[i])
                shifts.push_back({distance_ms(law.first, law.sparse[i]) / step, n});
        auto start = shifts.front().offset;
        for (auto &shift : shifts) shift.offset -= start;
        work.bins.assign(shifts.back().offset + parent.weights->size(), Wide{});
        accumulate_shifts(work.bins, shifts, *parent.weights);
        return Histogram::block(first, last, parent.offset + start, work.round(mass), target);
    }

public:
    Arithmetic(Time grid, bool trim, Policy lower, Policy upper)
        : step(grid), compact(trim), lower_rule(lower), upper_rule(upper) {}

    Histogram product(const Histogram &a, const Histogram &b, bool maximum) {
        Wide mass;
        mass.add_product(a.mass, b.mass);
        if (!maximum) {
            if (a.first == a.last && a.mass == unit) return b.shifted(a.first);
            if (b.first == b.last && b.mass == unit) return a.shifted(b.first);
            checked_sum(a.first, b.first);
            checked_sum(a.last, b.last);
            if (compact && a.dense() != b.dense()) {
                const auto &parent = a.dense() ? a : b;
                const auto &law = a.dense() ? b : a;
                auto width = distance_ms(law.first, law.last);
                if (width <= distance_ms(parent.first, parent.last) && width <= Count(std::numeric_limits<Time>::max()))
                    return shifted_sum(parent, law, mass);
            }
        }
        if (a.dense() && b.dense()) {
            Time end = std::min(a.last, b.last), start = std::max(a.first, b.first);
            if (!maximum || end >= start || distance_ms(end, start) <= Count(step))
                return dense_product(a, b, maximum, mass);
        }
        return sparse_product(a, b, maximum, mass);
    }

    EventResult clip(Histogram h, Time lower, Time upper) const {
        if (h.mass && lower <= h.first && h.last <= upper) return {std::move(h)};
        const auto &weights = *h.weights;
        auto pos = [&](Time t, bool after) -> std::size_t {
            if (!h.dense()) {
                auto it = after ? std::upper_bound(h.sparse.begin(), h.sparse.end(), t)
                                : std::lower_bound(h.sparse.begin(), h.sparse.end(), t);
                return it - h.sparse.begin();
            }
            if (t < h.first) return 0;
            if (t > h.last) return weights.size();
            auto index = distance_ms(h.first, t) / step + after;
            return index <= h.offset ? 0 : std::min<std::size_t>(index - h.offset, weights.size());
        };
        auto begin = pos(lower, false), end = pos(upper, true);
        Count low = std::accumulate(weights.begin(), weights.begin() + begin, Count{0});
        Count high = std::accumulate(weights.begin() + end, weights.end(), Count{0});
        Count below = lower_rule == Policy::remove ? low : 0;
        Count above = upper_rule == Policy::remove ? high : 0;
        Count add_low = lower_rule == Policy::truncate ? low : 0;
        Count add_high = upper_rule == Policy::truncate ? high : 0;
        Count target = h.mass - below - above;
        Count inside = h.mass - low - high;
        Count retained = inside + add_low + add_high;

        if (h.dense() && lower <= h.last && upper >= h.first && retained) {
            Time left = std::max(lower, h.first), right = std::min(upper, h.last);
            auto skip = distance_ms(h.first, left) / step;
            if (!low && !high) {
                h.first = left;
                h.last = right;
                h.offset -= skip;
                return {std::move(h)};
            }
            Counts kept;
            std::size_t offset;
            if (begin == end) {
                offset = add_low ? 0 : distance_ms(left, right) / step;
                kept.push_back(retained);
            } else {
                offset = h.offset + begin - skip;
                kept.assign(weights.begin() + begin, weights.begin() + end);
                kept.front() += add_low;
                kept.back() += add_high;
            }
            redistribute(kept, retained, target);
            return {Histogram::block(left, right, offset, std::move(kept), target), below, above};
        }

        // Match the structural anchors even when every count was removed.
        Times times;
        Counts counts;
        auto append = [&](Time t, Count n) {
            if (!times.empty() && times.back() == t) counts.back() += n;
            else {
                times.push_back(t);
                counts.push_back(n);
            }
        };
        if (!retained) {
            if (low) append(lower, low - below);
            if (high) append(upper, high - above);
            if (times.empty()) append(lower, 0);
        } else {
            if (add_low) append(lower, add_low);
            for (auto i = begin; i < end; ++i) append(h.sparse[i], weights[i]);
            if (add_high) append(upper, add_high);
            if (inside && lower_rule != Policy::redistribute && upper_rule != Policy::redistribute)
                return {Histogram::atoms(std::move(times), std::move(counts), target, h.packed), below, above};
            redistribute(counts, retained, target);
        }
        return {from_atoms(std::move(times), std::move(counts), target, false), below, above};
    }
};
}  // namespace millisecond
