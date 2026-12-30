#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <meta>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>

template <class... Ts>
struct Overloaded : Ts...
{
    using Ts::operator()...;
};

struct ReverseBitRange
{
    uint64_t mask;

    struct Iterator
    {
        uint64_t m;
        constexpr uint32_t operator*() const noexcept { return 63u - static_cast<uint32_t>(std::countl_zero(m)); }
        constexpr Iterator &operator++() noexcept
        {
            m ^= (1ULL << (63u - static_cast<uint32_t>(std::countl_zero(m))));
            return *this;
        }
        constexpr bool operator!=(std::default_sentinel_t) const noexcept { return m != 0; }
    };

    constexpr Iterator begin() const noexcept { return {mask}; }
    static constexpr std::default_sentinel_t end() noexcept { return {}; }
};

struct BitRange
{
    uint64_t mask;

    struct Iterator
    {
        uint64_t m;
        constexpr uint32_t operator*() const noexcept { return std::countr_zero(m); }
        constexpr Iterator &operator++() noexcept
        {
            m &= m - 1;
            return *this;
        }
        constexpr bool operator!=(std::default_sentinel_t) const noexcept { return m != 0; }
    };

    constexpr Iterator begin() const noexcept { return {mask}; }
    static constexpr std::default_sentinel_t end() noexcept { return {}; }
    constexpr ReverseBitRange reverse() const noexcept { return {mask}; }
};

template <typename T, template <typename...> typename Tmpl>
concept is_template = decltype(Overloaded
{
    []<typename... U>(const Tmpl<U...> &) { return std::true_type{}; },
    [](const auto &) { return std::false_type{}; },
}(std::declval<T>()))::value;


template <typename T>
concept RegisterValue =
    std::is_trivially_copyable_v<std::remove_cvref_t<T>> &&
    std::is_trivially_destructible_v<std::remove_cvref_t<T>> &&
    (sizeof(std::remove_cvref_t<T>) <= 16);

template <typename T, typename... Args>
    requires std::constructible_from<T, Args...>
constexpr auto return_value(Args &&...args) noexcept(std::is_nothrow_constructible_v<T, Args...>)
{
    if constexpr (RegisterValue<T>)
    {
        return [v=T(std::forward<Args>(args)...)]() noexcept -> T { return v; };
    }
    else
    {
        return [&]() -> T { return T(std::forward<Args>(args)...); };
    }
}

template <std::unsigned_integral T>
inline constexpr T align_up(T value, T alignment) noexcept
{
    [[assume(std::has_single_bit(alignment))]];
    return (value + alignment - 1) & ~(alignment - 1);
}

template <std::unsigned_integral T>
inline constexpr T align_down(T value, T alignment) noexcept
{
    [[assume(std::has_single_bit(alignment))]];
    return value & ~(alignment - 1);
}

template <std::unsigned_integral T>
inline constexpr static std::pair<T, T> div_rem(T value, std::type_identity_t<T> divisor) noexcept
{
    [[assume(std::has_single_bit(divisor))]];
    return {value / divisor, value % divisor};
}

template <std::unsigned_integral T>
inline constexpr static std::pair<T, T> align_split(T value, std::type_identity_t<T> alignment) noexcept
{
    [[assume(std::has_single_bit(alignment))]];
    return {align_down(value, alignment), value % alignment};
}

consteval std::string member_name(unsigned idx)
{
    char buf[16] = {'m'};
    auto [ptr, _] = std::to_chars(buf + 1, buf + sizeof(buf), idx);
    return std::string(buf, ptr);
}

template <typename... Ts>
struct StructTuple
{
    struct Type;
    consteval
    {
        unsigned i = 0;
        std::meta::define_aggregate(^^Type, 
        {
            std::meta::data_member_spec(^^Ts, {.name = member_name(i++), .alignment = {}, .bit_width = {}, .no_unique_address = false})...
        });
    }

    static constexpr auto OFFSETS = []() consteval
    {
        auto members = std::meta::nonstatic_data_members_of(^^Type, std::meta::access_context::unchecked());
        std::array<size_t, sizeof...(Ts)> offsets{};
        for (size_t i = 0; i < sizeof...(Ts); ++i)
            offsets[i] = std::meta::offset_of(members[i]).bytes;
        return offsets;
    }();
};

template <typename... Ts>
struct PackedStruct : StructTuple<Ts...>::Type 
{
    static constexpr size_t size() noexcept { return sizeof...(Ts); }
};

template <size_t I, typename Self>
    requires (I < std::meta::nonstatic_data_members_of(
        ^^typename std::remove_cvref_t<Self>::Type,
        std::meta::access_context::unchecked()).size())
constexpr auto &&get(Self &&s) noexcept
{
    constexpr auto mem = std::meta::nonstatic_data_members_of(
        ^^typename std::remove_cvref_t<Self>::Type,
        std::meta::access_context::unchecked())[I];
    return std::forward_like<Self>(s.[:mem:]);
}

template <typename T, typename Self>
constexpr auto &&get(Self &&s) noexcept
{
    constexpr size_t IDX = []() consteval
    {
        auto mems = std::meta::nonstatic_data_members_of(
            ^^typename std::remove_cvref_t<Self>::Type,
            std::meta::access_context::unchecked());
        for (size_t i = 0; i < mems.size(); ++i)
            if (std::meta::dealias(std::meta::type_of(mems[i])) == std::meta::dealias(^^T))
                return i;
        throw "Target type not found in PackedStruct";
    }();
    return get<IDX>(std::forward<Self>(s));
}


template <typename OnMatch>
consteval std::meta::info map_template_args(std::meta::info info, OnMatch &&on_match)
{
    if (!std::meta::has_template_arguments(info))
        return info;

    auto tmpl = std::meta::template_of(info);
    auto args = std::meta::template_arguments_of(info);

    if (auto replaced = on_match(tmpl, args))
        return *replaced;

    for (auto &arg : args)
        if (std::meta::is_type(arg))
            arg = map_template_args(arg, on_match);

    return std::meta::substitute(tmpl, args);
}

consteval std::optional<ptrdiff_t> field_offset(std::meta::info container, std::meta::info member)
{
    if (std::meta::parent_of(member) == container)
        return std::meta::offset_of(member).bytes;

    for (auto b : std::meta::bases_of(container, std::meta::access_context::unchecked()))
        if (auto sub = field_offset(std::meta::type_of(b), member))
            return std::meta::offset_of(b).bytes + *sub;

    return std::nullopt;
}

consteval std::meta::info find_member(std::meta::info type, std::string_view name)
{
    for (auto m : std::meta::members_of(type, std::meta::access_context::unchecked()))
    {
        if (std::meta::has_identifier(m) && std::meta::identifier_of(m) == name)
            return m;
    }
    throw "member not found";
}

